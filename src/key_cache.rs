// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Per-call cache of the `str` objects created for dict keys.
//!
//! JSON documents repeat keys a lot; reusing one `str` object per distinct key saves an allocation
//! per key and lets CPython reuse the key's cached hash on dict insertion.
//!
//! The cache is an `associative_cache` direct-mapped table: a fixed number of slots, each holding
//! the most recent key whose hash maps to it. A lookup is one slot comparison, the table never
//! grows or rehashes, and a collision (or an adversarial set of keys) only costs a cache miss:
//! hits are confirmed by comparing the key's bytes in full, so a wrong key is never returned.
//!
//! The cache lives for one `loads` call only. Entries borrow their key text from the input
//! document, so a hit needs neither a copy nor a second UTF-8 validation.

use associative_cache::{
    AssociativeCache, Capacity, Capacity1024, Capacity128, Capacity16, Indices,
    RoundRobinReplacement,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use std::ops::Range;

/// Longer keys are rare and unlikely to repeat; they are not cached (as in upstream orjson).
const MAX_CACHED_KEY_LEN: usize = 64;

/// Table sizes by document length: the table is allocated and cleared on every call, so small
/// documents get small tables.
const MEDIUM_DOCUMENT_LEN: usize = 1024;
const LARGE_DOCUMENT_LEN: usize = 16 * 1024;

/// Maps a key's hash to its slot: the hash is already well mixed, so its low bits are used
/// directly.
struct LowBits;

impl<C: Capacity> Indices<u64, C> for LowBits {
    type Indices = Range<usize>;

    #[inline(always)]
    fn indices(hash: &u64) -> Range<usize> {
        // Every `associative_cache` capacity is a power of two.
        let slot = (*hash as usize) & (C::CAPACITY - 1);
        slot..slot + 1
    }
}

/// A slot holds the key's text (borrowed from the input) and its `str` object.
type Table<'a, 'py, C> =
    AssociativeCache<u64, (&'a [u8], Bound<'py, PyAny>), C, LowBits, RoundRobinReplacement>;

enum Tables<'a, 'py> {
    Small(Table<'a, 'py, Capacity16>),
    Medium(Table<'a, 'py, Capacity128>),
    Large(Table<'a, 'py, Capacity1024>),
}

pub struct KeyCache<'a, 'py> {
    /// Allocated on the first key, sized by the document: documents without objects pay nothing,
    /// and small documents do not initialize a large table.
    tables: Option<Tables<'a, 'py>>,
    document_len: usize,
}

impl<'a, 'py> KeyCache<'a, 'py> {
    pub fn new(document_len: usize) -> Self {
        Self {
            tables: None,
            document_len,
        }
    }

    /// Returns the `str` for the key whose raw bytes are `key`, creating and caching it on a
    /// miss, or `None` if `key` is not valid UTF-8.
    #[inline]
    pub fn get_or_insert(&mut self, py: Python<'py>, key: &'a [u8]) -> Option<Bound<'py, PyAny>> {
        if key.len() > MAX_CACHED_KEY_LEN {
            return new_key(py, key);
        }
        let hash = key_hash(key);
        let document_len = self.document_len;
        match self.tables.get_or_insert_with(|| {
            if document_len >= LARGE_DOCUMENT_LEN {
                Tables::Large(Table::default())
            } else if document_len >= MEDIUM_DOCUMENT_LEN {
                Tables::Medium(Table::default())
            } else {
                Tables::Small(Table::default())
            }
        }) {
            Tables::Small(table) => lookup(table, py, hash, key),
            Tables::Medium(table) => lookup(table, py, hash, key),
            Tables::Large(table) => lookup(table, py, hash, key),
        }
    }
}

#[inline(always)]
fn lookup<'a, 'py, C: Capacity>(
    table: &mut Table<'a, 'py, C>,
    py: Python<'py>,
    hash: u64,
    key: &'a [u8],
) -> Option<Bound<'py, PyAny>> {
    if let Some((cached_key, value)) = table.get(&hash) {
        // The cached text was validated when it was inserted, so equal bytes are valid UTF-8.
        if *cached_key == key {
            return Some(value.clone());
        }
    }
    let value = new_key(py, key)?;
    table.insert(hash, (key, value.clone()));
    Some(value)
}

#[inline(always)]
fn new_key<'py>(py: Python<'py>, key: &[u8]) -> Option<Bound<'py, PyAny>> {
    let key = simdutf8::basic::from_utf8(key).ok()?;
    Some(PyString::new(py, key).into_any())
}

/// A fast hash of a short key: its length and its first and last 8 bytes, mixed by multiplication.
/// Keys that differ only in the middle collide, which costs a cache miss, never a wrong result.
#[inline(always)]
fn key_hash(key: &[u8]) -> u64 {
    let n = key.len();
    let (head, tail) = if n >= 8 {
        let head: [u8; 8] = key[..8].try_into().unwrap_or_default();
        let tail: [u8; 8] = key[n - 8..].try_into().unwrap_or_default();
        (u64::from_le_bytes(head), u64::from_le_bytes(tail))
    } else {
        let mut head = [0u8; 8];
        head[..n].copy_from_slice(key);
        (u64::from_le_bytes(head), 0)
    };
    let h = (head ^ tail.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ n as u64)
        .wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    // Fold the well-mixed high bits into the low bits used for indexing.
    h ^ (h >> 32)
}
