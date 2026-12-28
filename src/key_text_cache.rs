// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Per-call cache of encoded dict keys for the serializer.
//!
//! Dicts in one document usually share their key objects (records built from the same literals,
//! or decoded by a parser that reuses key strings). This caches each key's encoded text
//! (`"key":`, quoted, escaped and with its separator) by object identity, so a repeated key is a
//! pointer comparison and a short copy instead of a UTF-8 lookup and an escape scan.
//!
//! Identity is safe to use as the cache key because each entry holds a reference to its key: the
//! object cannot be freed, and its address cannot be reused by another object, while it is
//! cached. `str` objects are immutable, so the same object always encodes to the same text. Only
//! pointer *values* are compared; nothing is dereferenced.

use pyo3::prelude::*;
use pyo3::types::PyString;

/// Number of slots (a power of two). Direct-mapped by address.
const SLOTS: usize = 256;

/// Encoded keys longer than this are not cached.
pub const MAX_TEXT: usize = 48;

/// The table is only allocated once this many keys have been written, so small documents never
/// pay for it.
const ALLOCATE_AFTER: u32 = 32;

struct Slot<'py> {
    key: Option<Bound<'py, PyString>>,
    /// Address of the last key that missed in this slot. A key is only cached the second time it
    /// is seen, so documents whose keys are all distinct do not churn the table. This is a plain
    /// integer, never dereferenced: a stale match only admits a key one sighting early.
    seen: usize,
    len: u8,
    text: [u8; MAX_TEXT],
}

pub struct KeyTextCache<'py> {
    slots: Vec<Slot<'py>>,
    writes: u32,
}

impl<'py> KeyTextCache<'py> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            writes: 0,
        }
    }

    #[inline(always)]
    fn slot_index(key: &Bound<'py, PyString>) -> usize {
        // Objects are at least 16-byte aligned; the low bits carry no information.
        (key.as_ptr() as usize >> 4) & (SLOTS - 1)
    }

    /// Returns the cached encoded text of `key`, if any.
    #[inline(always)]
    pub fn get(&self, key: &Bound<'py, PyString>) -> Option<&[u8]> {
        let slot = self.slots.get(Self::slot_index(key))?;
        match &slot.key {
            Some(cached) if cached.is(key) => Some(&slot.text[..slot.len as usize]),
            _ => None,
        }
    }

    /// Records `text` as the encoded form of `key`.
    #[inline]
    pub fn insert(&mut self, key: &Bound<'py, PyString>, text: &[u8]) {
        if text.len() > MAX_TEXT {
            return;
        }
        if self.slots.is_empty() {
            self.writes += 1;
            if self.writes < ALLOCATE_AFTER {
                return;
            }
            self.slots = (0..SLOTS)
                .map(|_| Slot {
                    key: None,
                    seen: 0,
                    len: 0,
                    text: [0; MAX_TEXT],
                })
                .collect();
        }
        let slot = &mut self.slots[Self::slot_index(key)];
        let address = key.as_ptr() as usize;
        if slot.seen != address {
            slot.seen = address;
            return;
        }
        slot.key = Some(key.clone());
        slot.len = text.len() as u8;
        slot.text[..text.len()].copy_from_slice(text);
    }
}
