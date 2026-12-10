// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

use fearless_simd::{dispatch, mask8x16, prelude::*, u8x16, Level};

/// SIMD level used for byte scanning.
///
/// `Level::baseline()` is the best level guaranteed by the compile-time target features (e.g. SSE2
/// on generic x86-64, NEON on aarch64). Because it is a `const`, `dispatch!` on it folds to a
/// single arm with no runtime CPU detection, and its target features are a subset of the caller's,
/// so the kernel inlines into the hot string paths.
const LEVEL: Level = Level::baseline();

/// Number of bytes scanned per SIMD step.
const LANES: usize = 16;

/// Byte used to pad the trailing partial vector; it never needs escaping.
const PAD: u8 = b' ';

/// Mask of lanes holding a byte that must be escaped in a JSON string (`< 0x20`, `"` or `\`).
#[inline(always)]
fn escape_mask<S: Simd>(simd: S, chunk: &[u8; LANES]) -> u64 {
    let v = u8x16::load_array_ref(simd, chunk);
    let ctrl: mask8x16<S> = v.simd_lt(u8x16::splat(simd, 0x20));
    let quote = v.simd_eq(u8x16::splat(simd, b'"'));
    let backslash = v.simd_eq(u8x16::splat(simd, b'\\'));
    (ctrl | quote | backslash).to_bitmask()
}

#[inline(always)]
fn find_escape_char_impl<S: Simd>(simd: S, bytes: &[u8]) -> Option<usize> {
    let (chunks, tail) = bytes.as_chunks::<LANES>();
    for (i, chunk) in chunks.iter().enumerate() {
        let bits = escape_mask(simd, chunk);
        if bits != 0 {
            return Some(i * LANES + bits.trailing_zeros() as usize);
        }
    }
    if tail.is_empty() {
        return None;
    }
    let mut padded = [PAD; LANES];
    padded[..tail.len()].copy_from_slice(tail);
    let bits = escape_mask(simd, &padded);
    if bits != 0 {
        Some(chunks.len() * LANES + bits.trailing_zeros() as usize)
    } else {
        None
    }
}

// ============================================================================
// JSON String Formatting & Character Escaping (Constexpr Tables)
// ============================================================================

/// Compile-time precomputed lookup table for byte escape replacements.
/// Each entry contains `[b0, b1, b2, b3, b4, b5, 0, len]`.
/// If `len == 0`, the byte does not require escaping.
const ESCAPE_REPLACEMENTS: [[u8; 8]; 256] = {
    let mut tab = [[0u8; 8]; 256];
    let hex = b"0123456789abcdef";
    let mut i = 0;
    while i < 32 {
        tab[i] = [b'\\', b'u', b'0', b'0', hex[i >> 4], hex[i & 0xF], 0, 6];
        i += 1;
    }
    tab[b'\n' as usize] = [b'\\', b'n', 0, 0, 0, 0, 0, 2];
    tab[b'\r' as usize] = [b'\\', b'r', 0, 0, 0, 0, 0, 2];
    tab[b'\t' as usize] = [b'\\', b't', 0, 0, 0, 0, 0, 2];
    tab[0x08] = [b'\\', b'b', 0, 0, 0, 0, 0, 2];
    tab[0x0C] = [b'\\', b'f', 0, 0, 0, 0, 0, 2];
    tab[b'"' as usize] = [b'\\', b'"', 0, 0, 0, 0, 0, 2];
    tab[b'\\' as usize] = [b'\\', b'\\', 0, 0, 0, 0, 0, 2];
    tab
};

#[inline(always)]
fn escape_char(b: u8, buf: &mut Vec<u8>) {
    let entry = &ESCAPE_REPLACEMENTS[b as usize];
    let len = entry[7] as usize;
    buf.extend_from_slice(&entry[..len]);
}

/// Finds the byte offset of the first character in `bytes` that requires JSON escaping
/// (`< 32`, `"`, or `\`), comparing 16 bytes per step with SIMD.
#[inline(always)]
pub fn find_escape_char(bytes: &[u8]) -> Option<usize> {
    dispatch!(LEVEL, simd => find_escape_char_impl(simd, bytes))
}

/// Escapes `bytes` into `buf` according to JSON formatting rules.
#[inline(always)]
pub fn escape_into(bytes: &[u8], buf: &mut Vec<u8>) {
    let mut offset = 0;
    while offset < bytes.len() {
        let rem = &bytes[offset..];
        match find_escape_char(rem) {
            None => {
                buf.extend_from_slice(rem);
                break;
            }
            Some(idx) => {
                buf.extend_from_slice(&rem[..idx]);
                escape_char(rem[idx], buf);
                offset += idx + 1;
            }
        }
    }
}

/// Formats a string slice as a quoted, escaped JSON string into `buf`.
#[inline(always)]
pub fn escape_str(s: &str, buf: &mut Vec<u8>) {
    buf.reserve(s.len() + 32);
    buf.push(b'"');
    escape_into(s.as_bytes(), buf);
    buf.push(b'"');
}

/// Formats a dict key as a quoted, escaped JSON string followed by colon separator into `buf`.
#[inline(always)]
pub fn write_key(s: &str, buf: &mut Vec<u8>, indent: bool) {
    let colon_len = if indent { 3 } else { 2 };
    buf.reserve(s.len() + 32 + colon_len);
    buf.push(b'"');
    escape_into(s.as_bytes(), buf);
    if indent {
        buf.extend_from_slice(b"\": ");
    } else {
        buf.extend_from_slice(b"\":");
    }
}
