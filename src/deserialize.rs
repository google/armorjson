// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

use crate::key_cache::KeyCache;
use crate::simd;
use atoi::FromRadix16;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString};

pub fn deserialize<'py, F>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    get_decode_error: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(Python<'py>) -> PyResult<Bound<'py, PyAny>>,
{
    let bytes_storage: Option<Vec<u8>>;
    let slice: &[u8] = if let Ok(py_str) = obj.cast::<PyString>() {
        match py_str.to_str() {
            Ok(s) => s.as_bytes(),
            Err(_) => {
                let decode_error_type = get_decode_error(py)?;
                let exc = decode_error_type.call1(("invalid utf-8 sequence in string", "", 0))?;
                return Err(PyErr::from_value(exc));
            }
        }
    } else if let Ok(py_bytes) = obj.cast::<PyBytes>() {
        py_bytes.as_bytes()
    } else if let Some(copy) = copy_mutable_buffer(py, obj)? {
        bytes_storage = Some(copy);
        bytes_storage.as_ref().unwrap().as_slice()
    } else {
        let decode_error_type = get_decode_error(py)?;
        let exc = decode_error_type.call1((
            "Input must be bytes, bytearray, memoryview, or str",
            "",
            0,
        ))?;
        return Err(PyErr::from_value(exc));
    };

    if slice.is_empty() {
        let decode_error_type = get_decode_error(py)?;
        let exc = decode_error_type.call1(("Input is a zero-length, empty document", "", 0))?;
        return Err(PyErr::from_value(exc));
    }

    let mut parser = JsonParser::new(slice, py, get_decode_error);
    parser.parse_root()
}

/// Copies a `bytearray` or other buffer-protocol input, or returns `None` if `obj` is neither.
#[cfg(not(Py_GIL_DISABLED))]
#[cfg_attr(feature = "nightly", optimize(size))]
fn copy_mutable_buffer(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u8>>> {
    if let Ok(py_bytearray) = obj.cast::<PyByteArray>() {
        return Ok(Some(py_bytearray.to_vec()));
    }
    if let Ok(buffer) = obj.extract::<pyo3::buffer::PyBuffer<u8>>() {
        return Ok(Some(buffer.to_vec(py)?));
    }
    Ok(None)
}

/// On free-threaded builds, `bytearray` and `memoryview` are rejected, as in upstream orjson.
#[cfg(Py_GIL_DISABLED)]
#[cfg_attr(feature = "nightly", optimize(size))]
fn copy_mutable_buffer(_py: Python<'_>, _obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u8>>> {
    Ok(None)
}

trait ArrayBuffer<'py> {
    type Iter: ExactSizeIterator<Item = Bound<'py, PyAny>>;
    fn push_item(&mut self, item: Bound<'py, PyAny>);
    fn into_item_iter(self) -> Self::Iter;
}

impl<'py> ArrayBuffer<'py> for smallvec::SmallVec<[Bound<'py, PyAny>; 16]> {
    type Iter = smallvec::IntoIter<[Bound<'py, PyAny>; 16]>;
    #[inline(always)]
    fn push_item(&mut self, item: Bound<'py, PyAny>) {
        self.push(item);
    }
    #[inline(always)]
    fn into_item_iter(self) -> Self::Iter {
        self.into_iter()
    }
}

impl<'py> ArrayBuffer<'py> for Vec<Bound<'py, PyAny>> {
    type Iter = std::vec::IntoIter<Bound<'py, PyAny>>;
    #[inline(always)]
    fn push_item(&mut self, item: Bound<'py, PyAny>) {
        self.push(item);
    }
    #[inline(always)]
    fn into_item_iter(self) -> Self::Iter {
        self.into_iter()
    }
}

struct JsonParser<'a, 'py, F> {
    bytes: &'a [u8],
    pos: usize,
    py: Python<'py>,
    get_decode_error: F,
    depth: usize,
    key_cache: KeyCache<'a, 'py>,
    scratch: String,
}

impl<'a, 'py, F> JsonParser<'a, 'py, F>
where
    F: Fn(Python<'py>) -> PyResult<Bound<'py, PyAny>>,
{
    fn new(bytes: &'a [u8], py: Python<'py>, get_decode_error: F) -> Self {
        Self {
            bytes,
            pos: 0,
            py,
            get_decode_error,
            depth: 0,
            key_cache: KeyCache::new(bytes.len()),
            scratch: String::new(),
        }
    }

    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn err<T>(&self, msg: &str, byte_pos: usize) -> PyResult<T> {
        let doc_str = simdutf8::basic::from_utf8(self.bytes).unwrap_or("");
        let char_pos = if byte_pos <= self.bytes.len() {
            let valid_bytes = &self.bytes[..byte_pos];
            if let Ok(s) = simdutf8::basic::from_utf8(valid_bytes) {
                s.chars().count()
            } else {
                let mut p = byte_pos;
                while p > 0 && !doc_str.is_char_boundary(p) {
                    p -= 1;
                }
                doc_str[..p].chars().count()
            }
        } else {
            doc_str.chars().count()
        };
        let decode_error_type = (self.get_decode_error)(self.py)?;
        let exc = decode_error_type.call1((msg, doc_str, char_pos))?;
        Err(PyErr::from_value(exc))
    }

    #[inline(always)]
    fn skip_whitespace(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b > b' ' {
                return;
            }
            if b == b' ' || b == b'\n' || b == b'\t' || b == b'\r' {
                self.pos += 1;
            } else {
                return;
            }
        }
    }

    fn parse_root(&mut self) -> PyResult<Bound<'py, PyAny>> {
        self.skip_whitespace();
        if self.pos >= self.bytes.len() {
            return self.err("unexpected end of hex escape", self.pos);
        }
        let val = self.parse_value()?;
        self.skip_whitespace();
        if self.pos < self.bytes.len() {
            let err_pos = self.pos;
            return self.err("unexpected character after JSON root", err_pos);
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> PyResult<Bound<'py, PyAny>> {
        self.skip_whitespace();
        if self.pos >= self.bytes.len() {
            return self.err("unexpected end of hex escape", self.pos);
        }

        match self.bytes[self.pos] {
            b'"' => self.parse_string_py(),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            b't' => self.parse_true(),
            b'f' => self.parse_false(),
            b'n' => self.parse_null(),
            _ => {
                core::hint::cold_path();
                self.err("unexpected character", self.pos)
            }
        }
    }

    fn parse_null(&mut self) -> PyResult<Bound<'py, PyAny>> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(self.py.None().into_bound(self.py))
        } else {
            self.err("unexpected character", self.pos)
        }
    }

    fn parse_true(&mut self) -> PyResult<Bound<'py, PyAny>> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(PyBool::new(self.py, true).to_owned().into_any())
        } else {
            self.err("unexpected character", self.pos)
        }
    }

    fn parse_false(&mut self) -> PyResult<Bound<'py, PyAny>> {
        if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(PyBool::new(self.py, false).to_owned().into_any())
        } else {
            self.err("unexpected character", self.pos)
        }
    }

    #[inline(never)]
    fn parse_string_py(&mut self) -> PyResult<Bound<'py, PyAny>> {
        self.pos += 1; // skip opening quote
        let start = self.pos;
        let mut has_escape = false;

        while self.pos < self.bytes.len() {
            let rem = &self.bytes[self.pos..];
            match simd::find_escape_char(rem) {
                Some(idx) => {
                    let b = rem[idx];
                    if b < 32 {
                        return self.err("control character in string", self.pos + idx);
                    }
                    self.pos += idx;
                    if b == b'"' {
                        let end = self.pos;
                        self.pos += 1;
                        if !has_escape {
                            let chunk_bytes = &self.bytes[start..end];
                            let slice = match simdutf8::basic::from_utf8(chunk_bytes) {
                                Ok(s) => s,
                                Err(_) => return self.err("invalid utf-8 sequence", start),
                            };
                            return Ok(PyString::new(self.py, slice).into_any());
                        } else {
                            self.decode_escaped_string(start, end)?;
                            return Ok(PyString::new(self.py, &self.scratch).into_any());
                        }
                    } else {
                        has_escape = true;
                        self.pos += 1;
                        if self.pos >= self.bytes.len() {
                            return self.err("unexpected end of hex escape", self.pos);
                        }
                        self.pos += 1;
                    }
                }
                None => {
                    core::hint::cold_path();
                    self.pos = self.bytes.len();
                    return self.err("unexpected end of hex escape", self.pos);
                }
            }
        }
        self.err("unexpected end of hex escape", self.pos)
    }

    #[inline(never)]
    fn decode_escaped_string(&mut self, start: usize, end: usize) -> PyResult<()> {
        self.scratch.clear();
        self.scratch.reserve(end - start);
        let bytes = &self.bytes[start..end];
        let mut i = 0;

        while i < bytes.len() {
            if bytes[i] == b'\\' {
                i += 1;
                if i >= bytes.len() {
                    return self.err("unexpected end of hex escape", start + i);
                }
                match bytes[i] {
                    b'"' => {
                        self.scratch.push('"');
                        i += 1;
                    }
                    b'\\' => {
                        self.scratch.push('\\');
                        i += 1;
                    }
                    b'/' => {
                        self.scratch.push('/');
                        i += 1;
                    }
                    b'b' => {
                        self.scratch.push('\x08');
                        i += 1;
                    }
                    b'f' => {
                        self.scratch.push('\x0C');
                        i += 1;
                    }
                    b'n' => {
                        self.scratch.push('\n');
                        i += 1;
                    }
                    b'r' => {
                        self.scratch.push('\r');
                        i += 1;
                    }
                    b't' => {
                        self.scratch.push('\t');
                        i += 1;
                    }
                    b'u' => {
                        i += 1;
                        if i + 4 > bytes.len() {
                            return self.err("unexpected end of hex escape", start + i);
                        }
                        let (code, used) = u16::from_radix_16(&bytes[i..i + 4]);
                        if used != 4 {
                            return self.err("invalid hex escape", start + i);
                        }
                        i += 4;

                        // Surrogate pair handling
                        if (0xD800..=0xDBFF).contains(&code) {
                            if i + 6 <= bytes.len() && bytes[i] == b'\\' && bytes[i + 1] == b'u' {
                                let (low_code, low_used) = u16::from_radix_16(&bytes[i + 2..i + 6]);
                                if low_used == 4 && (0xDC00..=0xDFFF).contains(&low_code) {
                                    let scalar = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low_code as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(scalar) {
                                        self.scratch.push(ch);
                                        i += 6;
                                        continue;
                                    }
                                }
                            }
                            return self.err("unpaired surrogate", start + i);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return self.err("unpaired surrogate", start + i);
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            self.scratch.push(ch);
                        }
                    }
                    _ => return self.err("invalid escape character", start + i),
                }
            } else {
                let char_start = i;
                if let Some(next_esc) = memchr::memchr(b'\\', &bytes[i..]) {
                    i += next_esc;
                } else {
                    i = bytes.len();
                }
                let text = match simdutf8::basic::from_utf8(&bytes[char_start..i]) {
                    Ok(s) => s,
                    Err(_) => return self.err("invalid utf-8 sequence", start + char_start),
                };
                self.scratch.push_str(text);
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn parse_array(&mut self) -> PyResult<Bound<'py, PyAny>> {
        self.pos += 1; // skip '['
        self.depth += 1;
        if self.depth > 1024 {
            return self.err("recursion limit reached", self.pos);
        }

        self.skip_whitespace();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(PyList::empty(self.py).into_any());
        }

        if self.depth <= 4 {
            self.parse_array_items(smallvec::SmallVec::<[Bound<'py, PyAny>; 16]>::new())
        } else {
            self.parse_array_items(Vec::<Bound<'py, PyAny>>::new())
        }
    }

    fn parse_array_items<B: ArrayBuffer<'py>>(
        &mut self,
        mut items: B,
    ) -> PyResult<Bound<'py, PyAny>> {
        loop {
            let item = self.parse_value()?;
            items.push_item(item);

            self.skip_whitespace();
            if self.pos >= self.bytes.len() {
                return self.err("unexpected end of hex escape", self.pos);
            }

            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                b']' => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    let err_pos = self.pos;
                    return self.err("unexpected character in array", err_pos);
                }
            }
        }

        self.depth -= 1;
        Ok(PyList::new(self.py, items.into_item_iter())?.into_any())
    }

    #[inline(never)]
    fn parse_object_key(&mut self) -> PyResult<Bound<'py, PyAny>> {
        self.pos += 1; // skip opening quote
        let start = self.pos;
        let rem = &self.bytes[self.pos..];
        if let Some(idx) = simd::find_escape_char(rem) {
            let b = rem[idx];
            if b < 32 {
                return self.err("control character in string", self.pos + idx);
            }
            if b == b'"' {
                let end = self.pos + idx;
                self.pos = end + 1;
                let key_bytes = &self.bytes[start..end];
                return match self.key_cache.get_or_insert(self.py, key_bytes) {
                    Some(key) => Ok(key),
                    None => self.err("invalid utf-8 sequence", start),
                };
            }
        }
        // Fallback for escaped strings or unexpected end
        self.pos = start - 1;
        self.parse_string_py()
    }

    #[inline(never)]
    fn parse_object(&mut self) -> PyResult<Bound<'py, PyAny>> {
        self.pos += 1; // skip '{'
        self.depth += 1;
        if self.depth > 1024 {
            return self.err("recursion limit reached", self.pos);
        }

        self.skip_whitespace();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(PyDict::new(self.py).into_any());
        }

        let dict = PyDict::new(self.py);
        loop {
            self.skip_whitespace();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
                return self.err("key must be a string", self.pos);
            }
            let key = self.parse_object_key()?;

            self.skip_whitespace();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                return self.err("expected ':' after object key", self.pos);
            }
            self.pos += 1; // skip ':'

            let val = self.parse_value()?;
            dict.set_item(key, val)?;

            self.skip_whitespace();
            if self.pos >= self.bytes.len() {
                return self.err("unexpected end of hex escape", self.pos);
            }

            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                }
                b'}' => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    let err_pos = self.pos;
                    return self.err("unexpected character in object", err_pos);
                }
            }
        }

        self.depth -= 1;
        Ok(dict.into_any())
    }

    #[inline(never)]
    fn parse_number(&mut self) -> PyResult<Bound<'py, PyAny>> {
        let start = self.pos;
        let is_neg = if self.bytes[self.pos] == b'-' {
            self.pos += 1;
            if self.pos >= self.bytes.len() || !self.bytes[self.pos].is_ascii_digit() {
                return self.err("unexpected character in number", self.pos);
            }
            true
        } else {
            false
        };

        // Accumulate integer on the fly
        let mut acc: u64 = 0;
        let mut num_digits: usize = 0;
        let mut overflow_i64 = false;

        // Leading zero check
        if self.bytes[self.pos] == b'0' {
            self.pos += 1;
            if self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                return self.err("leading zero in number", self.pos);
            }
        } else {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                let digit = (self.bytes[self.pos] - b'0') as u64;
                if num_digits < 18 {
                    acc = acc * 10 + digit;
                } else {
                    overflow_i64 = true;
                }
                num_digits += 1;
                self.pos += 1;
            }
        }

        // Check if float (fraction or exponent)
        let is_float = (self.pos < self.bytes.len() && self.bytes[self.pos] == b'.')
            || (self.pos < self.bytes.len()
                && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E'));

        if is_float {
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
                self.pos += 1;
                if self.pos >= self.bytes.len() || !self.bytes[self.pos].is_ascii_digit() {
                    return self.err("expected digit after '.'", self.pos);
                }
            }
            match fast_float2::parse_partial::<f64, _>(&self.bytes[start..]) {
                Ok((f, len)) => {
                    let end = start + len;
                    if self.bytes[end - 1] == b'.' {
                        return self.err("expected digit after '.'", end);
                    }
                    self.pos = end;
                    if self.pos < self.bytes.len()
                        && (self.bytes[self.pos] == b'.'
                            || self.bytes[self.pos].is_ascii_alphabetic())
                    {
                        return self.err("invalid character in number", self.pos);
                    }
                    if f.is_infinite() {
                        return self.err("float overflow", start);
                    }
                    Ok(PyFloat::new(self.py, f).into_any())
                }
                Err(_) => self.err("invalid float", start),
            }
        } else if !overflow_i64 {
            let val = if is_neg {
                (acc as i64).wrapping_neg()
            } else {
                acc as i64
            };
            Ok(PyInt::new(self.py, val).into_any())
        } else if let Some(i) = atoi::atoi::<i64>(&self.bytes[start..self.pos]) {
            Ok(PyInt::new(self.py, i).into_any())
        } else {
            let num_bytes = &self.bytes[start..self.pos];
            if let Some(u) = atoi::atoi::<u64>(num_bytes) {
                Ok(PyInt::new(self.py, u).into_any())
            } else {
                self.parse_overflow_int(num_bytes, num_digits, start)
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn parse_overflow_int(
        &self,
        num_bytes: &[u8],
        num_digits: usize,
        start: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Largest finite IEEE-754 f64 (~1.7977e308) has 309 decimal digits.
        if num_digits > 309 {
            return self.err("number is infinity when parsed as double", start);
        }
        match fast_float2::parse::<f64, _>(num_bytes) {
            Ok(f) if !f.is_infinite() => Ok(PyFloat::new(self.py, f).into_any()),
            Ok(_) => self.err("number is infinity when parsed as double", start),
            Err(_) => self.err("invalid float", start),
        }
    }
}
