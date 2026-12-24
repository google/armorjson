// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

use crate::datetime;
use crate::fragment::Fragment;
use crate::key_text_cache::KeyTextCache;
use crate::opt::*;
use crate::simd;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyBytes, PyDate, PyDateTime, PyDict, PyFloat, PyInt, PyList, PyString, PyTime, PyTuple,
    PyType,
};
use pyo3::{Borrowed, PyTypeInfo};
use std::borrow::Cow;

#[cold]
#[inline(never)]
#[cfg_attr(feature = "nightly", optimize(size))]
fn cold_err<T>(msg: &'static str) -> PyResult<T> {
    Err(PyTypeError::new_err(msg))
}

/// Returns `obj` as a `T` if its type is exactly `T` (`type(obj) is T`).
///
/// Unlike a failed `cast_exact`, which builds a `CastError` holding a reference to the target type
/// object, a mismatch here is a single pointer comparison. That matters because the serializer
/// tries several types in turn for every value.
#[inline(always)]
fn exact<'a, 'py, T: PyTypeInfo>(obj: Borrowed<'a, 'py, PyAny>) -> Option<Borrowed<'a, 'py, T>> {
    if obj.is_exact_instance_of::<T>() {
        obj.cast_exact::<T>().ok()
    } else {
        None
    }
}

#[inline(always)]
fn write_float_bytes(s: &str, buf: &mut Vec<u8>) {
    buf.extend_from_slice(s.as_bytes());
}

fn frozendict_type_ptr(py: Python<'_>) -> *mut pyo3::ffi::PyTypeObject {
    static FROZENDICT_TYPE: PyOnceLock<Option<Py<PyType>>> = PyOnceLock::new();
    FROZENDICT_TYPE
        .get_or_init(py, || {
            if py.version_info() < (3, 15) {
                return None;
            }
            py.import("builtins")
                .ok()
                .and_then(|builtins| builtins.getattr_opt("frozendict").ok().flatten())
                .and_then(|obj| obj.cast_into::<PyType>().ok())
                .map(|ty| ty.unbind())
        })
        .as_ref()
        .map_or(std::ptr::null_mut(), |ty| ty.bind(py).as_type_ptr())
}

pub struct Serializer<'py> {
    py: Python<'py>,
    opts: Opt,
    default: Option<Bound<'py, PyAny>>,
    pub buf: Vec<u8>,
    depth: usize,
    default_depth: usize,
    zmij_buf: zmij::Buffer,
    itoa_buf: itoa::Buffer,
    /// Fast mode (GIL builds only): dicts are walked with pyo3's allocation-free `dict.iter()`,
    /// which panics if the dict changes size mid-iteration. Only Python code can mutate a dict and
    /// the GIL is held throughout, so fast mode never runs Python code: the first time it would
    /// (a non-builtin object, a non-str key), it sets `restart` and unwinds, and the whole value
    /// is serialized again with snapshots instead. (CPython 3.12+ runs the cyclic GC, and
    /// therefore finalizers, only at eval-breaker points, never inside this loop.)
    fast: bool,
    restart: bool,
    key_text: KeyTextCache<'py>,
    frozendict_type: *mut pyo3::ffi::PyTypeObject,
}

impl<'py> Serializer<'py> {
    pub fn with_capacity(
        py: Python<'py>,
        opts: Opt,
        default: Option<Bound<'py, PyAny>>,
        cap: usize,
    ) -> Self {
        Serializer {
            py,
            opts,
            default,
            buf: Vec::with_capacity(cap),
            depth: 0,
            default_depth: 0,
            zmij_buf: zmij::Buffer::new(),
            itoa_buf: itoa::Buffer::new(),
            fast: cfg!(not(Py_GIL_DISABLED)),
            restart: false,
            key_text: KeyTextCache::new(),
            frozendict_type: frozendict_type_ptr(py),
        }
    }

    /// Leaves fast mode: called where serializing would run Python code. The returned error only
    /// unwinds to `serialize`, which starts over in snapshot mode.
    #[cold]
    #[inline(never)]
    fn restart<T>(&mut self) -> PyResult<T> {
        self.restart = true;
        Err(PyTypeError::new_err("internal: restart in snapshot mode"))
    }

    /// Writes an exact-`str` dict key with its separator, from the encoded-key cache when possible.
    #[inline(always)]
    fn write_str_key(&mut self, key: &Bound<'py, PyString>) -> PyResult<()> {
        if let Some(text) = self.key_text.get(key) {
            self.buf.extend_from_slice(text);
            return Ok(());
        }
        let Ok(s) = key.to_str() else {
            return cold_err("Dict key must be valid UTF-8 string");
        };
        let start = self.buf.len();
        simd::write_key(s, &mut self.buf, self.opts & OPT_INDENT_2 != 0);
        self.key_text.insert(key, &self.buf[start..]);
        Ok(())
    }

    #[inline]
    fn indent(&mut self) {
        if self.opts & OPT_INDENT_2 != 0 {
            self.buf.push(b'\n');
            for _ in 0..self.depth {
                self.buf.extend_from_slice(b"  ");
            }
        }
    }

    #[inline]
    fn indent_close(&mut self) {
        if self.opts & OPT_INDENT_2 != 0 && self.depth > 0 {
            self.buf.push(b'\n');
            for _ in 0..(self.depth - 1) {
                self.buf.extend_from_slice(b"  ");
            }
        }
    }

    pub fn serialize(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        self.serialize_obj(obj.as_borrowed())
    }

    /// Serializes `obj`, which may be a borrowed reference into a container being traversed.
    ///
    /// Builtin types are matched by exact type (`type(obj) is T`, a single pointer comparison).
    /// Leaf types (str, int, float, bool, None) never run Python code, so they are written straight
    /// from the borrowed reference. Containers and other objects are promoted to owned references
    /// before descending: serializing them can run arbitrary Python code (properties,
    /// `__getattr__`, `tzinfo.utcoffset`, `default`, ...), which could otherwise free them
    /// mid-traversal by mutating their parent.
    #[inline(always)]
    fn serialize_obj(&mut self, obj: Borrowed<'_, 'py, PyAny>) -> PyResult<()> {
        if self.depth > 255 {
            return cold_err("Recursion limit exceeded");
        }
        if let Some(s) = exact::<PyString>(obj.as_borrowed()) {
            return match s.to_str() {
                Ok(s) => {
                    simd::escape_str(s, &mut self.buf);
                    Ok(())
                }
                Err(_) => cold_err("Invalid UTF-8 string"),
            };
        }
        if let Some(dict) = exact::<PyDict>(obj.as_borrowed()) {
            return self.serialize_dict(&dict.to_owned());
        }
        if let Some(list) = exact::<PyList>(obj.as_borrowed()) {
            return self.serialize_list(&list.to_owned());
        }
        if let Some(int) = exact::<PyInt>(obj.as_borrowed()) {
            return self.write_int(&int);
        }
        if let Some(float) = exact::<PyFloat>(obj.as_borrowed()) {
            self.write_f64(float.value());
            return Ok(());
        }
        if let Some(b) = exact::<PyBool>(obj.as_borrowed()) {
            // Booleans in data are unpredictable: write without a branch.
            self.buf.extend_from_slice(core::hint::select_unpredictable(
                b.is_true(),
                &b"true"[..],
                &b"false"[..],
            ));
            return Ok(());
        }
        if obj.is_none() {
            self.buf.extend_from_slice(b"null");
            return Ok(());
        }
        if let Some(tuple) = exact::<PyTuple>(obj.as_borrowed()) {
            return self.serialize_tuple(&tuple.to_owned());
        }
        if obj.get_type_ptr() == self.frozendict_type {
            return self.serialize_frozendict(&obj.to_owned());
        }
        if self.fast {
            return self.restart();
        }
        self.serialize_other(&obj.to_owned())
    }

    #[inline(always)]
    fn write_int(&mut self, int: &Bound<'py, PyInt>) -> PyResult<()> {
        if let Ok(val) = int.extract::<i64>() {
            if self.opts & OPT_STRICT_INTEGER != 0
                && !(-9007199254740991..=9007199254740991).contains(&val)
            {
                return cold_err("Integer exceeds 53-bit range");
            }
            let s = self.itoa_buf.format(val);
            self.buf.extend_from_slice(s.as_bytes());
            Ok(())
        } else if let Ok(val) = int.extract::<u64>() {
            // Only integers in (i64::MAX, u64::MAX] get here.
            core::hint::cold_path();
            if self.opts & OPT_STRICT_INTEGER != 0 && val > 9007199254740991 {
                return cold_err("Integer exceeds 53-bit range");
            }
            let s = self.itoa_buf.format(val);
            self.buf.extend_from_slice(s.as_bytes());
            Ok(())
        } else {
            cold_err("Integer exceeds 64-bit range")
        }
    }

    #[inline(always)]
    fn write_f64(&mut self, val: f64) {
        if val.is_nan() || val.is_infinite() {
            self.buf.extend_from_slice(b"null");
            return;
        }
        let formatted = self.zmij_buf.format_finite(val);
        write_float_bytes(formatted, &mut self.buf);
    }

    #[inline(never)]
    fn serialize_tuple(&mut self, tuple: &Bound<'py, PyTuple>) -> PyResult<()> {
        if tuple.is_empty() {
            self.buf.extend_from_slice(b"[]");
            return Ok(());
        }
        // Tuples are immutable and `tuple` is an owned reference, so its items stay alive for the
        // whole loop and can be visited without refcount traffic.
        self.buf.push(b'[');
        self.depth += 1;
        for (i, item) in tuple.iter_borrowed().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            self.serialize_obj(item)?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b']');
        Ok(())
    }

    fn serialize_list(&mut self, list: &Bound<'py, PyList>) -> PyResult<()> {
        if list.is_empty() {
            self.buf.extend_from_slice(b"[]");
            return Ok(());
        }
        // Without a `default` callback the list can only change from Python code run for one of its
        // items, which the live walk tolerates; in fast mode no Python code runs at all.
        #[cfg(not(Py_GIL_DISABLED))]
        if self.fast || self.default.is_none() {
            return self.serialize_list_live(list);
        }
        // With a `default` callback (which may mutate the list) or on free-threaded builds (where
        // other threads may), serialize an atomic snapshot instead.
        self.serialize_tuple(&list.to_tuple())
    }

    /// Visits the list's current items in order.
    ///
    /// `BoundListIterator` re-reads the length before every step and hands out owned references,
    /// so Python code run while serializing an item (a property, `__getattr__`, `utcoffset`, ...)
    /// may shrink or mutate the list without invalidating anything; the loop just stops at the new
    /// end. Each step costs one inlined refcount round trip and no function call.
    #[cfg(not(Py_GIL_DISABLED))]
    fn serialize_list_live(&mut self, list: &Bound<'py, PyList>) -> PyResult<()> {
        self.buf.push(b'[');
        self.depth += 1;
        for (i, item) in list.iter().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            self.serialize_obj(item.as_borrowed())?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b']');
        Ok(())
    }

    fn serialize_dict(&mut self, dict: &Bound<'py, PyDict>) -> PyResult<()> {
        if dict.is_empty() {
            self.buf.extend_from_slice(b"{}");
            return Ok(());
        }
        if self.opts & OPT_SORT_KEYS != 0 {
            return self.serialize_dict_sorted(dict);
        }
        #[cfg(not(Py_GIL_DISABLED))]
        if self.fast {
            return self.serialize_dict_fast(dict);
        }
        self.serialize_dict_snapshot(dict)
    }

    /// Walks the dict in place with `dict.iter()` (owned references, no allocation). See `fast` for
    /// why the dict cannot change during the walk.
    #[cfg(not(Py_GIL_DISABLED))]
    fn serialize_dict_fast(&mut self, dict: &Bound<'py, PyDict>) -> PyResult<()> {
        self.buf.push(b'{');
        self.depth += 1;
        for (i, (key, value)) in dict.iter().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            let Ok(key) = key.cast_into_exact::<PyString>() else {
                // Non-str keys may run Python code (OPT_NON_STR_KEYS).
                return self.restart();
            };
            self.write_str_key(&key)?;
            self.serialize_obj(value.as_borrowed())?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b'}');
        Ok(())
    }

    /// Serializes a snapshot of the dict's entries: `PyDict_Keys` and `PyDict_Values` copy them
    /// into two private lists (no per-entry tuple, unlike `PyDict_Items`). No Python code runs
    /// between the two calls and the GIL is held, so the lists are consistent; mutating the dict
    /// later (from a property, `default`, ...) cannot affect the traversal.
    #[cfg(not(Py_GIL_DISABLED))]
    #[inline(never)]
    fn serialize_dict_snapshot(&mut self, dict: &Bound<'py, PyDict>) -> PyResult<()> {
        let keys = dict.keys();
        let values = dict.values();
        self.buf.push(b'{');
        self.depth += 1;
        for (i, (key, value)) in keys.iter().zip(values.iter()).enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            if let Some(s) = exact::<PyString>(key.as_borrowed()) {
                self.write_str_key(&s)?;
                self.serialize_obj(value.as_borrowed())?;
                continue;
            }
            // Non-str keys: OPT_NON_STR_KEYS or an error.
            core::hint::cold_path();
            self.write_key(&key)?;
            self.serialize(&value)?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b'}');
        Ok(())
    }

    /// Serializes an owned snapshot of the dict's entries, taken atomically by `PyDict_Items`
    /// (under the dict's critical section; separate `keys()`/`values()` calls could race with
    /// other threads).
    #[cfg(Py_GIL_DISABLED)]
    #[inline(never)]
    fn serialize_dict_snapshot(&mut self, dict: &Bound<'py, PyDict>) -> PyResult<()> {
        let pairs = dict_pairs(dict)?;
        self.buf.push(b'{');
        self.depth += 1;
        for (i, (key, value)) in pairs.iter().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            self.write_key(key)?;
            self.serialize(value)?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b'}');
        Ok(())
    }

    #[inline(never)]
    fn serialize_frozendict(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        if obj.is_empty()? {
            self.buf.extend_from_slice(b"{}");
            return Ok(());
        }
        if self.opts & OPT_SORT_KEYS != 0 {
            return self.serialize_frozendict_sorted(obj);
        }
        let items = obj.call_method0(pyo3::intern!(self.py, "items"))?;
        self.buf.push(b'{');
        self.depth += 1;
        for (i, item) in items.try_iter()?.enumerate() {
            let pair = item?.cast_into::<PyTuple>()?;
            let key = pair.get_item(0)?;
            let value = pair.get_borrowed_item(1)?;
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            if let Some(s) = exact::<PyString>(key.as_borrowed()) {
                self.write_str_key(&s)?;
                self.serialize_obj(value)?;
                continue;
            }
            if self.fast {
                // Non-str keys may run Python code (OPT_NON_STR_KEYS).
                return self.restart();
            }
            core::hint::cold_path();
            self.write_key(&key)?;
            self.serialize_obj(value)?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b'}');
        Ok(())
    }

    #[inline(never)]
    fn serialize_dict_sorted(&mut self, dict: &Bound<'py, PyDict>) -> PyResult<()> {
        let pairs = dict_pairs(dict)?;
        self.serialize_pairs_sorted(&pairs)
    }

    #[inline(never)]
    fn serialize_frozendict_sorted(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        let pairs = frozendict_pairs(self.py, obj)?;
        if self.fast && pairs.iter().any(|(key, _)| exact::<PyString>(key.as_borrowed()).is_none())
        {
            return self.restart();
        }
        self.serialize_pairs_sorted(&pairs)
    }

    #[inline(never)]
    fn serialize_pairs_sorted(
        &mut self,
        pairs: &[(Bound<'py, PyAny>, Bound<'py, PyAny>)],
    ) -> PyResult<()> {
        let sort_keys =
            pairs.iter().map(|(key, _)| self.key_to_cow(key)).collect::<PyResult<Vec<_>>>()?;
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        order.sort_unstable_by(|&a, &b| sort_keys[a].cmp(&sort_keys[b]));

        self.buf.push(b'{');
        self.depth += 1;
        for (i, &idx) in order.iter().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            let (key, value) = &pairs[idx];
            self.write_key(key)?;
            self.serialize(value)?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b'}');
        Ok(())
    }

    /// Writes `key` followed by the key/value separator.
    fn write_key(&mut self, key: &Bound<'py, PyAny>) -> PyResult<()> {
        self.serialize_key(key)?;
        self.buf.push(b':');
        if self.opts & OPT_INDENT_2 != 0 {
            self.buf.push(b' ');
        }
        Ok(())
    }

    /// Returns the string `key` sorts by under `OPT_SORT_KEYS`: the one that is written for it.
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn key_to_cow<'a>(&mut self, key: &'a Bound<'py, PyAny>) -> PyResult<Cow<'a, str>> {
        if let Ok(s) = key.cast_exact::<PyString>() {
            return Ok(s.to_str().map(Cow::Borrowed).unwrap_or(Cow::Borrowed("")));
        }
        let key = &enum_key_value(key)?;
        if let Ok(s) = key.cast::<PyString>() {
            return Ok(Cow::Owned(s.to_str().unwrap_or("").to_owned()));
        }
        // The text of the other types needs no escapes, so it is what stands between the quotes.
        let buf = core::mem::replace(&mut self.buf, Vec::with_capacity(40));
        let res = self.serialize_key(key);
        let mut written = core::mem::replace(&mut self.buf, buf);
        res?;
        written.pop();
        written.remove(0);
        Ok(Cow::Owned(String::from_utf8(written).unwrap_or_default()))
    }

    fn serialize_key(&mut self, k: &Bound<'py, PyAny>) -> PyResult<()> {
        if let Some(s) = exact::<PyString>(k.as_borrowed()) {
            return match s.to_str() {
                Ok(s) => {
                    simd::escape_str(s, &mut self.buf);
                    Ok(())
                }
                Err(_) => cold_err("Dict key must be valid UTF-8 string"),
            };
        }

        if self.opts & OPT_NON_STR_KEYS != 0 {
            let bound = &enum_key_value(k)?;
            if bound.is_none() {
                self.buf.extend_from_slice(b"\"null\"");
                return Ok(());
            }
            if let Ok(b) = bound.cast::<PyBool>() {
                self.buf.extend_from_slice(core::hint::select_unpredictable(
                    b.is_true(),
                    &b"\"true\""[..],
                    &b"\"false\""[..],
                ));
                return Ok(());
            }
            if let Ok(i) = bound.cast::<PyInt>() {
                if let Ok(val) = i.extract::<i64>() {
                    self.buf.push(b'"');
                    let s = self.itoa_buf.format(val);
                    self.buf.extend_from_slice(s.as_bytes());
                    self.buf.push(b'"');
                    return Ok(());
                } else if let Ok(val) = i.extract::<u64>() {
                    self.buf.push(b'"');
                    let s = self.itoa_buf.format(val);
                    self.buf.extend_from_slice(s.as_bytes());
                    self.buf.push(b'"');
                    return Ok(());
                } else {
                    return cold_err("Integer exceeds 64-bit range");
                }
            }
            if let Ok(f) = bound.cast::<PyFloat>() {
                let val = f.value();
                if val.is_nan() || val.is_infinite() {
                    self.buf.extend_from_slice(b"\"null\"");
                    return Ok(());
                }
                let s = self.zmij_buf.format_finite(val);
                self.buf.push(b'"');
                write_float_bytes(s, &mut self.buf);
                self.buf.push(b'"');
                return Ok(());
            }
            if let Ok(s) = bound.cast::<PyString>() {
                if let Ok(s_str) = s.to_str() {
                    simd::escape_str(s_str, &mut self.buf);
                    return Ok(());
                } else {
                    return cold_err("Dict key must be valid UTF-8 string");
                }
            }
            if let Ok(dt) = bound.cast::<PyDateTime>() {
                self.buf.push(b'"');
                datetime::write_datetime(
                    dt,
                    self.opts & OPT_NAIVE_UTC != 0,
                    self.opts & OPT_UTC_Z != 0,
                    self.opts & OPT_OMIT_MICROSECONDS != 0,
                    &mut self.buf,
                )?;
                self.buf.push(b'"');
                return Ok(());
            }
            if let Ok(d) = bound.cast::<PyDate>() {
                self.buf.push(b'"');
                datetime::write_date(d, &mut self.buf);
                self.buf.push(b'"');
                return Ok(());
            }
            if let Ok(t) = bound.cast::<PyTime>() {
                self.buf.push(b'"');
                datetime::write_time(
                    t,
                    self.opts & OPT_OMIT_MICROSECONDS != 0,
                    self.opts & OPT_UTC_Z != 0,
                    &mut self.buf,
                )?;
                self.buf.push(b'"');
                return Ok(());
            }
            if bound.hasattr("hex")? {
                if let Ok(hex_attr) = bound.getattr("hex") {
                    if let Ok(hex_str) = hex_attr.extract::<&str>() {
                        if hex_str.len() == 32 {
                            let mut formatted = [0u8; 36];
                            let b = hex_str.as_bytes();
                            formatted[..8].copy_from_slice(&b[..8]);
                            formatted[8] = b'-';
                            formatted[9..13].copy_from_slice(&b[8..12]);
                            formatted[13] = b'-';
                            formatted[14..18].copy_from_slice(&b[12..16]);
                            formatted[18] = b'-';
                            formatted[19..23].copy_from_slice(&b[16..20]);
                            formatted[23] = b'-';
                            formatted[24..36].copy_from_slice(&b[20..32]);

                            self.buf.push(b'"');
                            self.buf.extend_from_slice(&formatted);
                            self.buf.push(b'"');
                            return Ok(());
                        }
                    }
                }
            }
        }

        cold_err("Dict key must be str")
    }

    /// Serializes the nested lists of a NumPy array, and each of its elements with `leaf`.
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_numpy_list(
        &mut self,
        obj: &Bound<'py, PyAny>,
        leaf: fn(&mut Self, &Bound<'py, PyAny>) -> PyResult<()>,
    ) -> PyResult<()> {
        let Ok(list) = obj.cast::<PyList>() else {
            return leaf(self, obj);
        };
        if list.is_empty() {
            self.buf.extend_from_slice(b"[]");
            return Ok(());
        }
        self.depth += 1;
        self.buf.push(b'[');
        for (i, item) in list.iter().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            self.serialize_numpy_list(&item, leaf)?;
        }
        self.indent_close();
        self.buf.push(b']');
        self.depth -= 1;
        Ok(())
    }

    /// Serializes the `datetime` of a `numpy.datetime64`, which `OPT_PASSTHROUGH_DATETIME` does
    /// not apply to.
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_numpy_datetime(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        if !obj.is_instance_of::<PyDate>() {
            return cold_err("unrepresentable numpy.datetime64");
        }
        let opts = self.opts;
        self.opts &= !OPT_PASSTHROUGH_DATETIME;
        let res = self.serialize(obj);
        self.opts = opts;
        res
    }

    /// Serializes a float with the fewest digits that give the same `f32`.
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_numpy_f32(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        let val = obj.extract::<f64>()? as f32;
        if val.is_nan() || val.is_infinite() {
            self.buf.extend_from_slice(b"null");
        } else if val == 0.0 && val.is_sign_negative() {
            self.buf.extend_from_slice(b"-0.0");
        } else {
            let s = self.zmij_buf.format_finite(val);
            write_float_bytes(s, &mut self.buf);
        }
        Ok(())
    }

    /// Serializes a non-builtin object.
    ///
    /// This sits on the recursion path (dataclass, enum, subclass and `default` nesting), so its
    /// stack frame must stay small: all classification and leaf output happens in
    /// `serialize_other_leaf`, which returns before any recursive call is made. Keeping the
    /// recursive frames small matters because CPython (3.12+) aborts the process when the native
    /// stack it measures is exhausted, and sanitizer builds inflate every local.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_other(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        match self.serialize_other_leaf(obj)? {
            OtherNext::Done => Ok(()),
            OtherNext::Dict(dict) => self.serialize_dict(&dict),
            OtherNext::List(list) => self.serialize_list(&list),
            OtherNext::Value(val) => self.serialize(&val),
            OtherNext::Dataclass => self.serialize_dataclass(obj),
            OtherNext::Numpy => self.serialize_numpy(obj),
            OtherNext::Default => self.serialize_default(obj),
        }
    }

    /// Classifies `obj` and writes it directly if it is a leaf value. Never recurses.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_other_leaf(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<OtherNext<'py>> {
        let type_name_bound = obj.get_type().name()?;
        let type_name = type_name_bound.to_str()?;

        // 1. Subclass check
        if self.opts & OPT_PASSTHROUGH_SUBCLASS == 0 {
            if let Ok(dict) = obj.cast::<PyDict>() {
                return Ok(OtherNext::Dict(dict.clone()));
            }
            if let Ok(list) = obj.cast::<PyList>() {
                return Ok(OtherNext::List(list.clone()));
            }
            if let Ok(s) = obj.cast::<PyString>() {
                if let Ok(s_str) = s.to_str() {
                    simd::escape_str(s_str, &mut self.buf);
                    return Ok(OtherNext::Done);
                } else {
                    return cold_err("Invalid UTF-8 string");
                }
            }
            if let Ok(i) = obj.cast::<PyInt>() {
                self.write_int(i)?;
                return Ok(OtherNext::Done);
            }
        }

        // 2. Fragment
        if let Ok(frag) = obj.extract::<Fragment>() {
            let inner = frag.contents.bind(self.py);
            if let Ok(bytes) = inner.cast::<pyo3::types::PyBytes>() {
                self.buf.extend_from_slice(bytes.as_bytes());
                return Ok(OtherNext::Done);
            } else if let Ok(s) = inner.cast::<PyString>() {
                match s.to_str() {
                    Ok(s_str) => {
                        self.buf.extend_from_slice(s_str.as_bytes());
                        return Ok(OtherNext::Done);
                    }
                    Err(_) => {
                        return cold_err(
                            "Fragment contents must be valid UTF-8 str without surrogates",
                        );
                    }
                }
            } else {
                return cold_err("Fragment contents must be bytes or str");
            }
        }

        // 3. Enum
        if obj.hasattr("_value_")? && obj.hasattr("_name_")? {
            if let Ok(val) = obj.getattr("value") {
                return Ok(OtherNext::Value(val));
            }
        }

        // 4. Dataclass
        if (self.opts & OPT_SERIALIZE_DATACLASS != 0 || self.opts & OPT_PASSTHROUGH_DATACLASS == 0)
            && obj.hasattr("__dataclass_fields__")?
        {
            if self.opts & OPT_PASSTHROUGH_DATACLASS == 0 {
                return Ok(OtherNext::Dataclass);
            }
        }

        // 5. UUID
        if type_name == "UUID" && obj.hasattr("hex")? && obj.hasattr("int")? {
            let mod_attr = obj.get_type().getattr("__module__")?;
            let mod_name = mod_attr.extract::<&str>()?;
            if mod_name == "uuid" {
                if let Ok(hex_attr) = obj.getattr("hex") {
                    if let Ok(hex_str) = hex_attr.extract::<&str>() {
                        if hex_str.len() == 32 {
                            let mut formatted = [0u8; 36];
                            let b = hex_str.as_bytes();
                            formatted[..8].copy_from_slice(&b[..8]);
                            formatted[8] = b'-';
                            formatted[9..13].copy_from_slice(&b[8..12]);
                            formatted[13] = b'-';
                            formatted[14..18].copy_from_slice(&b[12..16]);
                            formatted[18] = b'-';
                            formatted[19..23].copy_from_slice(&b[16..20]);
                            formatted[23] = b'-';
                            formatted[24..36].copy_from_slice(&b[20..32]);

                            self.buf.push(b'"');
                            self.buf.extend_from_slice(&formatted);
                            self.buf.push(b'"');
                            return Ok(OtherNext::Done);
                        }
                    }
                }
            }
        }

        // 6. Datetime types
        if self.opts & OPT_PASSTHROUGH_DATETIME == 0 {
            if let Ok(dt) = obj.cast::<PyDateTime>() {
                self.buf.push(b'"');
                datetime::write_datetime(
                    dt,
                    self.opts & OPT_NAIVE_UTC != 0,
                    self.opts & OPT_UTC_Z != 0,
                    self.opts & OPT_OMIT_MICROSECONDS != 0,
                    &mut self.buf,
                )?;
                self.buf.push(b'"');
                return Ok(OtherNext::Done);
            }
            if let Ok(d) = obj.cast::<PyDate>() {
                self.buf.push(b'"');
                datetime::write_date(d, &mut self.buf);
                self.buf.push(b'"');
                return Ok(OtherNext::Done);
            }
            if let Ok(t) = obj.cast::<PyTime>() {
                self.buf.push(b'"');
                datetime::write_time(
                    t,
                    self.opts & OPT_OMIT_MICROSECONDS != 0,
                    self.opts & OPT_UTC_Z != 0,
                    &mut self.buf,
                )?;
                self.buf.push(b'"');
                return Ok(OtherNext::Done);
            }
        }

        // 7. NumPy
        if self.opts & OPT_SERIALIZE_NUMPY != 0 {
            return Ok(OtherNext::Numpy);
        }

        // 8. Custom default handler
        Ok(OtherNext::Default)
    }

    /// Serializes a dataclass instance. Like `serialize_other`, this is on the recursion path, so
    /// field discovery happens in `collect_dataclass_fields` to keep this frame small.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_dataclass(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        let fields = self.collect_dataclass_fields(obj)?;
        self.buf.push(b'{');
        self.depth += 1;
        for (i, (name, val)) in fields.iter().enumerate() {
            if i > 0 {
                self.buf.push(b',');
            }
            self.indent();
            self.write_dataclass_key(name)?;
            self.serialize(val)?;
        }
        self.indent_close();
        self.depth -= 1;
        self.buf.push(b'}');
        Ok(())
    }

    /// Returns the serializable `(name, value)` pairs of a dataclass instance, in field order.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn collect_dataclass_fields(
        &self,
        obj: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<(Bound<'py, PyString>, Bound<'py, PyAny>)>> {
        let fields = obj.getattr("__dataclass_fields__")?;
        let Ok(fields_dict) = fields.cast::<PyDict>() else {
            return cold_err("Dataclass fields must be dict");
        };
        let mut out = Vec::with_capacity(fields_dict.len());
        for (k, f) in fields_dict.iter() {
            let Ok(name) = k.cast::<PyString>() else {
                continue;
            };
            let Ok(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with('_') {
                continue;
            }
            if let Ok(ft) = f.getattr("_field_type") {
                let ft_str = ft.to_string();
                if ft_str.contains("INITVAR") || ft_str.contains("CLASSVAR") {
                    continue;
                }
            }
            // A failed lookup skips the field; pyo3 has already taken the Python error.
            if let Ok(val) = obj.getattr(name_str) {
                out.push((name.clone(), val));
            }
        }
        Ok(out)
    }

    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn write_dataclass_key(&mut self, name: &Bound<'py, PyString>) -> PyResult<()> {
        simd::escape_str(name.to_str()?, &mut self.buf);
        self.buf.push(b':');
        if self.opts & OPT_INDENT_2 != 0 {
            self.buf.push(b' ');
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_numpy(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        let type_name_bound = obj.get_type().name()?;
        let type_name = type_name_bound.to_str()?;
        if type_name == "ndarray" {
            if let Ok(ndim_obj) = obj.getattr("ndim") {
                if let Ok(ndim) = ndim_obj.extract::<usize>() {
                    if ndim == 0 {
                        if let Some(ref default_fn) = self.default {
                            self.depth += 1;
                            let res = default_fn.call1((obj,)).map_err(|_| {
                                PyTypeError::new_err(format!(
                                    "Type is not JSON serializable: {}",
                                    type_name
                                ))
                            })?;
                            let out = self.serialize(&res);
                            self.depth -= 1;
                            return out;
                        }
                        return cold_err("unsupported datatype in numpy array");
                    }
                    if let Ok(flags) = obj.getattr("flags") {
                        if let Ok(c_contig) = flags.getattr("c_contiguous") {
                            if !c_contig.extract::<bool>()? {
                                if let Some(ref default_fn) = self.default {
                                    self.depth += 1;
                                    let res = default_fn.call1((obj,)).map_err(|_| {
                                        PyTypeError::new_err(format!(
                                            "Type is not JSON serializable: {}",
                                            type_name
                                        ))
                                    })?;
                                    let out = self.serialize(&res);
                                    self.depth -= 1;
                                    return out;
                                }
                                return cold_err(
                                    "numpy array is not C contiguous; use ndarray.tolist() in default",
                                );
                            }
                        }
                    }
                    if let Ok(dtype) = obj.getattr("dtype") {
                        if let Ok(kind) = dtype.getattr("kind") {
                            if let Ok(kind_str) = kind.extract::<&str>() {
                                match kind_str {
                                    "b" | "i" | "u" => {
                                        if let Ok(tolist) = obj.call_method0("tolist") {
                                            return self.serialize(&tolist);
                                        }
                                    }
                                    "f" => {
                                        if let Ok(dtype_name) = dtype.getattr("name") {
                                            if let Ok(name_str) = dtype_name.extract::<&str>() {
                                                if matches!(name_str, "float16" | "float32") {
                                                    if let Ok(tolist) = obj.call_method0("tolist") {
                                                        return self.serialize_numpy_list(
                                                            &tolist,
                                                            Self::serialize_numpy_f32,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        if let Ok(tolist) = obj.call_method0("tolist") {
                                            return self.serialize(&tolist);
                                        }
                                    }
                                    "M" => {
                                        if let Ok(dtype_name) = dtype.getattr("name") {
                                            if let Ok(name_str) = dtype_name.extract::<&str>() {
                                                if name_str.contains("[ps]") {
                                                    return cold_err("unsupported numpy.datetime64 unit: picoseconds");
                                                }
                                                if name_str.contains("[fs]") {
                                                    return cold_err("unsupported numpy.datetime64 unit: femtoseconds");
                                                }
                                                if name_str.contains("[as]") {
                                                    return cold_err("unsupported numpy.datetime64 unit: attoseconds");
                                                }
                                            }
                                        }
                                        if let Ok(us_arr) =
                                            obj.call_method1("astype", ("datetime64[us]",))
                                        {
                                            if let Ok(tolist) = us_arr.call_method0("tolist") {
                                                return self.serialize_numpy_list(
                                                    &tolist,
                                                    Self::serialize_numpy_datetime,
                                                );
                                            }
                                        }
                                    }
                                    _ => {
                                        if let Some(ref default_fn) = self.default {
                                            self.depth += 1;
                                            let res = default_fn.call1((obj,)).map_err(|_| {
                                                PyTypeError::new_err(format!(
                                                    "Type is not JSON serializable: {}",
                                                    type_name
                                                ))
                                            })?;
                                            let out = self.serialize(&res);
                                            self.depth -= 1;
                                            return out;
                                        }
                                        return cold_err("unsupported datatype in numpy array");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if type_name == "datetime64" {
            // Check NaT
            if let Ok(is_nat) = obj.call_method0("__repr__") {
                if let Ok(s) = is_nat.extract::<&str>() {
                    if s.contains("NaT") {
                        return cold_err("datetime64 is NaT");
                    }
                }
            }
            if let Ok(dtype) = obj.getattr("dtype") {
                if let Ok(dtype_name) = dtype.getattr("name") {
                    if let Ok(name_str) = dtype_name.extract::<&str>() {
                        if name_str.contains("[ps]") {
                            return cold_err("unsupported numpy.datetime64 unit: picoseconds");
                        }
                        if name_str.contains("[fs]") {
                            return cold_err("unsupported numpy.datetime64 unit: femtoseconds");
                        }
                        if name_str.contains("[as]") {
                            return cold_err("unsupported numpy.datetime64 unit: attoseconds");
                        }
                    }
                }
            }
            if let Ok(us_obj) = obj.call_method1("astype", ("datetime64[us]",)) {
                if let Ok(item) = us_obj.call_method0("item") {
                    return self.serialize_numpy_datetime(&item);
                }
            }
        } else if type_name == "float16" || type_name == "float32" {
            return self.serialize_numpy_f32(obj);
        } else if let Ok(item) = obj.call_method0("item") {
            return self.serialize(&item);
        }

        self.serialize_default(obj)
    }

    /// Serializes `obj` through the user `default` callback.
    ///
    /// `default_depth` counts the `default` results currently being serialized on this stack. It is
    /// incremented only once the callback has returned a value and decremented once that value is
    /// serialized, whether or not serialization succeeded, so it stays balanced on error paths.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn serialize_default(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<()> {
        let res = self.call_default(obj)?;
        self.default_depth += 1;
        let out = self.serialize(&res);
        self.default_depth -= 1;
        out
    }

    /// Invokes the user `default` callback on `obj`. Never recurses into the serializer.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "nightly", optimize(size))]
    fn call_default(&self, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let type_name_bound = obj.get_type().name()?;
        let type_name = type_name_bound.to_str()?;
        let Some(default_fn) = self.default.as_ref() else {
            return Err(PyTypeError::new_err(format!(
                "Type is not JSON serializable: {}",
                type_name
            )));
        };
        if self.default_depth > 254 {
            return cold_err("default serializer exceeds recursion limit");
        }
        default_fn.call1((obj,)).map_err(|err| {
            let type_err =
                PyTypeError::new_err(format!("Type is not JSON serializable: {}", type_name));
            type_err.set_cause(self.py, Some(err));
            type_err
        })
    }
}

/// Returns the value of an enum member that is used as a dict key, and any other key as it is.
///
/// A value may itself be an enum member. The number of steps is limited because `value` can be
/// any Python code, which might never reach an end.
fn enum_key_value<'py>(key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let mut key = key.clone();
    let plain_metaclass = key.py().get_type::<PyType>();
    for _ in 0..8 {
        // Enum classes have a metaclass of their own. Comparing it first keeps the slow, failing
        // attribute lookups away from keys such as dates and UUIDs.
        if key.get_type().get_type().is(&plain_metaclass)
            || key.is_instance_of::<PyInt>()
            || key.is_instance_of::<PyFloat>()
            || key.is_instance_of::<PyString>()
            || !key.hasattr("_value_")?
            || !key.hasattr("_name_")?
        {
            return Ok(key);
        }
        key = key.getattr("value")?;
    }
    cold_err("Dict key must be str")
}

/// Returns an owned snapshot of `dict`'s `(key, value)` pairs. `PyDict_Items` takes it atomically
/// (under the dict's critical section on free-threaded builds), so later mutation of `dict` by
/// Python code or other threads cannot affect the traversal.
fn dict_pairs<'py>(
    dict: &Bound<'py, PyDict>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let items = dict.items();
    let mut pairs = Vec::with_capacity(items.len());
    for item in items.iter() {
        let pair = item.cast_into::<PyTuple>()?;
        pairs.push((pair.get_item(0)?, pair.get_item(1)?));
    }
    Ok(pairs)
}

fn frozendict_pairs<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let len = obj.len()?;
    let mut pairs = Vec::with_capacity(len);
    for item in obj.call_method0(pyo3::intern!(py, "items"))?.try_iter()? {
        let pair = item?.cast_into::<PyTuple>()?;
        pairs.push((pair.get_item(0)?, pair.get_item(1)?));
    }
    Ok(pairs)
}

/// What `Serializer::serialize_other` must do after `serialize_other_leaf` has classified an
/// object.
enum OtherNext<'py> {
    /// The object was fully written.
    Done,
    /// A `dict` subclass, to serialize as a dict.
    Dict(Bound<'py, PyDict>),
    /// A `list` subclass, to serialize as a list.
    List(Bound<'py, PyList>),
    /// A value to serialize in place of the object (e.g. an enum's `value`).
    Value(Bound<'py, PyAny>),
    Dataclass,
    Numpy,
    /// Fall back to the user `default` callback.
    Default,
}

pub fn serialize<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    default: Option<&Bound<'py, PyAny>>,
    opts: Opt,
) -> PyResult<Bound<'py, PyBytes>> {
    let initial_cap = if let Some(dict) = exact::<PyDict>(obj.as_borrowed()) {
        dict.len().saturating_mul(64).clamp(1024, 2 * 1024 * 1024)
    } else if obj.get_type_ptr() == frozendict_type_ptr(py) {
        obj.len().unwrap_or(0).saturating_mul(64).clamp(1024, 2 * 1024 * 1024)
    } else if let Some(list) = exact::<PyList>(obj.as_borrowed()) {
        list.len().saturating_mul(32).clamp(1024, 2 * 1024 * 1024)
    } else if let Some(s) = exact::<PyString>(obj.as_borrowed()) {
        match s.to_str() {
            Ok(s) => (s.len() + 16).clamp(512, 1024 * 1024),
            Err(_) => 8192,
        }
    } else {
        8192
    };
    let mut serializer =
        Serializer::with_capacity(py, opts, default.map(|d| d.clone()), initial_cap);
    if let Err(err) = serializer.serialize(obj) {
        if !serializer.restart {
            return Err(err);
        }
        serializer.buf.clear();
        serializer.depth = 0;
        serializer.default_depth = 0;
        serializer.fast = false;
        serializer.restart = false;
        serializer.serialize(obj)?;
    }
    if opts & OPT_APPEND_NEWLINE != 0 {
        serializer.buf.push(b'\n');
    }
    Ok(PyBytes::new(py, &serializer.buf))
}
