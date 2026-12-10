// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

// No unsafe code, enforced by the compiler.
#![forbid(unsafe_code)]
#![cfg_attr(feature = "nightly", feature(optimize_attribute))]

mod datetime;
mod deserialize;
mod fragment;
mod key_cache;
mod key_text_cache;
mod opt;
mod serialize;
mod simd;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyTuple};

#[pyfunction]
#[pyo3(signature = (obj, /, default=None, option=None))]
fn dumps<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    default: Option<Bound<'py, PyAny>>,
    option: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let opts: opt::Opt = if let Some(opt_val) = option {
        if opt_val.cast::<PyBool>().is_ok() {
            return Err(PyTypeError::new_err("Invalid option"));
        }
        if let Ok(val) = opt_val.extract::<i64>() {
            if !(0..=opt::MAX_OPT).contains(&val) {
                return Err(PyTypeError::new_err("Invalid option"));
            }
            val as opt::Opt
        } else {
            return Err(PyTypeError::new_err("Invalid option"));
        }
    } else {
        0
    };

    let default_ref = default.as_ref();
    serialize::serialize(py, obj, default_ref, opts)
}

#[pyfunction]
#[pyo3(signature = (obj, /))]
fn loads<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    deserialize::deserialize(py, obj, |py| {
        let orjson_mod = py.import("safe_orjson")?;
        orjson_mod.getattr("JSONDecodeError")
    })
}

#[pymodule]
fn safe_orjson(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    let loads_fn = wrap_pyfunction!(loads, m)?;
    loads_fn.setattr("__module__", "safe_orjson")?;
    m.add_function(loads_fn)?;

    let dumps_fn = wrap_pyfunction!(dumps, m)?;
    dumps_fn.setattr("__module__", "safe_orjson")?;
    m.add_function(dumps_fn)?;

    m.add_class::<fragment::Fragment>()?;

    let json_mod = py.import("json")?;
    let json_decode_error = json_mod.getattr("JSONDecodeError")?;
    let builtins = py.import("builtins")?;
    let type_fn = builtins.getattr("type")?;
    let dict = PyDict::new(py);
    dict.set_item("__module__", "safe_orjson")?;
    let bases = PyTuple::new(py, &[json_decode_error])?;
    let orjson_decode_error = type_fn.call1(("JSONDecodeError", bases, dict))?;
    m.add("JSONDecodeError", &orjson_decode_error)?;

    let type_error = py.get_type::<PyTypeError>();
    m.add("JSONEncodeError", type_error)?;

    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    m.add("OPT_APPEND_NEWLINE", opt::APPEND_NEWLINE)?;
    m.add("OPT_INDENT_2", opt::INDENT_2)?;
    m.add("OPT_NAIVE_UTC", opt::NAIVE_UTC)?;
    m.add("OPT_NON_STR_KEYS", opt::NON_STR_KEYS)?;
    m.add("OPT_OMIT_MICROSECONDS", opt::OMIT_MICROSECONDS)?;
    m.add("OPT_PASSTHROUGH_DATACLASS", opt::PASSTHROUGH_DATACLASS)?;
    m.add("OPT_PASSTHROUGH_DATETIME", opt::PASSTHROUGH_DATETIME)?;
    m.add("OPT_PASSTHROUGH_SUBCLASS", opt::PASSTHROUGH_SUBCLASS)?;
    m.add("OPT_SERIALIZE_DATACLASS", opt::SERIALIZE_DATACLASS)?;
    m.add("OPT_SERIALIZE_NUMPY", opt::SERIALIZE_NUMPY)?;
    m.add("OPT_SERIALIZE_UUID", opt::SERIALIZE_UUID)?;
    m.add("OPT_SORT_KEYS", opt::SORT_KEYS)?;
    m.add("OPT_STRICT_INTEGER", opt::STRICT_INTEGER)?;
    m.add("OPT_UTC_Z", opt::UTC_Z)?;

    Ok(())
}
