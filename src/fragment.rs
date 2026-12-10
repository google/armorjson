// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

use pyo3::prelude::*;

#[derive(Clone)]
#[pyclass(module = "safe_orjson", unsendable, from_py_object)]
pub struct Fragment {
    pub contents: Py<PyAny>,
}

#[pymethods]
impl Fragment {
    #[new]
    #[pyo3(signature = (contents, /))]
    fn new(contents: Py<PyAny>) -> Self {
        Self { contents }
    }
}
