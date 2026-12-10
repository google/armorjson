// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

pub type Opt = u32;

pub const INDENT_2: Opt = 1;
pub const NAIVE_UTC: Opt = 1 << 1;
pub const NON_STR_KEYS: Opt = 1 << 2;
pub const OMIT_MICROSECONDS: Opt = 1 << 3;
pub const SERIALIZE_NUMPY: Opt = 1 << 4;
pub const SORT_KEYS: Opt = 1 << 5;
pub const STRICT_INTEGER: Opt = 1 << 6;
pub const UTC_Z: Opt = 1 << 7;
pub const PASSTHROUGH_SUBCLASS: Opt = 1 << 8;
pub const PASSTHROUGH_DATETIME: Opt = 1 << 9;
pub const APPEND_NEWLINE: Opt = 1 << 10;
pub const PASSTHROUGH_DATACLASS: Opt = 1 << 11;

// deprecated
pub const SERIALIZE_DATACLASS: Opt = 0;
pub const SERIALIZE_UUID: Opt = 0;

pub const OPT_INDENT_2: Opt = INDENT_2;
pub const OPT_NAIVE_UTC: Opt = NAIVE_UTC;
pub const OPT_NON_STR_KEYS: Opt = NON_STR_KEYS;
pub const OPT_OMIT_MICROSECONDS: Opt = OMIT_MICROSECONDS;
pub const OPT_SERIALIZE_NUMPY: Opt = SERIALIZE_NUMPY;
pub const OPT_SORT_KEYS: Opt = SORT_KEYS;
pub const OPT_STRICT_INTEGER: Opt = STRICT_INTEGER;
pub const OPT_UTC_Z: Opt = UTC_Z;
pub const OPT_PASSTHROUGH_SUBCLASS: Opt = PASSTHROUGH_SUBCLASS;
pub const OPT_PASSTHROUGH_DATETIME: Opt = PASSTHROUGH_DATETIME;
pub const OPT_APPEND_NEWLINE: Opt = APPEND_NEWLINE;
pub const OPT_PASSTHROUGH_DATACLASS: Opt = PASSTHROUGH_DATACLASS;
pub const OPT_SERIALIZE_DATACLASS: Opt = SERIALIZE_DATACLASS;
#[allow(dead_code, reason = "UUIDs are always serialized; kept for parity with upstream orjson")]
pub const OPT_SERIALIZE_UUID: Opt = SERIALIZE_UUID;

pub const MAX_OPT: i64 = (APPEND_NEWLINE
    | INDENT_2
    | NAIVE_UTC
    | NON_STR_KEYS
    | OMIT_MICROSECONDS
    | PASSTHROUGH_DATETIME
    | PASSTHROUGH_DATACLASS
    | PASSTHROUGH_SUBCLASS
    | SERIALIZE_DATACLASS
    | SERIALIZE_NUMPY
    | SERIALIZE_UUID
    | SORT_KEYS
    | STRICT_INTEGER
    | UTC_Z) as i64;
