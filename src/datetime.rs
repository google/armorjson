// Copyright 2026 Google LLC
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDate, PyDateAccess, PyDateTime, PyTime, PyTimeAccess, PyTzInfoAccess};

const TWO_DIGITS: [[u8; 2]; 100] = {
    let mut table = [[0u8; 2]; 100];
    let mut i = 0;
    while i < 100 {
        table[i] = [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8];
        i += 1;
    }
    table
};

#[inline(always)]
fn write_2d(val: u8, buf: &mut Vec<u8>) {
    let pair = TWO_DIGITS[val as usize];
    buf.extend_from_slice(&pair);
}

#[inline(always)]
fn write_4d(val: i32, buf: &mut Vec<u8>) {
    let d1 = ((val / 100) % 100) as usize;
    let d2 = (val % 100) as usize;
    buf.extend_from_slice(&TWO_DIGITS[d1]);
    buf.extend_from_slice(&TWO_DIGITS[d2]);
}

#[inline(always)]
fn write_microsecond(us: u32, buf: &mut Vec<u8>) {
    buf.push(b'.');
    let d1 = (us / 10000) as usize;
    let d2 = ((us / 100) % 100) as usize;
    let d3 = (us % 100) as usize;
    buf.extend_from_slice(&TWO_DIGITS[d1]);
    buf.extend_from_slice(&TWO_DIGITS[d2]);
    buf.extend_from_slice(&TWO_DIGITS[d3]);
}

#[inline]
pub fn write_date(date: &Bound<'_, PyDate>, buf: &mut Vec<u8>) {
    write_4d(date.get_year(), buf);
    buf.push(b'-');
    write_2d(date.get_month(), buf);
    buf.push(b'-');
    write_2d(date.get_day(), buf);
}

#[inline]
pub fn write_time<'py>(
    time: &Bound<'py, PyTime>,
    omit_microseconds: bool,
    _utc_z: bool,
    buf: &mut Vec<u8>,
) -> PyResult<()> {
    if let Some(tz) = time.get_tzinfo() {
        if !tz.is_none() {
            return Err(PyTypeError::new_err("datetime.time with tzinfo is not supported"));
        }
    }
    write_2d(time.get_hour(), buf);
    buf.push(b':');
    write_2d(time.get_minute(), buf);
    buf.push(b':');
    write_2d(time.get_second(), buf);
    let us = time.get_microsecond();
    if us > 0 && !omit_microseconds {
        write_microsecond(us, buf);
    }
    Ok(())
}

#[inline]
pub fn write_datetime<'py>(
    dt: &Bound<'py, PyDateTime>,
    naive_utc: bool,
    utc_z: bool,
    omit_microseconds: bool,
    buf: &mut Vec<u8>,
) -> PyResult<()> {
    write_4d(dt.get_year(), buf);
    buf.push(b'-');
    write_2d(dt.get_month(), buf);
    buf.push(b'-');
    write_2d(dt.get_day(), buf);
    buf.push(b'T');
    write_2d(dt.get_hour(), buf);
    buf.push(b':');
    write_2d(dt.get_minute(), buf);
    buf.push(b':');
    write_2d(dt.get_second(), buf);

    let us = dt.get_microsecond();
    if us > 0 && !omit_microseconds {
        write_microsecond(us, buf);
    }

    if let Some(tz_attr) = dt.get_tzinfo() {
        if !tz_attr.is_none() {
            return write_datetime_tz(dt, tz_attr.as_any(), naive_utc, utc_z, buf);
        }
    }

    if naive_utc {
        if utc_z {
            buf.push(b'Z');
        } else {
            buf.extend_from_slice(b"+00:00");
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn write_datetime_tz<'py>(
    dt: &Bound<'py, PyDateTime>,
    tz_attr: &Bound<'py, PyAny>,
    naive_utc: bool,
    utc_z: bool,
    buf: &mut Vec<u8>,
) -> PyResult<()> {
    let offset_obj = if tz_attr.hasattr("localize")? {
        let naive_dt = PyDateTime::new(
            dt.py(),
            dt.get_year(),
            dt.get_month(),
            dt.get_day(),
            dt.get_hour(),
            dt.get_minute(),
            dt.get_second(),
            dt.get_microsecond(),
            None,
        )?;
        if let Ok(loc) = tz_attr.call_method1("localize", (naive_dt,)) {
            loc.call_method0("utcoffset")
        } else {
            dt.call_method0("utcoffset")
        }
    } else {
        dt.call_method0("utcoffset")
    };

    match offset_obj {
        Ok(offset) => {
            if offset.is_none() {
                if naive_utc {
                    if utc_z {
                        buf.push(b'Z');
                    } else {
                        buf.extend_from_slice(b"+00:00");
                    }
                }
            } else {
                let total_seconds: i64 = offset
                    .call_method0("total_seconds")
                    .map_err(|e| PyTypeError::new_err(format!("Invalid tzinfo: {}", e)))?
                    .extract::<f64>()
                    .map_err(|e| PyTypeError::new_err(format!("Invalid tzinfo: {}", e)))?
                    as i64;
                // RFC 3339 has no hour 24, so 23:59 is the largest offset.
                let total_mins = ((total_seconds.abs() + 30) / 60).min(23 * 60 + 59);
                if total_mins == 0 {
                    if utc_z {
                        buf.push(b'Z');
                    } else {
                        buf.extend_from_slice(b"+00:00");
                    }
                } else {
                    let sign = if total_seconds >= 0 { b'+' } else { b'-' };
                    let hours = (total_mins / 60) as u8;
                    let mins = (total_mins % 60) as u8;
                    buf.push(sign);
                    write_2d(hours, buf);
                    buf.push(b':');
                    write_2d(mins, buf);
                }
            }
        }
        Err(e) => {
            return Err(PyTypeError::new_err(format!("Invalid tzinfo: {}", e)));
        }
    }
    Ok(())
}
