# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Alternatively, this file may be used under the terms of the MIT License
# (see LICENSE-MIT).
#
# SPDX-License-Identifier: Apache-2.0 OR MIT

"""Tests for orjson memory safety, reentrancy, and adversarial edge cases."""

import builtins
import dataclasses
import datetime
import enum
import json
import struct
import sys
import sysconfig
import unittest
import uuid
import armorjson as orjson

try:
  import numpy as np
except ImportError:
  np = None


class Colour(enum.Enum):
  RED = "red"


class Item:

  def __init__(self, val):
    self.val = val


class SafetyTest(unittest.TestCase):

  def test_reentrant_list_clear(self):
    lst = [Item(1), Item(2), Item(3)]

    def default(obj):
      if isinstance(obj, Item):
        lst.clear()
        return obj.val
      raise TypeError

    res = orjson.dumps(lst, default=default)
    self.assertEqual(res, b"[1,2,3]")

  def test_reentrant_list_mutation(self):
    lst = [Item(1), Item(2), Item(3)]

    def default(obj):
      if isinstance(obj, Item):
        lst[0] = None
        lst[1] = None
        lst[2] = None
        return obj.val
      raise TypeError

    res = orjson.dumps(lst, default=default)
    self.assertEqual(res, b"[1,2,3]")

  def test_reentrant_dict_clear(self):
    d = {"a": Item(1), "b": Item(2), "c": Item(3)}

    def default(obj):
      if isinstance(obj, Item):
        d.clear()
        d["new_key"] = "new_val"
        return obj.val
      raise TypeError

    res = orjson.dumps(d, default=default)
    self.assertEqual(res, b'{"a":1,"b":2,"c":3}')

  def test_reentrant_dict_pop_replace(self):
    d = {"a": Item(1), "b": Item(2), "c": Item(3)}

    def default(obj):
      if isinstance(obj, Item):
        if "b" in d:
          del d["b"]
          d["z"] = "mutated"
        return obj.val
      raise TypeError

    res = orjson.dumps(d, default=default)
    self.assertIn(b'"a":1', res)
    self.assertIn(b'"b":2', res)
    self.assertIn(b'"c":3', res)

  def test_reentrant_dict_sorted_keys(self):
    d = {"z": Item(1), "a": Item(2)}

    def default(obj):
      if isinstance(obj, Item):
        d.clear()
        return obj.val
      raise TypeError

    res = orjson.dumps(d, default=default, option=orjson.OPT_SORT_KEYS)
    self.assertEqual(res, b'{"a":2,"z":1}')

  def test_unicode_allocation_roundtrip(self):
    large_str = "x" * 100_000
    serialized = orjson.dumps(large_str)
    deserialized = orjson.loads(serialized)
    self.assertEqual(deserialized, large_str)

    large_unicode = "你好世界🌟" * 10_000
    serialized_u = orjson.dumps(large_unicode)
    deserialized_u = orjson.loads(serialized_u)
    self.assertEqual(deserialized_u, large_unicode)

  def test_vuln1_heap_overflow_shallow_json(self):
    lengths = (
        1007,
        881,
        770,
        674,
        589,
        515,
        450,
        394,
        344,
        301,
        263,
        229,
        200,
        175,
        153,
        133,
        116,
        101,
        88,
        77,
    )
    values = ["a" * length for length in lengths]
    values.extend([1_000_000_000_000_000] * 34)
    payload = json.dumps(
        {"request_payload": values},
        separators=(",", ":"),
    ).encode("ascii")
    self.assertLen(payload, 8119)
    result = orjson.dumps(orjson.loads(payload))
    self.assertEqual(result, payload)

  def test_vuln2_heap_overflow_closing_nested_arrays(self):
    chain = b"[" * 252 + b"0" + b"]" * 252
    payload = b'{"request_payload":[' + b",".join([chain] * 8) + b"]}"
    self.assertLen(payload, 4069)
    result = orjson.dumps(orjson.loads(payload))
    self.assertLen(result, 4069)

  def test_vuln3_key_cache_collision_and_poisoning(self):
    policy_field = "api_key_upload_not_allowed"
    trusted_policy = b'{"api_key_upload_not_allowed":true}'
    self.assertEqual(orjson.loads(trusted_policy), {policy_field: True})

    attacker_request = b'{"metadata":{"metadata_7669":0,"O_zW0Bg8":0}}'
    request = orjson.loads(attacker_request)
    self.assertIn("metadata", request)

    policy = orjson.loads(trusted_policy)
    self.assertEqual(policy, {policy_field: True})

    payload = b'{"api_key_upload_not_allowed":false,"O_zW0Bg8":true}'
    self.assertEqual(
        orjson.loads(payload),
        {
            "api_key_upload_not_allowed": False,
            "O_zW0Bg8": True,
        },
    )

  def test_vuln4_duplicate_long_keys_memory_leak(self):
    for key_length in (64, 65):
      duplicates = 100
      member = b'"' + b"a" * key_length + b'":0'
      payload = b"{" + (member + b",") * (duplicates - 1) + member + b"}"
      res = orjson.loads(payload)
      self.assertLen(res, 1)
      self.assertEqual(res["a" * key_length], 0)

  def test_vuln5_serialized_outputs_backing_allocations(self):
    count = 1000
    request = b"[" + b"null," * (count - 1) + b"null]"
    records = orjson.loads(request)
    outputs = [orjson.dumps(record) for record in records]
    self.assertLen(outputs, count)
    for out in outputs:
      self.assertEqual(out, b"null")

  def test_vuln6_duplicate_keys_presize_dict(self):
    count = 1000
    member = b'"":0'
    payload = b"{" + (member + b",") * (count - 1) + member + b"}"
    actual = orjson.loads(payload)
    self.assertLen(actual, 1)
    self.assertEqual(actual[""], 0)

  def test_vuln7_valid_json_whitespace_not_rejected_as_oom(self):
    payload1 = b'{  "items":[' + b"0," * 936 + b"0]}"
    self.assertLen(payload1, 1887)
    res1 = orjson.loads(payload1)
    self.assertLen(res1["items"], 937)

    payload2 = b"[  " + b"0," * 938 + b"0]"
    self.assertLen(payload2, 1881)
    res2 = orjson.loads(payload2)
    self.assertLen(res2, 939)

  def test_deep_nesting_limits(self):
    # Deserializer recursion limit (1024)
    valid_nested = b"[" * 1024 + b"1" + b"]" * 1024
    res = orjson.loads(valid_nested)
    cur = res
    for _ in range(1024):
      self.assertIsInstance(cur, list)
      cur = cur[0]
    self.assertEqual(cur, 1)

    exceeded_nested = b"[" * 1025 + b"1" + b"]" * 1025
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(exceeded_nested)

    # Serializer recursion limit (255)
    cur = 1
    for _ in range(255):
      cur = [cur]
    dumped = orjson.dumps(cur)
    self.assertTrue(dumped.startswith(b"[" * 255))

    cur_256 = [cur]
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(cur_256)

  def test_huge_arbitrary_precision_integers(self):
    def f64_bits(val: float) -> int:
      return struct.unpack(">Q", struct.pack(">d", val))[0]

    # Exact 64-bit integer boundaries remain int.
    for raw, expected in (
        (b"-9223372036854775808", -9223372036854775808),
        (b"18446744073709551615", 18446744073709551615),
    ):
      res = orjson.loads(raw)
      self.assertIs(type(res), int)
      self.assertEqual(res, expected)

    # Integers outside i64/u64 but within finite f64 fall back to float,
    # matching upstream orjson (yyjson) and serde_json.
    for raw, expected_bits in (
        (b"-9223372036854775809", 0xC3E0000000000000),
        (b"18446744073709551616", 0x43F0000000000000),
        (b"18446744073709551617", 0x43F0000000000000),
        (b"1" + b"0" * 308, 0x7FE1CCF385EBC8A0),
        (b"-1" + b"0" * 308, 0xFFE1CCF385EBC8A0),
    ):
      res = orjson.loads(raw)
      self.assertIs(type(res), float, msg=f"Expected float for {raw!r}")
      self.assertEqual(f64_bits(res), expected_bits, msg=f"Bits for {raw!r}")

    # Integers exceeding finite f64 range are rejected.
    for raw in (
        b"1" + b"0" * 309,
        b"-1" + b"0" * 309,
        b"2" + b"0" * 308,
        b"9" * 4000,
        b"-" + b"8" * 4000,
        b"9" * 4300,
        b"9" * 4301,
    ):
      with self.assertRaises(
          orjson.JSONDecodeError, msg=f"Should fail: {raw[:20]!r}"
      ):
        orjson.loads(raw)

    # Dumps of integers exceeding 64 bits properly raises JSONEncodeError
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(int("9" * 4000))

    # 64-bit int boundaries for dumps
    self.assertEqual(
        orjson.dumps(18446744073709551615), b"18446744073709551615"
    )
    self.assertEqual(
        orjson.dumps(-9223372036854775808), b"-9223372036854775808"
    )
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(18446744073709551616)
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(-9223372036854775809)

  def test_strict_integer_bounds(self):
    # 2^53 - 1 = 9007199254740991
    max_53 = 9007199254740991
    self.assertEqual(
        orjson.dumps(max_53, option=orjson.OPT_STRICT_INTEGER),
        b"9007199254740991",
    )
    self.assertEqual(
        orjson.dumps(-max_53, option=orjson.OPT_STRICT_INTEGER),
        b"-9007199254740991",
    )

    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(max_53 + 1, option=orjson.OPT_STRICT_INTEGER)

    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(-(max_53 + 1), option=orjson.OPT_STRICT_INTEGER)

  def test_float_extremes(self):
    # Float overflow (> 1.7976931348623157e+308)
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads("1e309")
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads("-1e309")

    # Min positive float
    min_float = 5e-324
    self.assertEqual(orjson.loads("5e-324"), min_float)

    # Negative zero float
    self.assertEqual(orjson.dumps(-0.0), b"-0.0")
    self.assertEqual(orjson.loads("-0.0"), -0.0)

    # Infinity and NaN serialization to null
    self.assertEqual(orjson.dumps(float("inf")), b"null")
    self.assertEqual(orjson.dumps(float("-inf")), b"null")
    self.assertEqual(orjson.dumps(float("nan")), b"null")

  def test_invalid_number_syntax(self):
    invalid_numbers = [
        "0123",
        "-0123",
        "00",
        "+1",
        "1.",
        ".1",
        "1e",
        "1e+",
        "1e-",
        "--1",
        "1..0",
        "1e1.0",
        "- 1",
        "0x12",
    ]
    for num in invalid_numbers:
      with self.assertRaises(orjson.JSONDecodeError, msg=f"Should fail: {num}"):
        orjson.loads(num)

  def test_unicode_and_surrogates_edge_cases(self):
    # Lone surrogates
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\ud800"')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\udfff"')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\udc00"')

    # Incomplete surrogate pair
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\ud83d\u0020"')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\ud83d"')

    # Valid surrogate pair
    self.assertEqual(orjson.loads(r'"\ud83d\ude00"'), "😀")

    # Embedded NUL character
    self.assertEqual(orjson.loads(r'"hello\u0000world"'), "hello\x00world")
    self.assertEqual(
        orjson.dumps("hello\x00world"),
        b'"hello\\u0000world"',
    )

    # Incomplete escape sequences
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\u12"')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\"')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(r'"\x41"')

  def test_invalid_utf8_in_strings_and_keys(self):
    invalid_utf8_payloads = [
        b'"admin\xff"',  # unescaped bad UTF-8
        b'"admin\xff\\n"',  # escaped bad UTF-8, prefix
        b'"admin\\n\xff"',  # escaped bad UTF-8, suffix
        b'{"a\xff\\u0062":1}',  # escaped bad UTF-8 key
        b'"\xc3\\n\xa9"',  # UTF-8 split by escape
        b'"\xc0\xaf\\n"',  # overlong UTF-8, escaped
        b'"\xed\xa0\x80\\n"',  # raw UTF-8 surrogate, escaped
        b'"\\\xff"',  # bad byte immediately after backslash
        b'{"skip":"bad\xff","keep":"ok"}',  # bad UTF-8 in object value
    ]
    for payload in invalid_utf8_payloads:
      with self.assertRaises(
          orjson.JSONDecodeError, msg=f"Should fail: {payload!r}"
      ):
        orjson.loads(payload)

    # Valid UTF-8 mixed with escapes must still decode intact.
    self.assertEqual(
        orjson.loads(b'"caf\xc3\xa9\\n\xf0\x9f\x98\x80"'), "café\n😀"
    )
    self.assertEqual(
        orjson.loads(b'{"caf\xc3\xa9\\u0062":1}'), {"caféb": 1}
    )

  def test_unquoted_and_trailing_data(self):
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(b'{"a": 1} trailing')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(b"[] []")
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(b"true false")
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(b'{"a": 1,}')
    with self.assertRaises(orjson.JSONDecodeError):
      orjson.loads(b"[1, 2,]")

  def test_sliced_memoryview_and_bytearray(self):
    buf = bytearray(b'prefix{"item": 42}suffix')
    mv = memoryview(buf)[6:18]
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
      # bytearray and memoryview are rejected on free-threaded builds.
      with self.assertRaises(orjson.JSONDecodeError):
        orjson.loads(mv)
      with self.assertRaises(orjson.JSONDecodeError):
        orjson.loads(buf[6:18])
      ro = memoryview(bytes(buf))[6:18]
      with self.assertRaises(orjson.JSONDecodeError):
        orjson.loads(ro)
      return
    self.assertEqual(orjson.loads(mv), {"item": 42})
    self.assertEqual(orjson.loads(buf[6:18]), {"item": 42})

  def test_circular_reference(self):
    lst = []
    lst.append(lst)
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(lst)

    d = {}
    d["self"] = d
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(d)

  def test_restart_after_partial_fast_serialization(self):
    # The serializer first walks builtin containers without snapshots and starts
    # over with snapshots at the first value that could run Python code. The
    # output must not contain anything from the abandoned pass.

    @dataclasses.dataclass
    class Point:
      x: int

    records = [
        {"name": f"r{i}", "tags": ["a", "b"], "n": i} for i in range(100)
    ]
    expected = json.dumps(records, separators=(",", ":"))[:-1]
    self.assertEqual(
        orjson.dumps(records + [Point(1)]),
        (expected + ',{"x":1}]').encode(),
    )
    # Non-str keys also leave the fast path.
    self.assertEqual(
        orjson.dumps(
            [{"a": 1}] * 40 + [{1: 2}], option=orjson.OPT_NON_STR_KEYS
        ),
        b"[" + b'{"a":1},' * 40 + b'{"1":2}]',
    )
    # Repeated key objects (served from the encoded-key cache) with indentation.
    self.assertEqual(
        orjson.dumps([{"k": i} for i in range(40)], option=orjson.OPT_INDENT_2),
        json.dumps([{"k": i} for i in range(40)], indent=2).encode(),
    )

  def test_key_cache_hash_collisions(self):
    # The key cache hashes a key's length and its first and last 8 bytes, so
    # these keys all collide (and land in the same slot). Hits are confirmed by
    # comparing the whole key: every key must come back as itself.
    keys = [f"prefix__{i:04d}__suffix" for i in range(300)]
    payload = orjson.dumps([{k: i} for i, k in enumerate(keys)] * 2)
    loaded = orjson.loads(payload)
    for i, k in enumerate(keys * 2):
      self.assertEqual(loaded[i], {k: i % len(keys)})
    # Interleave colliding keys within one object, and repeat them.
    obj = {k: i for i, k in enumerate(keys)}
    self.assertEqual(orjson.loads(orjson.dumps([obj, obj])), [obj, obj])
    # A key longer than the cache limit next to its 64-byte prefix.
    long_key = "k" * 65
    self.assertEqual(
        orjson.loads(orjson.dumps({long_key: 1, long_key[:64]: 2})),
        {long_key: 1, long_key[:64]: 2},
    )

  def test_large_dictionary_key_scaling(self):
    d = {f"k_{i}": i for i in range(10_000)}
    data = orjson.dumps(d)
    loaded = orjson.loads(data)
    self.assertLen(loaded, 10_000)
    self.assertEqual(loaded["k_9999"], 9999)

  def test_no_default_attribute_access_frees_parent_list(self):
    # Without `default`, dataclass field access still runs Python code. Freeing
    # the list being traversed from there must not cause a use-after-free.
    outer = []

    @dataclasses.dataclass
    class Evil:
      x: int

      def __getattribute__(self, name):
        if name == "x":
          outer.clear()
        return object.__getattribute__(self, name)

    outer.append([Evil(1), "pad" * 100, Evil(2)])
    self.assertEqual(
        orjson.dumps(outer),
        b'[[{"x":1},"' + b"pad" * 100 + b'",{"x":2}]]',
    )

  def test_no_default_attribute_access_shrinks_list(self):
    lst = []

    @dataclasses.dataclass
    class Evil:
      x: int

      def __getattribute__(self, name):
        if name == "x":
          del lst[1:]
        return object.__getattribute__(self, name)

    lst.extend([Evil(1), Evil(2), "a" * 1000, 3])
    # GIL builds traverse the live list and stop at its new length;
    # free-threaded builds serialize a snapshot taken before Python code ran.
    self.assertIn(
        orjson.dumps(lst),
        (b'[{"x":1}]', b'[{"x":1},{"x":2},"' + b"a" * 1000 + b'",3]'),
    )

  def test_no_default_utcoffset_mutates_parent_dict(self):
    d = {}

    class EvilTz(datetime.tzinfo):

      def utcoffset(self, dt):
        d.clear()
        d.update({f"k{i}": [i] * 10 for i in range(64)})
        return datetime.timedelta(0)

      def dst(self, dt):
        return datetime.timedelta(0)

      def tzname(self, dt):
        return "UTC"

    d["a"] = datetime.datetime(2020, 1, 1, tzinfo=EvilTz())
    d["b"] = ["x" * 100]
    # Iteration order after mutation is unspecified; the output must just be
    # well-formed and the process must not crash.
    loaded = orjson.loads(orjson.dumps(d))
    self.assertIsInstance(loaded, dict)

  def test_lone_surrogate_str_raises_without_corrupting_state(self):
    for obj in ("\ud800", ["\ud800", -1], [-1, "\udfff"], {"\ud800": 1}):
      with self.assertRaises(orjson.JSONEncodeError, msg=repr(obj)):
        orjson.dumps(obj)
      # No exception may be left pending: later conversions of -1 (whose C API
      # error sentinel is -1) must still succeed.
      self.assertEqual(
          orjson.dumps([-1, 2**64 - 1]), b"[-1,18446744073709551615]"
      )
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps({"\ud800": 1}, option=orjson.OPT_SORT_KEYS)


@unittest.skipIf(sys.version_info < (3, 15), "frozendict requires Python 3.15+")
class FrozenDictSafetyTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.frozendict_cls = getattr(builtins, "frozendict")

  def test_empty(self):
    self.assertEqual(orjson.dumps(self.frozendict_cls()), b"{}")

  def test_indent_and_sort_keys(self):
    self.assertEqual(
        orjson.dumps(
            self.frozendict_cls({"b": 1, "a": self.frozendict_cls()}),
            option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS,
        ),
        b'{\n  "a": {},\n  "b": 1\n}',
    )

  def test_reentrant_outer_dict_clear(self):
    outer = {"fd": self.frozendict_cls({"k": Item(1)}), "b": Item(2)}

    def default(obj):
      if isinstance(obj, Item):
        outer.clear()
        return obj.val
      raise TypeError

    self.assertEqual(
        orjson.dumps(outer, default=default), b'{"fd":{"k":1},"b":2}'
    )

  def test_recursion_limit(self):
    cur = 1
    for _ in range(255):
      cur = self.frozendict_cls({"k": cur})
    self.assertTrue(orjson.dumps(cur).startswith(b'{"k":' * 255))
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps(self.frozendict_cls({"k": cur}))

  def test_non_str_key_mutates_parent_dict(self):
    d = {}

    class EvilTz(datetime.tzinfo):

      def utcoffset(self, dt):
        d.clear()
        d.update({f"k{i}": i for i in range(64)})
        return datetime.timedelta(0)

      def dst(self, dt):
        return datetime.timedelta(0)

      def tzname(self, dt):
        return "UTC"

    d["fd"] = self.frozendict_cls(
        {datetime.datetime(2020, 1, 1, tzinfo=EvilTz()): 1}
    )
    d["b"] = ["x" * 100]
    loaded = orjson.loads(
        orjson.dumps(d, option=orjson.OPT_NON_STR_KEYS | orjson.OPT_SORT_KEYS)
    )
    self.assertIsInstance(loaded, dict)


class OrjsonCompatibilityTest(unittest.TestCase):

  def test_utc_offset_has_no_hour_24(self):
    for seconds, expected in (
        (21570, "+06:00"),
        (86369, "+23:59"),
        (86370, "+23:59"),
        (86399, "+23:59"),
        (-86399, "-23:59"),
    ):
      tz = datetime.timezone(datetime.timedelta(seconds=seconds))
      self.assertEqual(
          orjson.dumps(datetime.datetime(2026, 1, 1, tzinfo=tz)),
          f'"2026-01-01T00:00:00{expected}"'.encode(),
      )

  def test_enum_and_none_keys(self):
    class Key(enum.Enum):
      TEXT = 'a"b'
      NUMBER = 2
      NONE = None
      NESTED = Colour.RED
      TUPLE = (1, 2)

    for key, expected in (
        (Colour.RED, b'{"red":1}'),
        (Key.TEXT, b'{"a\\"b":1}'),
        (Key.NUMBER, b'{"2":1}'),
        (Key.NONE, b'{"null":1}'),
        (Key.NESTED, b'{"red":1}'),
        (None, b'{"null":1}'),
    ):
      for option in (0, orjson.OPT_SORT_KEYS):
        self.assertEqual(
            orjson.dumps({key: 1}, option=orjson.OPT_NON_STR_KEYS | option),
            expected,
        )
      with self.assertRaises(orjson.JSONEncodeError):
        orjson.dumps({key: 1})
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps({Key.TUPLE: 1}, option=orjson.OPT_NON_STR_KEYS)

  def test_enum_key_whose_value_never_ends(self):
    class Endless(enum.Enum):
      ONE = 1

      @property
      def value(self):
        return self

    for option in (0, orjson.OPT_SORT_KEYS):
      with self.assertRaises(orjson.JSONEncodeError):
        orjson.dumps(
            {Endless.ONE: 1}, option=orjson.OPT_NON_STR_KEYS | option
        )

  def test_non_str_keys_sort_by_what_is_written(self):
    class Text(str):
      pass

    class Number(int):
      pass

    value = {
        "zz": 0,
        uuid.UUID(int=0xF << 124): 1,
        Text("q"): 2,
        Number(7): 3,
        float("nan"): 4,
        Colour.RED: 5,
        "a": 6,
        "0": 7,
        True: 8,
    }
    self.assertEqual(
        orjson.dumps(
            value, option=orjson.OPT_NON_STR_KEYS | orjson.OPT_SORT_KEYS
        ),
        b'{"0":7,"7":3,"a":6,"f0000000-0000-0000-0000-000000000000":1,'
        b'"null":4,"q":2,"red":5,"true":8,"zz":0}',
    )

  @unittest.skipIf(np is None, "numpy is not installed")
  def test_numpy_indent(self):
    option = orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2
    for dtype in ("f2", "f4", "f8"):
      self.assertEqual(
          orjson.dumps(np.array([[1.5], [2]], dtype=dtype), option=option),
          b"[\n  [\n    1.5\n  ],\n  [\n    2.0\n  ]\n]",
      )
      self.assertEqual(
          orjson.dumps(np.zeros((1, 0), dtype=dtype), option=option),
          b"[\n  []\n]",
      )
    self.assertEqual(
        orjson.dumps(
            {"a": np.array(["2026-01-01"], dtype="M8[s]")}, option=option
        ),
        b'{\n  "a": [\n    "2026-01-01T00:00:00"\n  ]\n}',
    )

  @unittest.skipIf(np is None, "numpy is not installed")
  def test_numpy_float16_digits(self):
    option = orjson.OPT_SERIALIZE_NUMPY
    array = np.array([0.2368, -0.0, np.nan, np.inf], dtype="f2")
    self.assertEqual(
        orjson.dumps(array, option=option), b"[0.2368164,-0.0,null,null]"
    )
    self.assertEqual(orjson.dumps(array[0], option=option), b"0.2368164")

  @unittest.skipIf(np is None, "numpy is not installed")
  def test_numpy_datetime64_ignores_passthrough_datetime(self):
    option = orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_PASSTHROUGH_DATETIME
    value = np.datetime64("2026-01-01")
    self.assertEqual(
        orjson.dumps([value, np.array([value])], option=option),
        b'["2026-01-01T00:00:00",["2026-01-01T00:00:00"]]',
    )
    with self.assertRaises(orjson.JSONEncodeError):
      orjson.dumps([value, datetime.datetime(2026, 1, 1)], option=option)


if __name__ == "__main__":
  unittest.main()
