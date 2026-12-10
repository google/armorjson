# safe-orjson

A 100% safe Rust (`#![forbid(unsafe_code)]`) rewrite of the `orjson` Python JSON library, built with PyO3 and `fearless_simd`, with zero `unsafe` Rust and zero C dependencies.

> This is not an officially supported Google product. This project is not eligible for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security).

## Highlights

* **100% Safe Rust**: Enforced at compile time with `#![forbid(unsafe_code)]`; eliminates C (`yyjson`) and `unsafe` Rust memory-safety pitfalls while staying resistant to adversarial inputs and reentrant Python callbacks.
* **Free-Threaded Python Support**: Works on both standard CPython and free-threaded Python (PEP 703) without assuming the GIL.
* **Drop-In API Compatibility**: Targets `orjson` 3.13.0 semantics (`dumps`, `loads`, `Fragment`, `JSONDecodeError`, `JSONEncodeError`, and all `OPT_*` flags), supporting `dataclass`, `datetime`, `numpy`, `UUID`, and Python 3.15 `frozendict`.
* **Strict UTF-8 & RFC 8259**: Rejects invalid UTF-8 surrogates and non-conformant JSON inputs.

## Quickstart

```python
import datetime
import safe_orjson  # or: import safe_orjson as orjson

data = {
    "type": "job",
    "created_at": datetime.datetime(1970, 1, 1),
    "values": [1, 2, 3],
}

serialized = safe_orjson.dumps(data, option=safe_orjson.OPT_NAIVE_UTC)
parsed = safe_orjson.loads(serialized)
```

## Benchmarks

Compared against Python's standard library `json` module and upstream `orjson`:

| Metric | `safe-orjson` vs `json` | Upstream `orjson` vs `json` | `safe-orjson` vs Upstream `orjson` |
| :--- | :--- | :--- | :--- |
| Deserialization (`loads`) | 2.22x faster | 3.14x faster | 71% of upstream speed |
| Serialization (`dumps`) | 5.94x faster | 7.82x faster | 76% of upstream speed |
| Overall (Geometric Mean) | 3.64x faster | 4.96x faster | 73% of upstream speed |

## Building & Testing

Requires Rust (1.95+) and [maturin](https://github.com/PyO3/maturin):

```bash
pip install maturin pytest
maturin develop --release
pytest
```

On nightly Rust, you can enable the optional `nightly` feature (`#[optimize(size)]` on cold error paths):

```bash
maturin develop --release --features nightly
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contributor guidelines and CLA requirements.

## License

This project is licensed under `MPL-2.0 AND (Apache-2.0 OR MIT)`, matching upstream [`github.com/ijl/orjson`](https://github.com/ijl/orjson). See [LICENSE](LICENSE), [LICENSE-MPL-2.0](LICENSE-MPL-2.0), [LICENSE-APACHE](LICENSE-APACHE), and [LICENSE-MIT](LICENSE-MIT) for the full license texts.
