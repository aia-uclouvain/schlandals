# Contributing

This page is for people who change Schlandals itself. Issues and pull requests are welcome on
[GitHub](https://github.com/aia-uclouvain/schlandals).

## Where things are

- `src/`: the Rust crate, the solver. Its documentation (`cargo doc --open`, or the
  [all-items Rust API](https://aia-uclouvain.github.io/schlandals/rust-api/schlandals/index.html))
  starts with a map of its modules and documents the derivations of the bounds, the rounding and
  the cache.
- `src/bindings/`: the Python bindings (PyO3), built with the feature `python`.
- `python/schlandals/`: the Python package around them: the readers of the file formats
  (`readers.py`) and the PyTorch layer (`torch.py`). `python/tests/` holds its tests (pytest),
  `python/examples/` the examples that this documentation runs.
- `tests/oracle_tests.rs`: the specification tests of the solver, against a brute-force
  enumeration on random instances; `tests/semiring_guide.rs`: the examples of [Adding a
  semiring](extending/semiring.md); `tests/instances/`: the instances of the Python tests.
- `docs/`: this documentation (Sphinx and MyST notebooks, every code cell run at each build).
- `BACKLOG.md`: what is known to be left to do.

## Before a pull request

Every change comes with tests for what it changes, and passes:

```
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo clippy --all-targets --locked --features python -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked
python3 scripts/check_layering.py
cargo test --release --locked
maturin develop --release && pytest
sphinx-build -W docs docs/_build        # if the documentation or the API changed
```

The CI runs them at each push, with the safety net below, and the documentation is built and
published at each push on `main`.

- **The layering.** The modules of the crate are in layers (`scripts/check_layering.py` lists
  them): a module only uses modules of its layer and of the layers below, and there is no cycle.
- **The safety net.** `python3 scripts/check_safety_net.py` breaks each mechanism of the solver
  on purpose (propagation, components, cache, ...) and checks that the tests notice. Run it after
  changing one of the functions it mutates: the text it replaces must still exist.
