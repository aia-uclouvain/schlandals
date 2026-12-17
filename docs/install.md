# Installation

Schlandals is a Python package, `schlandals`, built from a Rust crate. It needs Python 3.9 or
later.

## From source

The package is not on PyPI yet: it is built from a checkout of the repository, with a
[Rust toolchain](https://rustup.rs) and [maturin](https://www.maturin.rs):

```
git clone https://github.com/aia-uclouvain/schlandals.git
cd schlandals
pip install .                  # or, while working on it, maturin develop --release
```

The learning layer, `schlandals.torch`, needs PyTorch, which is not installed with the package:
`pip install ".[torch]"` installs it too.

To run the tests, `pip install pytest` and `pytest`; to build this documentation,
`pip install -r docs/requirements.txt` and `sphinx-build -W docs docs/_build` (the learning
chapter needs PyTorch).

## Rust

The engine is the crate `schlandals`. Its API is documented on
[docs.rs](https://docs.rs/schlandals), but the Python package is the supported way to use
Schlandals: if you need it from Rust, open an
[issue](https://github.com/aia-uclouvain/schlandals/issues) or contact us. The feature
`python` only builds the Python bindings.
