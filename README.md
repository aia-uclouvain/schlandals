![CI](https://github.com/aia-uclouvain/schlandals/actions/workflows/rust.yml/badge.svg)

# Schlandals

Probabilistic inference by _projected weighted model counting_ on Horn clauses. Describe a
problem as distributions, existential variables and Horn clauses (Bayesian networks,
probabilistic graphs and probabilistic logic programs are encoded so), then

- **search** for its probability, exactly or with anytime bounds that come with an
  approximation guarantee;
- **compile** it into arithmetic circuits, which give its probability for any weights, its
  gradient and its most probable model without a new search;
- **learn** the weights of its distributions, as a differentiable PyTorch layer.

Schlandals is a Python package, `schlandals`, built on a Rust engine. It is not on PyPI yet:
install it from a checkout, with a [Rust toolchain](https://rustup.rs),

```
pip install .            # pip install ".[torch]" for the PyTorch layer
```

```python
import schlandals

builder = schlandals.ProblemBuilder()
a = builder.add_distribution(2)          # the values a[0] and a[1] of a distribution
b = builder.add_distribution(2)
x = builder.add_existential_variable()
builder.add_clause([x, -a[0], -b[0]])    # x <- a0, b0
builder.add_clause([-x])                 # x is false
problem = builder.build()

schlandals.solve(problem, [[0.2, 0.8], [0.3, 0.7]]).estimate   # 1 - 0.2 * 0.3 = 0.94
```

## Documentation

Everything is in the **[Schlandals documentation](https://aia-uclouvain.github.io/schlandals/)**:
installation, a guide from modelling to learning (with Bayesian networks, probabilistic graphs
and the file formats), the API reference, and how to contribute. The examples are in
[`python/examples`](python/examples). If you need Schlandals from Rust, or a feature it does not
have, open an issue.

## Citing

If you use Schlandals, please cite

```bibtex
@InProceedings{schlandals,
  author    = {Dubray, Alexandre and Schaus, Pierre and Nijssen, Siegfried},
  title     = {{Probabilistic Inference by Projected Weighted Model Counting on Horn Clauses}},
  booktitle = {29th International Conference on Principles and Practice of Constraint Programming (CP 2023)},
  year      = {2023},
  doi       = {10.4230/LIPIcs.CP.2023.15},
}
```

and, for the approximations with guarantees,

```bibtex
@InProceedings{schlandals_anytime_approximation,
  author    = {Dubray, Alexandre and Schaus, Pierre and Nijssen, Siegfried},
  title     = {{Anytime Weighted Model Counting With Approximation Guarantees For Probabilistic Inference}},
  booktitle = {30th International Conference on Principles and Practice of Constraint Programming (CP 2024)},
  year      = {2024},
}
```

and, for the learning with lower- and upper-bound circuits,

```bibtex
@InProceedings{schlandals_bounded_learning,
  author    = {Dierckx, Lucile and Dubray, Alexandre and Nijssen, Siegfried},
  title     = {{Learning from Logical Constraints with Lower- and Upper-Bound Arithmetic Circuits}},
  booktitle = {Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence (IJCAI 2025)},
  year      = {2025},
}
```

## License

MIT, see [LICENSE](LICENSE).
