---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Schlandals

Schlandals is a library for probabilistic inference by *projected weighted model counting*
(PWMC) on Horn clauses. A problem is a set of Horn clauses over two kinds of Boolean variables:

- the values of *distributions*, the **probabilistic** variables: each distribution is a set of
  weighted values of which exactly one is chosen;
- **existential** variables, with no weight.

Its probability is the mass of the choices of one value per distribution that some assignment
of the existential variables extends to a model of the clauses:

$$
P = \sum_{x} w(x) \, \big[\exists y \, . \, \varphi(x, y)\big],
$$

the count being *projected* on the probabilistic variables $x$. Bayesian networks,
probabilistic graphs and probabilistic logic programs are encoded so. Schlandals

- **searches** for the probability, exactly or with anytime bounds that come with an
  approximation guarantee;
- **compiles** a problem into arithmetic circuits, which give its probability for any weights,
  its gradient, or its most probable model, without a new search;
- **learns** the weights of the distributions, as a differentiable layer of PyTorch.

```{code-cell} python
import schlandals

builder = schlandals.ProblemBuilder()
a = builder.add_distribution(2)          # the values a[0] and a[1] of a distribution
b = builder.add_distribution(2)
x = builder.add_existential_variable()
builder.add_clause([x, -a[0], -b[0]])    # x <- a0, b0
builder.add_clause([-x])                 # x is false
problem = builder.build()

# The probability that a0 and b0 are not both chosen: 1 - 0.2 * 0.3
schlandals.solve(problem, [[0.2, 0.8], [0.3, 0.7]]).estimate
```

The engine is a Rust crate, and Schlandals is used from its Python package, `schlandals`. The
[guide](guide/modelling.md) goes from modelling a problem to learning its weights, with examples
that are run when this documentation is built; the [API reference](api.md) lists everything in
the package. The Rust API is documented on [docs.rs](https://docs.rs/schlandals) and, with its
private items, [here](https://aia-uclouvain.github.io/schlandals/rust-api/schlandals/index.html).
If you need to use Schlandals from Rust, or need a feature it does not have, open an
[issue](https://github.com/aia-uclouvain/schlandals/issues) or contact us.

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

and, for the approximations with guarantees (`epsilon`, limited discrepancy search),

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

```{toctree}
:maxdepth: 2
:caption: Getting started

install
```

```{toctree}
:maxdepth: 2
:caption: Guide

guide/modelling
guide/bayesian-networks
guide/probabilistic-graphs
guide/file-formats
guide/search
guide/compilation
guide/learning
```

```{toctree}
:maxdepth: 2
:caption: Extending

extending/semiring
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
Rust API (all items) <https://aia-uclouvain.github.io/schlandals/rust-api/schlandals/index.html>
contributing
```
