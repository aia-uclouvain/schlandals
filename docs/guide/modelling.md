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

# Modelling

A problem is a {class}`~schlandals.Problem`: distributions, existential variables and Horn
clauses over them. It is built with a {class}`~schlandals.ProblemBuilder`, and has no weights:
they are given to each search or compilation, so that one problem is solved for any weights.

## Variables

Variables are declared before the clauses use them, and are numbered from 1 in the order of
their declaration. `add_distribution(n)` declares a distribution of `n` values and returns their
variables, as a `range`; `add_existential_variable()` declares an existential variable and
returns it, and `add_existential_variables(n)` declares `n` of them.

```{code-cell} python
import schlandals

builder = schlandals.ProblemBuilder()
rain = builder.add_distribution(2)        # rain[0]: it rains, rain[1]: it does not
sprinkler = builder.add_distribution(2)   # sprinkler[0]: it is on, sprinkler[1]: off
wet = builder.add_existential_variable()  # the grass is wet
rain, sprinkler, wet
```

A distribution is a set of mutually exclusive values, exactly one of which is chosen: its values
are the *probabilistic* variables. The existential variables have no weight; the count is
projected on the probabilistic ones (see the [introduction](../index.md)). Declarations can be
interleaved, and the variables of a distribution are always consecutive.

## Clauses

A clause is a list of declared variables, negated for a negative literal, with at most one
positive literal: a Horn clause. Read `[h, -b1, -b2]` as the rule `h <- b1, b2`, `[h]` as the
fact `h`, and `[-b1, -b2]` as `not (b1 and b2)`.

```{code-cell} python
builder.add_clause([wet, -rain[0]])        # the grass is wet if it rains
builder.add_clause([wet, -sprinkler[0]])   # or if the sprinkler is on
builder.add_clause([-wet])                 # the query: the grass is not wet
problem = builder.build()
problem
```

Each call checks what it adds, and raises {class}`~schlandals.InvalidProblemError`, a
`ValueError`, with what is wrong:

```{code-cell} python
try:
    builder.add_clause([wet, rain[0]])
except schlandals.InvalidProblemError as error:
    print(error)
try:
    builder.add_clause([-7])
except schlandals.InvalidProblemError as error:
    print(error)
```

`build` can be called several times, for instance to build queries that share all their clauses
but the last ones.

## Weights

The weights are given to {func}`~schlandals.solve` and {func}`~schlandals.compile` as one list per
distribution, in the order of the distributions, with one weight per value. For a probability,
each list sums to 1; the solver does not require it, and counts the mass of the models whatever
the weights.

```{code-cell} python
weights = [[0.3, 0.7], [0.4, 0.6]]
schlandals.solve(problem, weights)
```

The grass is dry when it does not rain and the sprinkler is off: $0.7 \times 0.6 = 0.42$. The
weights can also be given by their natural logarithms, with `log_weights`, which is what a
neural network outputs after a `log_softmax`; a weight of 0 is a logarithm of `-inf`.

```{code-cell} python
import math

schlandals.solve(problem, log_weights=[[math.log(w) for w in d] for d in weights]).estimate
```

Weights of the wrong shape, negative, or not finite raise
{class}`~schlandals.InvalidArgumentError`:

```{code-cell} python
try:
    schlandals.solve(problem, [[0.3, 0.7]])
except schlandals.InvalidArgumentError as error:
    print(error)
```

The next two chapters encode two kinds of problems this way: [Bayesian
networks](bayesian-networks.md) and [probabilistic graphs](probabilistic-graphs.md).
Problems can also be read from files, in the formats of the [next chapter but
two](file-formats.md).
