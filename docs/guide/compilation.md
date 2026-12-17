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

# Compilation

{func}`~schlandals.compile` searches a problem as {func}`~schlandals.solve` does, and records the
search as an arithmetic circuit: its leaves are the weights of the values, its other nodes sums
and products. The circuit then gives, each in time linear in its size and without a new search,

- the probability of the problem for **any weights** of its distributions;
- its **outside values**, the derivatives of the probability in each weight;
- the weight of the **most probable model**, and the model.

Compile when the same problem is evaluated many times, for instance during learning; to compute
one probability, {func}`~schlandals.solve` is faster.

```{code-cell} python
import schlandals

builder = schlandals.ProblemBuilder()
rain = builder.add_distribution(2)
sprinkler = builder.add_distribution(2)
wet = builder.add_existential_variable()
builder.add_clause([wet, -rain[0]])
builder.add_clause([wet, -sprinkler[0]])
builder.add_clause([-wet])
problem = builder.build()
weights = [[0.3, 0.7], [0.4, 0.6]]

compilation = schlandals.compile(problem, weights)
circuit = compilation.exact
print(compilation.is_exact, circuit, circuit.value())
```

## Any weights

The weights given to `compile` decide the structure of the circuit: a value of weight 0 is left
out of it. The circuit is then evaluated for any weights of the same distributions, which keep
the weights that were 0 at 0.

```{code-cell} python
circuit.evaluate([[0.5, 0.5], [0.1, 0.9]])
```

## Gradients

{meth}`~schlandals.Circuit.outside` returns the probability and the outside value of each value:
the derivative of the probability in its weight, one list per distribution. The probability is a
polynomial of degree one in each weight; here $f = w_{\text{rain},1} \, w_{\text{sprinkler},1}$,
so the derivative in $w_{\text{rain},1}$ is $w_{\text{sprinkler},1} = 0.6$, and those in the
weights of the values that make the grass wet are 0.

```{code-cell} python
circuit.outside(weights)
```

With `log=True`, the values are their logarithms. [The chapter on probabilistic
graphs](probabilistic-graphs.md) uses the outside values to find the edges that matter, and the
[learning](learning.md) to train the weights.

## The most probable model

In the `"max"` semiring, sums become maxima: the circuit gives the weight of the most probable
model, and {meth}`~schlandals.Compilation.best_model` the model, as the value chosen in each
distribution (numbered from 0).

```{code-cell} python
print(circuit.evaluate(weights, semiring="max"))
print(compilation.best_model(weights))
```

The grass stays dry only if it does not rain and the sprinkler is off: values 1 and 1.

## Bounds

A compilation stopped before the end, by a `time_limit`, an `epsilon`, limited discrepancy
search or approximated sub-problems, gives two circuits instead of one: one counts some of the
models, the other the models and some non-models, so that for **any** weights

$$
\ell(w) \le f(w) \le u(w)
$$

(Dierckx, Dubray and Nijssen, IJCAI 2025). {attr}`~schlandals.Compilation.lower` and
{attr}`~schlandals.Compilation.upper` are the two circuits; `exact` raises
{class}`~schlandals.IncompleteError`. {meth}`~schlandals.Circuit.evaluate_bound` evaluates a
circuit with the rounding of its side, so that the bounds hold despite the floating point.

```{code-cell} python
problem, weights = schlandals.read("../../tests/perf/Serbia.graph", "58 61")
config = schlandals.CompilationConfig(epsilon=0.1, lds=True)
bounded = schlandals.compile(problem, weights, config=config)
print(bounded.is_exact, bounded.lower, bounded.upper)
print(bounded.lower.evaluate_bound(weights), bounded.upper.evaluate_bound(weights))
try:
    bounded.exact
except schlandals.IncompleteError as error:
    print(error)
```

{meth}`~schlandals.Circuit.to_dot` writes a circuit in the DOT language of Graphviz.
