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

# Search

{func}`~schlandals.solve` computes the probability of a problem by a search over its
distributions: it chooses a distribution, tries each of its values, propagates the clauses,
splits what is left into independent components, and keeps the components it has counted in a
cache (Dubray, Schaus and Nijssen, CP 2023). It returns a {class}`~schlandals.Solution`: a lower
and an upper bound on the probability, and their geometric mean as an estimate.

This chapter uses the probability that two nodes of the power grid of Serbia are not connected,
a graph of 113 edges.

```{code-cell} python
import schlandals

problem, weights = schlandals.read("../../tests/perf/Serbia.graph", "58 61")
solution = schlandals.solve(problem, weights)
print(problem)
print(solution)
```

## Exact and rounded

Without a limit, the search explores the whole problem and the bounds meet, up to the rounding:
the counts are kept as logarithms in floating point, and every operation on the lower bound is
rounded down and every operation on the upper bound up, so that the probability is always
between them. `log_lower` and `log_upper` give the bounds of probabilities too small for a
float.

```{code-cell} python
solution.lower, solution.upper, solution.log_lower
```

## Approximations with a guarantee

With an `epsilon`, the search stops as soon as the bounds $\ell \le p \le u$ satisfy
$u \le \ell (1 + \varepsilon)^2$. The estimate $\sqrt{\ell u}$ is then within a factor
$1 + \varepsilon$ of the probability: from $\ell \le p$ and $u \le \ell (1 + \varepsilon)^2$,
$\sqrt{\ell u} \le \ell (1 + \varepsilon) \le p (1 + \varepsilon)$, and symmetrically
$\sqrt{\ell u} \ge u / (1 + \varepsilon) \ge p / (1 + \varepsilon)$ (Dubray, Schaus and Nijssen,
CP 2024). `Solution.epsilon` is the factor that the bounds found guarantee.

```{code-cell} python
config = schlandals.SearchConfig(epsilon=0.1)
approximate = schlandals.solve(problem, weights, config=config)
print(approximate, approximate.epsilon)
```

The search is depth-first, and the bounds only meet the guarantee late in it. **Limited
discrepancy search** (`lds=True`) explores instead by iterations, each one allowing more choices
that differ from the heuristic's preferred values, and tests the bounds between them: it reaches
the guarantee much earlier on most problems. Without an `epsilon`, it is an anytime search that
ends with the exact probability.

```{code-cell} python
lds = schlandals.solve(problem, weights, config=schlandals.SearchConfig(epsilon=0.1, lds=True))
print(lds, lds.epsilon)
```

With `approximate_subproblems=True`, each component of the search stops on its own bounds, with
an epsilon shared among the components so that the guarantee holds at the root.

## Limits

`time_limit` stops the search after that many seconds, and `memory_limit` empties the cache when
it takes more than that many megabytes (its table and its keys and entries, as estimated by the
solver, which is what grows during the search). A search stopped by its time limit returns the
bounds it has, with no guarantee: here, at once.

```{code-cell} python
stopped = schlandals.solve(problem, weights, config=schlandals.SearchConfig(time_limit=0))
print(stopped, stopped.epsilon)
```

## Heuristics and caching

`branching` chooses the distribution to branch on, from the implication graph of the clauses
(an edge from a clause to another when the head of the first is in the body of the second):

- `Branching.MIN_IN_DEGREE`, the default, takes a distribution of a clause with the fewest active
  parents, starting at the roots of the implication graph and descending along it;
- `Branching.MIN_OUT_DEGREE` takes a distribution of a clause with the fewest active children,
  starting from the leaves;
- `Branching.BEAM_FRONTIER` follows an order of the existential variables computed once, after
  preprocessing, by a beam search from the roots that keeps the frontier of the order small (the
  variables already ordered with a neighbour not yet ordered). On a graph query, it sweeps the
  nodes from the source, deciding each edge when both its ends are reached.
  {func}`~schlandals.structure` gives the largest frontier of that order (`sweep_width`).

Which is faster depends on the problem. `caching` decides what identifies a sub-problem in the
cache: `Caching.HYBRID`, the default, its variables and clauses; `Caching.OMIT_BINARY` and
`Caching.OMIT_IMPLICIT` leave some clauses out of the key, for smaller keys and more hits.
`clause_learning=True` learns a clause from each conflict of the propagation (off by default).

```{code-cell} python
for branching in [
    schlandals.Branching.MIN_IN_DEGREE,
    schlandals.Branching.MIN_OUT_DEGREE,
    schlandals.Branching.BEAM_FRONTIER,
]:
    config = schlandals.SearchConfig(branching=branching)
    print(branching, schlandals.solve(problem, weights, config=config).estimate)
```

## The most probable model

With `semiring="max"`, the search computes the weight of the most probable model instead of the
sum of the models: the largest product of one weight per distribution among the choices that
satisfy the problem. The model itself is given by a compiled circuit (see the next chapter).

```{code-cell} python
schlandals.solve(problem, weights, semiring="max")
```

## Statistics

{func}`~schlandals.set_data_log` records statistics of the following runs (time, nodes of the
search, cache) to a file, as JSON lines; `set_data_log(None)` stops it. The search never prints.
