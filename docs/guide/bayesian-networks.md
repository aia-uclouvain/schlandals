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

# Bayesian networks

A Bayesian network is a directed acyclic graph over random variables, with a conditional
probability table (CPT) for each variable: the distribution of its values for each assignment
of its parents. This chapter computes marginal and conditional probabilities in the network
below, of four binary variables, with the example `python/examples/bayesian_network.py`.

![A Bayesian network over A, B, C and D](../_static/bn.svg)

```{code-cell} python
from bayesian_network import NETWORK, encode, enumerated

for variable, (parents, cpt) in NETWORK.items():
    print(variable, "given", parents or "nothing", ":", cpt)
```

## The encoding

The encoding is the one of weighted model counting (Chavira and Darwiche, "On probabilistic
inference by weighted model counting", Artificial Intelligence, 2008), with the distributions
kept as such instead of being encoded by clauses:

- each line of a CPT is a **distribution**, whose values are the values of the variable: the
  CPT of B has two lines, $P(B \mid a_0)$ and $P(B \mid a_1)$, so two distributions;
- each value of each variable is an **existential variable**, its indicator;
- for each line and each value $v$, a clause says that the values of the parents and the value
  $v$ chosen in their line imply the value of the child, $b_v \leftarrow a_0, P(B \mid a_0) = v$.

Any choice of one value per line gives exactly one value to each variable, from the roots down,
and its weight is the product of the weights chosen, the lines that are not used included. Those
sum to 1, so the mass of the choices that give an assignment is its probability in the network.

**Evidence**, such as $D = d_0$, is a clause per other value of the variable, $\lnot d_1$: the
count of the problem is then the probability of the evidence, the mass of the choices that do not
give $D = d_1$.

```{code-cell} python
:tags: [hide-output]
import inspect

print(inspect.getsource(encode))
```

## Marginals and conditionals

```{code-cell} python
import schlandals

problem, weights = encode(NETWORK, {"D": 0})
print(problem)
solution = schlandals.solve(problem, weights)
print(f"P(D = d0) = {solution.estimate:.6f}, by enumeration {enumerated(NETWORK, {'D': 0}):.6f}")
```

The 9 distributions are the 9 lines of the CPTs, and the 8 existential variables the indicators
of the 8 values. A conditional probability is the ratio of two counts:

```{code-cell} python
def probability(evidence):
    problem, weights = encode(NETWORK, evidence)
    return schlandals.solve(problem, weights).estimate

probability({"B": 1, "D": 0}) / probability({"B": 1})
```

## Other parameters, without a new search

Compiled, the query is an arithmetic circuit that gives its probability for any weights of the
same distributions: here, $P(D = d_0)$ for several priors on A, whose CPT is the first
distribution. See [Compilation](compilation.md).

```{code-cell} python
circuit = schlandals.compile(problem, weights).exact
for a0 in [0.1, 0.5, 0.9]:
    print(a0, circuit.evaluate([[a0, 1 - a0]] + weights[1:]))
```

## The example

The whole example, which checks every result against the enumeration of the joint distribution:

```{literalinclude} ../../python/examples/bayesian_network.py
:language: python
```

```{code-cell} python
import bayesian_network

bayesian_network.main()
```

Networks are also read from files in the UAI format, or from DIMACS files with distributions
(see [File formats](file-formats.md)).
