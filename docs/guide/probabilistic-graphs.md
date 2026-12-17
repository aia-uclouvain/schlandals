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

# Probabilistic graphs

In a probabilistic graph, each edge is present with its own probability, independently of the
others. The question is the probability that a source node reaches a target node. This chapter
answers it for the graph below, from A to E, with the example
`python/examples/probabilistic_graph.py`, and finds which edges matter the most.

![A probabilistic graph over A, B, C, D and E](../_static/pg.svg)

```{code-cell} python
from probabilistic_graph import EDGES, enumerated, not_connected

EDGES
```

## The encoding

- each edge is a **distribution** of two values, present and absent, of weights $p$ and $1 - p$;
- each node is an **existential variable**, true if the source reaches it;
- each edge $(u, v)$ gives the clause $v \leftarrow u, \mathit{present}(u, v)$: if the source
  reaches $u$ and the edge is present, it reaches $v$;
- the query adds the fact $s$, the source, and the clause $\lnot t$, the target.

The clauses have a model exactly when the present edges do not connect $s$ to $t$: the
existential variables are then true on the nodes that $s$ reaches, and false elsewhere. So the
count is the probability that the source does **not** reach the target, and the probability that
it does is one minus it.

```{code-cell} python
:tags: [hide-output]
import inspect

print(inspect.getsource(not_connected))
```

```{code-cell} python
import schlandals

problem, weights = not_connected(EDGES, "A", "E")
connected = 1 - schlandals.solve(problem, weights).estimate
print(f"P(A reaches E) = {connected:.6f}, by enumeration {enumerated(EDGES, 'A', 'E'):.6f}")
```

## Which edges matter

The circuit of the query gives the derivative of its count with respect to each weight, its
*outside values* (see [Compilation](compilation.md)). The weight of "present" is $p(e)$ and the
one of "absent" is $1 - p(e)$, so, by the chain rule,

$$
\frac{\partial P(\text{not connected})}{\partial p(e)}
  = \frac{\partial P}{\partial w_{e,\text{present}}} \cdot \frac{\partial w_{e,\text{present}}}{\partial p(e)}
  + \frac{\partial P}{\partial w_{e,\text{absent}}} \cdot \frac{\partial w_{e,\text{absent}}}{\partial p(e)}
  = \mathit{outside}_{e,\text{present}} - \mathit{outside}_{e,\text{absent}},
$$

and the derivative of $P(\text{connected})$ is its opposite.

```{code-cell} python
circuit = schlandals.compile(problem, weights).exact
_, outside = circuit.outside(weights)
for (u, v, p), (present, absent) in zip(EDGES, outside):
    print(f"{u} -> {v} (p = {p}): {absent - present:.4f}")
```

The path A → C → E carries most of the probability: making A → C or C → E more reliable helps
the most, B → D almost nothing.

## The example

The whole example, which also reads the same graph from a `.graph` file and checks every result
against the enumeration of the $2^6$ subgraphs (the derivatives by central differences):

```{literalinclude} ../../python/examples/probabilistic_graph.py
:language: python
```

```{code-cell} python
import probabilistic_graph

probabilistic_graph.main()
```
