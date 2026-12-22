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

# File formats

{func}`~schlandals.read` reads a problem and its weights from a file, in one of three formats,
recognised by their first line: DIMACS with distributions (`p cnf`), the UAI format of Bayesian
networks (`BAYES`), and probabilistic graphs (`DIRECTED` or `UNDIRECTED`). Its second argument is
the query, or the name of a file that holds it; {func}`~schlandals.read_cnf`,
{func}`~schlandals.read_uai` and {func}`~schlandals.read_graph` read one format each. A file
that cannot be read raises `OSError`, a malformed one {class}`~schlandals.InvalidProblemError`
with the file and the line.

This chapter writes the examples of the two previous chapters in each format, and checks that
they give the same probabilities.

```{code-cell} python
import os
import tempfile

import schlandals

directory = tempfile.mkdtemp()

def write(name, content):
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        f.write(content)
    return path
```

## DIMACS with distributions

The DIMACS format of SAT solvers, with the distributions given by lines `c p distribution`
followed by their weights. They are not comments: the values of the distributions are the
variables 1, 2, ..., in the order of the lines, and the variables after them are existential.
The header gives the number of variables and of clauses; each clause is a line of literals ended
by 0, a Horn clause.

The Bayesian network of [the chapter on Bayesian networks](bayesian-networks.md), with the
evidence $D = d_0$, is the file below: the 9 lines of its CPTs are the variables 1 to 18, and the
indicators of $a_0, a_1, b_0, \dots, d_1$ the variables 19 to 26. The line `-3 -19 21 0` is the
clause $b_0 \leftarrow a_0, P(B \mid a_0) = b_0$, and the last one, `-26 0`, the evidence
$\lnot d_1$.

```{code-cell} python
cnf = write("network.cnf", """p cnf 26 19
c p distribution 0.2 0.8
c p distribution 0.6 0.4
c p distribution 0.3 0.7
c p distribution 0.25 0.75
c p distribution 0.75 0.25
c p distribution 1.0 0.0
c p distribution 0.35 0.65
c p distribution 0.8 0.2
c p distribution 0.0 1.0
c CPT of A
-1 19 0
-2 20 0
c CPT of B
-3 -19 21 0
-4 -19 22 0
-5 -20 21 0
-6 -20 22 0
c CPT of C
-7 -19 23 0
-8 -19 24 0
-9 -20 23 0
-10 -20 24 0
c CPT of D
-11 -21 -23 25 0
-12 -21 -23 26 0
-13 -21 -24 25 0
-14 -21 -24 26 0
-15 -22 -23 25 0
-16 -22 -23 26 0
-17 -22 -24 25 0
-18 -22 -24 26 0
c Evidence D = d0
-26 0
""")
problem, weights = schlandals.read(cnf)
problem, schlandals.solve(problem, weights).estimate
```

The query of a DIMACS file, if given, is more clauses in the same format, each ended by 0: the
file without its evidence, read with the query `"-26 0"`, is the same problem.

## UAI

The [UAI format](https://uaicompetition.github.io/uci-2022/file-formats/model-format/) describes
the network itself: `BAYES`, the number of variables and their domain sizes, the number of
tables and the scope of each one, its variable last, then the tables, the last variable of the
scope changing fastest. The query is the evidence: the number of observed variables, then a
variable and its value for each.

```{code-cell} python
uai = write("network.uai", """BAYES
4
2 2 2 2
4
1 0
2 0 1
2 0 2
3 1 2 3

2
0.2 0.8
4
0.6 0.4 0.3 0.7
4
0.25 0.75 0.75 0.25
8
1.0 0.0 0.35 0.65 0.8 0.2 0.0 1.0
""")
problem, weights = schlandals.read(uai, "1 3 0")          # D = d0
print(problem, schlandals.solve(problem, weights).estimate)
problem, weights = schlandals.read(uai, "2 1 1 3 0")      # B = b1 and D = d0
print(problem, schlandals.solve(problem, weights).estimate)
```

The reader encodes the network as the previous chapter does, with two differences: a line with a
single non-zero weight is no distribution (it sets the value of the child), and the lines of a
table with the same weights share one distribution. Here, 6 distributions instead of 9.

## Probabilistic graphs

The first line is `DIRECTED` or `UNDIRECTED`, and each other line an edge: its two nodes and its
probability. The query is the source and the target, and the problem is, as in [the chapter on
probabilistic graphs](probabilistic-graphs.md), the probability that the source does **not**
reach the target. With several targets after the source, it is the probability that the source
does not reach all of them; in an undirected graph, one minus the probability that the source and
the targets are connected (their K-terminal reliability).

```{code-cell} python
graph = write("network.graph", """DIRECTED
A B 0.4
A C 0.8
B D 0.5
C D 0.6
C E 0.7
D E 0.3
""")
problem, weights = schlandals.read(graph, "A E")
1 - schlandals.solve(problem, weights).estimate
```

In an undirected graph, each edge is one distribution that connects its nodes both ways.
