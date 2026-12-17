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

# Learning

The weights of the distributions can be learnt by gradient descent: the queries are compiled
once, then evaluated, with their gradient, for the weights that a model or a neural network
gives at each step. Schlandals computes the probabilities and their gradients; the parameters,
the loss and the optimiser are PyTorch's.

## Queries

{class}`~schlandals.Queries` compiles a list of problems, the queries, once. The weights given to
it only decide the structure of the circuits (a value of weight 0 is left out), so uniform
weights are a good choice when nothing is known.

```{code-cell} python
import schlandals

def query(clauses):
    builder = schlandals.ProblemBuilder()
    a = builder.add_distribution(2)
    b = builder.add_distribution(2)
    for clause in clauses(a, b):
        builder.add_clause(clause)
    return builder.build()

problems = [
    query(lambda a, b: [[-a[0]]]),            # not a0: probability a1
    query(lambda a, b: [[-a[0], -b[0]]]),     # not (a0 and b0): probability 1 - a0 b0
]
uniform = [[0.5, 0.5], [0.5, 0.5]]
queries = schlandals.Queries(problems, [uniform, uniform])
queries
```

{meth}`~schlandals.Queries.forward` evaluates them for log-weights, all of them or those of
given indexes: for each one, the logarithms of the lower and upper bounds of its probability
(equal for a query compiled exactly), and the *shares*, the derivatives of these logarithms in
each log-weight, $\mu_{dv} = \partial \ln f / \partial \ln p_{dv}$.

```{code-cell} python
import math

log_weights = [[math.log(0.3), math.log(0.7)], [math.log(0.6), math.log(0.4)]]
values, lower_shares, upper_shares = queries.forward([log_weights, log_weights])
[(math.exp(lb), math.exp(ub)) for lb, ub in values], lower_shares[1]
```

The weights are taken as free: a query's count is the sum, over its models, of the products of
their weights, and its shares are the derivatives of that polynomial. The models of the second
query are $(a_1, b_0)$, $(a_1, b_1)$ and $(a_0, b_1)$, so

$$
f = a_1 b_0 + a_1 b_1 + a_0 b_1 = 0.7 \times 0.6 + 0.7 \times 0.4 + 0.3 \times 0.4 = 0.82,
$$

which is $1 - a_0 b_0$ when each distribution sums to 1. The share of $a_0$ is, step by step,

$$
\frac{\partial \ln f}{\partial \ln a_0}
  = \frac{\partial \ln f}{\partial f} \cdot \frac{\partial f}{\partial a_0} \cdot \frac{\partial a_0}{\partial \ln a_0}
  = \frac{1}{f} \cdot b_1 \cdot a_0
  = \frac{0.4 \times 0.3}{0.82} \approx 0.1463,
$$

the first factor from $\ln f$, the second from the only model with $a_0$, $(a_0, b_1)$, and the
third from $a_0 = e^{\ln a_0}$. The shares of a distribution need not sum to 0: the
normalisation is the network's (a `log_softmax`), and PyTorch differentiates through it.

## A PyTorch layer

{class}`schlandals.torch.QueryLayer` makes the queries a differentiable function of PyTorch
tensors: given one list of 1-D tensors of log-weights per evaluated query, it returns one row
`[ln f_lb, ln f_ub]` per query, and its backward pass multiplies the incoming gradients by the
shares. Here, two coins are learnt from the probabilities of the two queries, 0.7 and 0.82.

```{code-cell} python
import torch
from schlandals.torch import QueryLayer

layer = QueryLayer(queries)
logits = [torch.zeros(2, requires_grad=True), torch.zeros(2, requires_grad=True)]
target = torch.tensor([0.7, 0.82], dtype=torch.float64)
optimiser = torch.optim.Adam(logits, lr=0.05)
for step in range(500):
    log_weights = [torch.log_softmax(l, dim=0) for l in logits]
    probability = layer([log_weights, log_weights]).mean(dim=1).exp()
    loss = ((probability - target) ** 2).sum()
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
[torch.softmax(l, dim=0).tolist() for l in logits]
```

The coins are back at $a_0 = 0.3$ and $b_0 = 0.6$. The same tensor may be given to several
queries, and its gradients add up. With `indexes`, the layer evaluates the queries of these
indexes, with repetitions, which is how a batch evaluates the query of each of its examples.

A query compiled with bounds (see [Compilation](compilation.md)) gives two different values; the
loss is then the mean of the losses of the two bounds (Dierckx, Dubray and Nijssen, IJCAI 2025),
which, for a negative log-likelihood, is `-layer(...).mean(dim=1)`.

## Learning from sums of digits

The example `python/examples/digit_addition.py` is the "MNIST addition" task of DeepProbLog
(Manhaeve et al., NeurIPS 2018), on the 8 × 8 digits of scikit-learn: a network sees pairs of
images and only the sum of their digits, never the digits themselves, and learns to recognise
them. Each image is a distribution of 10 values whose log-weights the network outputs, and the
19 queries "the sum is $s$" are compiled once.

```{literalinclude} ../../python/examples/digit_addition.py
:language: python
```

```{code-cell} python
import digit_addition

digit_addition.main(["--epochs", "10"])
```

`python/examples/learn_parameters.py` learns the probabilities of the edges of a probabilistic
graph from observed probabilities of connection between pairs of nodes.
