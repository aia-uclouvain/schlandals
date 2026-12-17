"""Queries as a differentiable PyTorch layer (needs ``torch``: ``pip install schlandals[torch]``).

A neural network outputs the log-weights of (some of) the distributions of each example, usually
with a ``log_softmax``; the queries, compiled once (``schlandals.Queries``), give the logarithm of
the probability of each example's query, and its gradient. The network, the loss and the
optimiser are PyTorch's: the layer is a function in its graph and takes no step.

The output of the layer has one row per evaluated query, ``[ln f_lb, ln f_ub]``: the logarithms
of the lower and the upper bounds of its probability (equal for an exactly compiled query). For
a query compiled with bounds, Dierckx, Dubray and Nijssen ("Learning from Logical Constraints with
Lower- and Upper-Bound Arithmetic Circuits", IJCAI 2025) take the mean of the losses of the two
bounds; for a negative log-likelihood, that is ``-output.mean(dim=1)``.

**The backward pass, step by step.** For an evaluated query, write ``g_lb`` and ``g_ub`` for the
incoming gradients, the derivatives of the loss ``L`` in its two outputs ``ln f_lb`` and
``ln f_ub``, and ``mu_lb[d][v]``, ``mu_ub[d][v]`` for the shares that ``Queries.forward`` returns,
the derivatives of ``ln f_lb`` and ``ln f_ub`` in the log-weight ``ln p[d][v]``.

1. ``L`` depends on ``ln p[d][v]`` only through the two outputs, so by the chain rule
   ``dL/d ln p[d][v] = g_lb * d ln f_lb / d ln p[d][v] + g_ub * d ln f_ub / d ln p[d][v]``.
2. The two derivatives are the shares, so ``dL/d ln p[d][v] = g_lb * mu_lb[d][v] + g_ub *
   mu_ub[d][v]``: what ``backward`` returns for the log-weights.
3. PyTorch goes on through the ``log_softmax`` (or whatever gave the log-weights) itself.

For an exact query ``mu_lb = mu_ub``, and the gradient is ``(g_lb + g_ub) * mu``. The shares are
exact derivatives in the log-weights taken as free, so the weights of a distribution need not
sum to 1.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from ._schlandals import InvalidArgumentError, Queries

__all__ = ["QueryLayer", "query_function"]


class _QueryFunction(torch.autograd.Function):
    """The evaluation of queries, with ``Queries.forward``, and its backward pass (see the module
    documentation). The log-weights are given flat, the distributions of each evaluated query one
    after the other, ``shape`` giving their number per query."""

    @staticmethod
    def forward(ctx, queries: Queries, indexes: Optional[List[int]], shape: List[int], *log_weights: torch.Tensor):
        nested = []
        i = 0
        for n in shape:
            nested.append([t.detach().to(torch.float64).cpu().tolist() for t in log_weights[i : i + n]])
            i += n
        values, lower, upper = queries.forward(nested, indexes)
        ctx.lower, ctx.upper, ctx.shape = lower, upper, shape
        reference = log_weights[0] if log_weights else None
        dtype = reference.dtype if reference is not None else torch.float64
        device = reference.device if reference is not None else None
        ctx.dtype, ctx.device = dtype, device
        return torch.tensor(values, dtype=dtype, device=device).reshape(len(shape), 2)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        incoming = grad.detach().to(torch.float64).cpu().tolist()
        grads = []
        for i, n in enumerate(ctx.shape):
            g_lb, g_ub = incoming[i]
            for d in range(n):
                g = [g_lb * lb + g_ub * ub for lb, ub in zip(ctx.lower[i][d], ctx.upper[i][d])]
                grads.append(torch.tensor(g, dtype=ctx.dtype, device=ctx.device))
        return (None, None, None, *grads)


def query_function(
    queries: Queries,
    log_weights: Sequence[Sequence[torch.Tensor]],
    indexes: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """The log-probabilities ``[ln f_lb, ln f_ub]`` of queries, one row per evaluated query, as a
    differentiable function of the log-weights: of every query, with ``log_weights[q]`` for the
    query ``q``, or, with ``indexes``, of the queries of these indexes (in their order, with
    repetitions), with ``log_weights[i]`` for the query ``indexes[i]``. An entry holds one 1-D
    tensor per distribution of its query, the log-weights of its values (minus infinity for a
    weight of 0). The same tensor may serve several entries: its gradients are added."""
    flat = []
    shape = []
    for entry in log_weights:
        shape.append(len(entry))
        for t in entry:
            if not isinstance(t, torch.Tensor) or t.dim() != 1:
                raise InvalidArgumentError(
                    "log_weights: every distribution must be a 1-D tensor of the log-weights of its values"
                )
            flat.append(t)
    return _QueryFunction.apply(queries, None if indexes is None else list(indexes), shape, *flat)


class QueryLayer(torch.nn.Module):
    """A layer of compiled queries: ``layer(log_weights, indexes)`` is ``query_function(queries,
    log_weights, indexes)``. It has no parameter."""

    def __init__(self, queries: Queries):
        super().__init__()
        self.queries = queries

    def forward(
        self,
        log_weights: Sequence[Sequence[torch.Tensor]],
        indexes: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        return query_function(self.queries, log_weights, indexes)

    def extra_repr(self) -> str:
        return f"queries={len(self.queries)}"
