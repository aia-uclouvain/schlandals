"""Schlandals: probabilistic inference by projected weighted model counting on Horn clauses.

A problem is a set of Horn clauses over Boolean variables, some of which are the values of
distributions; its probability is the mass of the choices of one value per distribution that
satisfy the clauses. ``solve`` computes it, or bounds on it, by search; ``compile`` gives
arithmetic circuits that compute it for any weights, with its derivatives.

>>> import schlandals
>>> builder = schlandals.ProblemBuilder()
>>> builder.add_distribution(2)     # the values 1 and 2
>>> builder.add_clause([-1])        # 1 is false
>>> problem = builder.build()
>>> schlandals.solve(problem, [[0.2, 0.8]]).estimate
0.8

Problems are also read from files (``read``). ``Queries`` are compiled once and evaluated, with
their derivatives, for the weights a neural network gives; ``schlandals.torch`` makes them a
PyTorch layer. See the documentation of the Rust crate for the meaning of the settings.
"""

from ._schlandals import (
    Branching,
    Caching,
    Circuit,
    Compilation,
    CompilationConfig,
    IncompleteError,
    InvalidArgumentError,
    InvalidProblemError,
    Problem,
    ProblemBuilder,
    Queries,
    SearchConfig,
    Solution,
    compile,
    num_threads,
    set_data_log,
    set_num_threads,
    solve,
)
from .readers import problem_of, read, read_cnf, read_graph, read_uai

__all__ = [
    "Branching",
    "Caching",
    "Circuit",
    "Compilation",
    "CompilationConfig",
    "IncompleteError",
    "InvalidArgumentError",
    "InvalidProblemError",
    "Problem",
    "ProblemBuilder",
    "Queries",
    "SearchConfig",
    "Solution",
    "compile",
    "num_threads",
    "problem_of",
    "read",
    "read_cnf",
    "read_graph",
    "read_uai",
    "set_data_log",
    "set_num_threads",
    "solve",
]
