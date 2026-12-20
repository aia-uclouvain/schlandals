"""Schlandals: probabilistic inference by projected weighted model counting on Horn clauses.

A problem is a set of Horn clauses over Boolean variables: the values of distributions (the
probabilistic variables) and existential variables. Its probability is the mass of the choices
of one value per distribution that some assignment of the existential variables extends to a
model of the clauses. ``solve`` computes it, or bounds on it, by search; ``compile`` gives
arithmetic circuits that compute it for any weights, with its derivatives.

>>> import schlandals
>>> builder = schlandals.ProblemBuilder()
>>> a = builder.add_distribution(2)
>>> b = builder.add_distribution(2)
>>> x = builder.add_existential_variable()
>>> (a, b, x)
(range(1, 3), range(3, 5), 5)
>>> builder.add_clause([x, -a[0], -b[0]])   # x <- a0, b0
>>> builder.add_clause([-x])                # x is false
>>> problem = builder.build()
>>> round(schlandals.solve(problem, [[0.2, 0.8], [0.3, 0.7]]).estimate, 9)
0.94

Problems are also read from files (``read``). ``Queries`` are compiled once and evaluated, with
their derivatives, for the weights a neural network gives; ``schlandals.torch`` makes them a
PyTorch layer. The documentation, with a guide, is at https://aia-uclouvain.github.io/schlandals/.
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
    __version__,
    compile,
    num_threads,
    set_data_log,
    set_num_threads,
    solve,
    structure,
)
from .readers import problem_of, read, read_cnf, read_graph, read_uai

__all__ = [
    "__version__",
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
    "structure",
]
