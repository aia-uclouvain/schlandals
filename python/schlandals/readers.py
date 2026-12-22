"""Readers of three input formats, giving a problem and the weights of its values.

- DIMACS with distributions (first line ``p cnf``): the weights of each distribution on a line
  ``c p distribution w1 w2 ...`` (its values are the next variables, numbered from 1), and the
  clauses as in DIMACS, each ended by 0.
- A Bayesian network in the UAI format (first line ``BAYES``), with a query that gives the
  evidence: the number of observed variables, then a variable and its value for each.
- A probabilistic graph (first line ``DIRECTED`` or ``UNDIRECTED``): one edge per line, ``source
  target probability`` (the probability that the edge is up), with a query that gives the source
  and the target; the problem is that the source does not reach the target, so its probability is
  1 minus that of the connection.

The query is the text of the query, or the path of a file that holds it.

The readers are written in Python on purpose: the solver knows no file format, and other
formats are read the same way, by building the problem with a ``ProblemBuilder``.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

from ._schlandals import InvalidProblemError, Problem, ProblemBuilder

Weights = List[List[float]]


def read(path: str | os.PathLike, query: Optional[str] = None) -> Tuple[Problem, Weights]:
    """The problem of the file ``path`` and the weights of its values (``weights[d][v]`` for the
    value ``v`` of the distribution ``d``), the format recognised from its first line (see the
    module documentation).

    Raises ``OSError`` if the file cannot be read, and ``InvalidProblemError`` if it is not in one
    of the formats or describes a problem the solver cannot handle (a distribution without
    value, a clause that is not a Horn clause, a negative weight, ...).
    """
    with open(path) as f:
        header = f.readline()
    if header.startswith("p cnf"):
        return read_cnf(path, query)
    if header.startswith("BAYES"):
        return read_uai(path, _required(query, path, "the evidence"))
    if header.startswith("DIRECTED") or header.startswith("UNDIRECTED"):
        return read_graph(path, _required(query, path, "the source and the target"))
    raise InvalidProblemError(
        f"{path}: unknown format, the first line is not 'p cnf', 'BAYES', 'DIRECTED' or "
        f"'UNDIRECTED': {header.strip()!r}"
    )


def problem_of(distributions: Sequence[Sequence[float]], clauses: Sequence[Sequence[int]]) -> Tuple[Problem, Weights]:
    """The problem of the distributions, given by their weights, and of the clauses, and its
    weights, with the numbering of the input formats: the values of the distributions are the
    variables 1, 2, ... in order, and the variables after them are existential. Raises
    ``InvalidProblemError`` for a weight that is negative or not finite."""
    builder, variables = _builder_of(distributions)
    values = variables[-1].stop - 1 if variables else 0
    largest = max((abs(literal) for clause in clauses for literal in clause), default=0)
    builder.add_existential_variables(max(largest - values, 0))
    for clause in clauses:
        builder.add_clause(list(clause))
    return builder.build(), [list(w) for w in distributions]


def _builder_of(distributions: Sequence[Sequence[float]]) -> Tuple[ProblemBuilder, List[range]]:
    """A builder with the distributions, given by their weights, and the variables of each;
    raises ``InvalidProblemError`` for a weight that is negative or not finite."""
    builder = ProblemBuilder()
    variables = []
    for d, weights in enumerate(distributions):
        for w in weights:
            if not math.isfinite(w):
                raise InvalidProblemError(f"distribution {d} has a weight that is not finite ({w})")
            if w < 0:
                raise InvalidProblemError(f"distribution {d} has a negative weight ({w})")
        variables.append(builder.add_distribution(len(weights)))
    return builder, variables


def read_cnf(path: str | os.PathLike, query: Optional[str] = None) -> Tuple[Problem, Weights]:
    """The problem of a DIMACS file with distributions; ``query`` adds its clauses (DIMACS, each
    ended by 0)."""
    distributions: Weights = []
    clauses: List[List[int]] = []
    with open(path) as f:
        for number, line in enumerate(f, start=1):
            if line.startswith("c p distribution"):
                distributions.append(_floats(line.split()[3:], path, number))
            elif not line.startswith("c") and not line.startswith("p"):
                clause: List[int] = []
                for literal in _ints(line.split(), path, number):
                    if literal == 0:
                        clauses.append(clause)
                        clause = []
                    else:
                        clause.append(literal)
                # A last clause without its 0
                if clause:
                    clauses.append(clause)
    if query is not None:
        clause = []
        for literal in _ints(_query(query).split(), "the query", 1):
            if literal == 0:
                clauses.append(clause)
                clause = []
            else:
                clause.append(literal)
    return problem_of(distributions, clauses)


def read_graph(path: str | os.PathLike, query: str) -> Tuple[Problem, Weights]:
    """The problem of a probabilistic graph: the source of ``query`` does not reach all its
    targets. The query is the source then one or more targets, separated by spaces; with several
    targets, the problem is that at least one of them is not reached (in an undirected graph, the
    complement of the K-terminal reliability of the source and the targets). Each edge is a
    distribution (up, down); the nodes are existential variables after the values of the
    distributions."""
    with open(path) as f:
        tokens = f.read().split()
    if not tokens or tokens[0] not in ("DIRECTED", "UNDIRECTED"):
        raise InvalidProblemError(f"{path}: the first word must be DIRECTED or UNDIRECTED")
    directed = tokens[0] == "DIRECTED"
    if (len(tokens) - 1) % 3 != 0:
        raise InvalidProblemError(f"{path}: every edge must be 'source target probability'")
    # The names of the nodes in the order in which they first appear, and the edges as
    # (source, target) names, with their probabilities
    names: Dict[str, None] = {}
    distributions: Weights = []
    edges: List[Tuple[str, str]] = []
    for i in range(1, len(tokens), 3):
        for name in tokens[i : i + 2]:
            names.setdefault(name)
        up = _floats([tokens[i + 2]], path, None)[0]
        distributions.append([up, 1.0 - up])
        edges.append((tokens[i], tokens[i + 1]))
    ends = _query(query).split()
    if len(ends) < 2:
        raise InvalidProblemError(f"query: must be the source and one or more targets, got {query!r}")
    for end in ends:
        if end not in names:
            raise InvalidProblemError(f"query: node {end} is not in the graph {path}")

    builder, variables = _builder_of(distributions)
    # A node is true if the source reaches it
    node = {name: builder.add_existential_variable() for name in names}
    for (source, target), edge in zip(edges, variables):
        up = edge[0]
        builder.add_clause([-node[source], -up, node[target]])
        if not directed:
            builder.add_clause([-node[target], -up, node[source]])
    builder.add_clause([node[ends[0]]])
    # Not all the targets are reached
    builder.add_clause([-node[target] for target in dict.fromkeys(ends[1:])])
    return builder.build(), distributions


def read_uai(path: str | os.PathLike, query: str) -> Tuple[Problem, Weights]:
    """The problem of a Bayesian network in the UAI format, with the evidence of ``query``. Each
    line of a conditional probability table is a distribution, unless the same weights appeared
    before in the table, whose distribution is then reused; a line with a single non-zero weight is
    deterministic. Each value of each variable is an indicator variable, after the values of the
    distributions."""
    with open(path) as f:
        content = f.read().split()[1:]
    try:
        return _uai(content, query, path)
    except (IndexError, ValueError) as e:
        if isinstance(e, InvalidProblemError):
            raise
        raise InvalidProblemError(f"{path}: malformed UAI file ({e})") from None


def _uai(content: List[str], query: str, path) -> Tuple[Problem, Weights]:
    number_variables = int(content[0])
    domains = [int(content[1 + i]) for i in range(number_variables)]
    indicators: List[List[int]] = []
    indicator = 1
    for size in domains:
        indicators.append(list(range(indicator, indicator + size)))
        indicator += size
    number_cpts = int(content[number_variables + 1])
    if number_cpts != number_variables:
        raise InvalidProblemError(
            f"{path}: {number_variables} variables but {number_cpts} tables: a Bayesian network has "
            "one table per variable"
        )
    scopes: List[List[int]] = []
    index = number_variables + 2
    for _ in range(number_cpts):
        size = int(content[index])
        scopes.append([int(content[index + 1 + j]) for j in range(size)])
        index += size + 1

    distributions: Weights = []
    # Each constraint: the indicators of the line of the table (the variable last), and the value
    # of the distribution that chooses it (None for a deterministic line)
    constraints: List[Tuple[List[int], Optional[int]]] = []
    variable_index = 1
    for table, scope in enumerate(scopes):
        scope_domains = [domains[v] for v in scope]
        entries = math.prod(scope_domains)
        if entries != int(content[index]):
            raise InvalidProblemError(
                f"{path}: table {table} declares {content[index]} entries, its scope has {entries}"
            )
        index += 1
        cache: dict = {}
        size = scope_domains[-1]
        number_distributions = math.prod(scope_domains[:-1])
        choices = _assignments(scope_domains)
        choice = 0
        for _ in range(number_distributions):
            distribution = [float(content[index + j]) for j in range(size)]
            # As the Rust reader did: a sum off by a rounding of the file goes to the first weight
            distribution[0] += abs(1.0 - sum(distribution))
            index += size
            non_zero = [p for p in distribution if p != 0.0]

            def line(entry: int) -> List[int]:
                return [indicators[v][value] for v, value in zip(scope, choices[entry])]

            if len(non_zero) == 1:
                j = next(j for j, p in enumerate(distribution) if p != 0.0)
                constraints.append((line(choice + j), None))
                choice += size
                continue
            key = " ".join(repr(p) for p in sorted(non_zero))
            if key in cache:
                values = cache[key]
                ranked = sorted(enumerate(distribution), key=lambda x: x[1])
                k = 0
                for j, p in ranked:
                    if p == 0.0:
                        continue
                    constraints.append((line(choice + j), values[k]))
                    k += 1
                choice += size
            else:
                distributions.append(non_zero)
                entry = []
                for p in distribution:
                    if p == 0.0:
                        choice += 1
                        continue
                    constraints.append((line(choice), variable_index))
                    entry.append((p, variable_index))
                    variable_index += 1
                    choice += 1
                entry.sort(key=lambda x: x[0])
                cache[key] = [v for (_, v) in entry]

    offset = variable_index - 1
    clauses = []
    for line_indicators, parameter in constraints:
        clause = [] if parameter is None else [-parameter]
        head = line_indicators[-1]
        for v in line_indicators:
            clause.append(v + offset if v == head else -(v + offset))
        clauses.append(clause)
    evidence = [int(x) for x in _query(query).split()]
    k = 1
    for _ in range(evidence[0]):
        variable, value = evidence[k], evidence[k + 1]
        for i, v in enumerate(indicators[variable]):
            if i != value:
                clauses.append([-(v + offset)])
        k += 2
    return problem_of(distributions, clauses)


def _assignments(domains: List[int]) -> List[List[int]]:
    """The assignments of variables of the given domains, in the order of a UAI table (the last
    variable fastest)"""
    values = [[]]
    for size in domains:
        values = [v + [x] for v in values for x in range(size)]
    return values


def _query(query: str) -> str:
    """The query, read from the file it names if there is one"""
    if os.path.exists(query):
        with open(query) as f:
            return " ".join(line.strip() for line in f)
    return query


def _required(query: Optional[str], path, what: str) -> str:
    if query is None:
        raise InvalidProblemError(f"{path}: the query must give {what}")
    return query


def _ints(tokens: Sequence[str], path, number) -> List[int]:
    try:
        return [int(t) for t in tokens]
    except ValueError as e:
        raise InvalidProblemError(f"{path}:{number}: {e}") from None


def _floats(tokens: Sequence[str], path, number) -> List[float]:
    try:
        return [float(t) for t in tokens]
    except ValueError as e:
        where = f"{path}:{number}" if number is not None else str(path)
        raise InvalidProblemError(f"{where}: {e}") from None
