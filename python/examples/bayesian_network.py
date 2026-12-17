"""Marginal and conditional probabilities in a small Bayesian network.

The network has four binary variables, A -> B, A -> C and (B, C) -> D. It is encoded as in
Chavira and Darwiche ("On probabilistic inference by weighted model counting", Artificial
Intelligence, 2008), with the distributions kept as such (Dubray, Schaus and Nijssen, CP 2023):

- each line of a conditional probability table (CPT) is a distribution, whose values are the
  values of the variable;
- each value of each variable is an existential variable, its indicator;
- the clauses say that the parents' values and the value chosen in their line imply the value
  of the child: ``child = v <- parents = u, line(u) = v``.

The probability of evidence, such as D = d0, is the count of the problem with clauses that
forbid the other values (``not d1``). Every result is checked against the enumeration of the
joint distribution.

    python bayesian_network.py
"""

import itertools

import schlandals

# Each variable: its parents, and its CPT, one line per assignment of the parents in the order of
# itertools.product (for D: b0 c0, b0 c1, b1 c0, b1 c1). The variables are in topological order.
NETWORK = {
    "A": ([], [[0.2, 0.8]]),
    "B": (["A"], [[0.6, 0.4], [0.3, 0.7]]),
    "C": (["A"], [[0.25, 0.75], [0.75, 0.25]]),
    "D": (["B", "C"], [[1.0, 0.0], [0.35, 0.65], [0.8, 0.2], [0.0, 1.0]]),
}


def domain(network, variable):
    """The number of values of a variable: the length of the lines of its CPT"""
    return len(network[variable][1][0])


def encode(network, evidence):
    """The problem of the evidence, a dictionary {variable: value}, and its weights"""
    builder = schlandals.ProblemBuilder()
    weights = []
    indicator = {}
    for variable, (parents, cpt) in network.items():
        # The indicators of the values of the variable, then one distribution per line of its CPT
        indicator[variable] = builder.add_existential_variables(domain(network, variable))
        parent_values = itertools.product(*(range(domain(network, p)) for p in parents))
        for assignment, line in zip(parent_values, cpt):
            values = builder.add_distribution(len(line))
            weights.append(line)
            body = [-indicator[p][u] for p, u in zip(parents, assignment)]
            for v in range(len(line)):
                builder.add_clause([indicator[variable][v], -values[v]] + body)
    for variable, value in evidence.items():
        for other in range(domain(network, variable)):
            if other != value:
                builder.add_clause([-indicator[variable][other]])
    return builder.build(), weights


def probability(network, evidence):
    """The probability of the evidence, by search"""
    problem, weights = encode(network, evidence)
    return schlandals.solve(problem, weights).estimate


def enumerated(network, evidence):
    """The probability of the evidence, summed over the joint distribution"""
    names = list(network)
    total = 0.0
    for values in itertools.product(*(range(domain(network, v)) for v in names)):
        assignment = dict(zip(names, values))
        if any(assignment[v] != value for v, value in evidence.items()):
            continue
        p = 1.0
        for variable, (parents, cpt) in network.items():
            parent_values = list(itertools.product(*(range(domain(network, q)) for q in parents)))
            line = parent_values.index(tuple(assignment[q] for q in parents))
            p *= cpt[line][assignment[variable]]
        total += p
    return total


def main():
    for evidence in [{"D": 0}, {"B": 1}, {"B": 1, "D": 0}]:
        p = probability(NETWORK, evidence)
        assert abs(p - enumerated(NETWORK, evidence)) < 1e-9
        shown = ", ".join(f"{v} = {v.lower()}{value}" for v, value in evidence.items())
        print(f"P({shown}) = {p:.6f}")

    # A conditional probability is a ratio of two counts
    conditional = probability(NETWORK, {"B": 1, "D": 0}) / probability(NETWORK, {"B": 1})
    print(f"P(D = d0 | B = b1) = {conditional:.6f}")

    # Compiled once, the query is evaluated for other parameters without a new search: here
    # P(D = d0) for several priors on A. The first distribution is the CPT of A.
    problem, weights = encode(NETWORK, {"D": 0})
    circuit = schlandals.compile(problem, weights).exact
    print(f"P(D = d0) compiled into {circuit}")
    for a0 in [0.1, 0.5, 0.9]:
        p = circuit.evaluate([[a0, 1.0 - a0]] + weights[1:])
        network = dict(NETWORK, A=([], [[a0, 1.0 - a0]]))
        assert abs(p - enumerated(network, {"D": 0})) < 1e-9
        print(f"  with P(A = a0) = {a0}: P(D = d0) = {p:.6f}")


if __name__ == "__main__":
    main()
