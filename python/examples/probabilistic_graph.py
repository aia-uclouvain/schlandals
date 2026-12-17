"""The probability that two nodes of a probabilistic graph are connected, and how it depends on
each edge.

Each edge of the graph is present with its probability, independently of the others. The
encoding is the one of Dubray, Schaus and Nijssen (CP 2023):

- each edge is a distribution of two values, present and absent;
- each node is an existential variable, true if the source reaches it;
- each edge (u, v) gives the clause ``v <- u, present(u, v)``, and the query the clauses
  ``source`` and ``not target``.

So the count is the probability that the source does NOT reach the target, and the probability
that they are connected is one minus it. Compiled, the query gives, with the outside values of
its circuit, the derivative of that probability with respect to the probability of each edge.
Every result is checked against the enumeration of the 2^6 subgraphs.

    python probabilistic_graph.py
"""

import itertools
import os
import tempfile

import schlandals

# A directed graph: (source, target, probability that the edge is present)
EDGES = [
    ("A", "B", 0.4),
    ("A", "C", 0.8),
    ("B", "D", 0.5),
    ("C", "D", 0.6),
    ("C", "E", 0.7),
    ("D", "E", 0.3),
]


def not_connected(edges, source, target):
    """The problem "source does not reach target", and its weights"""
    builder = schlandals.ProblemBuilder()
    present = [builder.add_distribution(2)[0] for _ in edges]
    names = sorted({name for u, v, _ in edges for name in (u, v)})
    node = dict(zip(names, builder.add_existential_variables(len(names))))
    for (u, v, _), edge in zip(edges, present):
        builder.add_clause([node[v], -node[u], -edge])
    builder.add_clause([node[source]])
    builder.add_clause([-node[target]])
    return builder.build(), [[p, 1.0 - p] for _, _, p in edges]


def enumerated(edges, source, target):
    """The probability that source reaches target, summed over the subgraphs"""
    total = 0.0
    for kept in itertools.product([True, False], repeat=len(edges)):
        p = 1.0
        for (_, _, q), k in zip(edges, kept):
            p *= q if k else 1.0 - q
        reached, frontier = {source}, [source]
        while frontier:
            u = frontier.pop()
            for (a, b, _), k in zip(edges, kept):
                if k and a == u and b not in reached:
                    reached.add(b)
                    frontier.append(b)
        total += p if target in reached else 0.0
    return total


def main():
    problem, weights = not_connected(EDGES, "A", "E")
    connected = 1.0 - schlandals.solve(problem, weights).estimate
    assert abs(connected - enumerated(EDGES, "A", "E")) < 1e-9
    print(f"P(A reaches E) = {connected:.6f}")

    # The same graph in the .graph format, read by schlandals.read
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "example.graph")
        with open(path, "w") as f:
            f.write("DIRECTED\n" + "".join(f"{u} {v} {p}\n" for u, v, p in EDGES))
        read, read_weights = schlandals.read(path, "A E")
    assert abs(1.0 - schlandals.solve(read, read_weights).estimate - connected) < 1e-12

    # The derivative with respect to p(e), the probability of edge e: the outside value of a
    # value is the derivative of the count with respect to its weight, and p(e) is the weight of
    # "present" and 1 - p(e) that of "absent", so
    #   d P(not connected) / d p(e) = outside[e][present] - outside[e][absent],
    # and the derivative of P(connected) is its opposite.
    circuit = schlandals.compile(problem, weights).exact
    _, outside = circuit.outside(weights)
    print("d P(A reaches E) / d p(edge):")
    for e, (u, v, p) in enumerate(EDGES):
        derivative = -(outside[e][0] - outside[e][1])
        # Checked by a central difference of the enumeration
        h = 1e-6
        moved = [list(edge) for edge in EDGES]
        moved[e][2] = p + h
        above = enumerated(moved, "A", "E")
        moved[e][2] = p - h
        below = enumerated(moved, "A", "E")
        assert abs(derivative - (above - below) / (2 * h)) < 1e-6
        print(f"  {u} -> {v} (p = {p}): {derivative:.4f}")


if __name__ == "__main__":
    main()
