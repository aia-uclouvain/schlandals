import os

import pytest

import schlandals
from conftest import INSTANCES, PERF

# The probability of each instance of `tests/instances`, as the Rust integration tests had them
EXPECTED = [
    ("bayesian_networks", "abc_chain_a0", 0.2),
    ("bayesian_networks", "abc_chain_a1", 0.8),
    ("bayesian_networks", "abc_chain_b0", 0.38),
    ("bayesian_networks", "abc_chain_b1", 0.62),
    ("bayesian_networks", "abc_chain_c0", 0.348),
    ("bayesian_networks", "abc_chain_c1", 0.652),
    ("bayesian_networks", "two_parents_p1_true", 0.2),
    ("bayesian_networks", "two_parents_p1_false", 0.8),
    ("bayesian_networks", "two_parents_p2_true", 0.6),
    ("bayesian_networks", "two_parents_p2_false", 0.4),
    ("bayesian_networks", "two_parents_child_true", 0.396),
    ("bayesian_networks", "two_parents_child_false", 0.604),
    ("bayesian_networks", "two_parents_great_children_d_true", 0.6792),
    ("bayesian_networks", "two_parents_great_children_d_false", 0.3208),
    ("bayesian_networks", "two_parents_great_children_e_true", 0.5188),
    ("bayesian_networks", "two_parents_great_children_e_false", 0.4812),
    ("bayesian_networks", "child_12", 0.298490221753424),
    ("bayesian_networks", "child_17", 0.743480924570115),
    ("bayesian_networks", "child_10", 0.2565046533936),
    ("bayesian_networks", "child_4", 0.4886932367511675),
    ("bayesian_networks", "child_11", 0.24757780881298372),
    ("bayesian_networks", "child_8", 0.15498136570437),
    ("bayesian_networks", "child_13", 0.21606916843522153),
    ("bayesian_networks", "child_3", 0.3714316465155469),
    ("bayesian_networks", "child_15", 0.1546524267497646),
    ("bayesian_networks", "child_18", 0.6489918355500001),
    ("bayesian_networks", "child_2", 0.7133313761225),
    ("bayesian_networks", "child_20", 0.17148510286900004),
    ("bayesian_networks", "child_5", 0.13987511673328576),
    ("bayesian_networks", "child_7", 0.49225850221357303),
    ("bayesian_networks", "child_6", 0.352760132082057),
    ("bayesian_networks", "child_1", 0.28666862387750003),
    ("bayesian_networks", "child_9", 0.7434953466064),
    ("bayesian_networks", "child_16", 0.256519075429885),
    ("bayesian_networks", "child_14", 0.0832103742486062),
    ("bayesian_networks", "child_19", 0.17952306158100004),
    ("bayesian_networks", "alarm_24", 0.0313643748352),
    ("bayesian_networks", "alarm_22", 0.7151850570054399),
    ("bayesian_networks", "alarm_23", 0.06239805721408),
    ("bayesian_networks", "alarm_4", 0.731104),
    ("bayesian_networks", "alarm_30", 0.25382320256),
    ("bayesian_networks", "alarm_8", 0.20693),
    ("bayesian_networks", "alarm_3", 0.11434100000000001),
    ("bayesian_networks", "alarm_32", 0.507944100096),
    ("bayesian_networks", "alarm_29", 0.027214453568),
    ("bayesian_networks", "alarm_21", 0.03469812600832001),
    ("bayesian_networks", "alarm_18", 0.043227342068881416),
    ("bayesian_networks", "alarm_2", 0.9455),
    ("bayesian_networks", "alarm_20", 0.05730683837218202),
    ("bayesian_networks", "alarm_31", 0.211018243776),
    ("bayesian_networks", "alarm_25", 0.19105251094528003),
    ("bayesian_networks", "alarm_5", 0.154555),
    ("bayesian_networks", "alarm_7", 0.6787289999999999),
    ("bayesian_networks", "alarm_6", 0.11434100000000001),
    ("bayesian_networks", "alarm_26", 0.049600000000000005),
    ("bayesian_networks", "alarm_1", 0.05450000000000001),
    ("bayesian_networks", "alarm_27", 0.8929),
    ("bayesian_networks", "alarm_28", 0.0575),
    ("bayesian_networks", "alarm_19", 0.8647676935506166),
    ("bayesian_networks", "sachs_12", 0.05320002410019898),
    ("bayesian_networks", "sachs_10", 0.8400913441873153),
    ("bayesian_networks", "sachs_4", 0.5394062847821939),
    ("bayesian_networks", "sachs_11", 0.1067086317124857),
    ("bayesian_networks", "sachs_8", 0.1441091315703085),
    ("bayesian_networks", "sachs_3", 0.08023205355751407),
    ("bayesian_networks", "sachs_2", 0.31037461849502496),
    ("bayesian_networks", "sachs_5", 0.3827686155448429),
    ("bayesian_networks", "sachs_7", 0.7386286352741057),
    ("bayesian_networks", "sachs_6", 0.07782509967296322),
    ("bayesian_networks", "sachs_1", 0.609393327947461),
    ("bayesian_networks", "sachs_9", 0.11726223315558573),
    ("bayesian_networks", "earthquake_4", 0.978881202),
    ("bayesian_networks", "earthquake_3", 0.021118798),
    ("bayesian_networks", "earthquake_2", 0.93630293),
    ("bayesian_networks", "earthquake_1", 0.06369707000000001),
    ("bayesian_networks", "andes_12", 0.37),
    ("bayesian_networks", "andes_17", 0.09000000000000001),
    ("bayesian_networks", "andes_10", 0.44),
    ("bayesian_networks", "andes_4", 0.98),
    ("bayesian_networks", "andes_11", 0.63),
    ("bayesian_networks", "andes_30", 0.4832),
    ("bayesian_networks", "andes_8", 0.2965226344767294),
    ("bayesian_networks", "andes_13", 0.63),
    ("bayesian_networks", "andes_3", 0.02),
    ("bayesian_networks", "andes_29", 0.5168),
    ("bayesian_networks", "andes_18", 0.91),
    ("bayesian_networks", "andes_2", 0.98),
    ("bayesian_networks", "andes_5", 0.02),
    ("bayesian_networks", "andes_7", 0.7034773655232707),
    ("bayesian_networks", "andes_6", 0.98),
    ("bayesian_networks", "andes_1", 0.02),
    ("bayesian_networks", "andes_9", 0.5599999999999999),
    ("bayesian_networks", "andes_14", 0.37),
    ("bayesian_networks", "win95pts_24", 0.052095066712619535),
    ("bayesian_networks", "win95pts_22", 0.8894582059389688),
    ("bayesian_networks", "win95pts_12", 0.0076),
    ("bayesian_networks", "win95pts_17", 0.8982314),
    ("bayesian_networks", "win95pts_10", 0.0149),
    ("bayesian_networks", "win95pts_23", 0.9479049332873805),
    ("bayesian_networks", "win95pts_4", 0.914375275),
    ("bayesian_networks", "win95pts_11", 0.9924),
    ("bayesian_networks", "win95pts_30", 0.040949990500000005),
    ("bayesian_networks", "win95pts_8", 0.010444999555),
    ("bayesian_networks", "win95pts_13", 0.99161600384),
    ("bayesian_networks", "win95pts_3", 0.08562472500000001),
    ("bayesian_networks", "win95pts_15", 0.7052474034335073),
    ("bayesian_networks", "win95pts_32", 0.107999992),
    ("bayesian_networks", "win95pts_29", 0.9590500095),
    ("bayesian_networks", "win95pts_21", 0.11054179406103123),
    ("bayesian_networks", "win95pts_18", 0.10176860000000001),
    ("bayesian_networks", "win95pts_31", 0.892000008),
    ("bayesian_networks", "win95pts_25", 0.9790400096),
    ("bayesian_networks", "win95pts_5", 0.13778304157445004),
    ("bayesian_networks", "win95pts_7", 0.989555000445),
    ("bayesian_networks", "win95pts_6", 0.86221695842555),
    ("bayesian_networks", "win95pts_26", 0.0209599904),
    ("bayesian_networks", "win95pts_27", 0.9940100099),
    ("bayesian_networks", "win95pts_9", 0.9851),
    ("bayesian_networks", "win95pts_16", 0.2947525965664926),
    ("bayesian_networks", "win95pts_28", 0.0059899901),
    ("bayesian_networks", "win95pts_14", 0.00838399616),
    ("bayesian_networks", "cancer_4", 0.6959295),
    ("bayesian_networks", "cancer_3", 0.3040705),
    ("bayesian_networks", "cancer_2", 0.7918590000000001),
    ("bayesian_networks", "cancer_1", 0.20814100000000002),
    ("water_supply_network", "Net1_2_23", 1.0 - 0.826934),
    ("water_supply_network", "Net1_2_32", 1.0 - 0.669921),
    ("water_supply_network", "Net1_9_23", 1.0 - 0.710383),
    ("water_supply_network", "Net1_9_32", 1.0 - 0.710383),
    ("water_supply_network", "Net3_1_219", 1.0 - 0.134933),
    ("water_supply_network", "Net3_1_225", 1.0 - 0.134933),
    ("water_supply_network", "Net3_1_231", 1.0 - 0.190353),
    ("water_supply_network", "Net3_1_243", 1.0 - 0.134933),
    ("water_supply_network", "Net3_1_251", 1.0 - 0.162173),
    ("water_supply_network", "Net3_1_253", 1.0 - 0.103308),
    ("water_supply_network", "Net3_2_251", 1.0 - 0.669921),
    ("water_supply_network", "Net3_2_253", 1.0 - 0.669921),
    ("water_supply_network", "Net3_3_131", 1.0 - 0.586181),
    ("water_supply_network", "Net3_3_141", 1.0 - 0.512908),
    ("water_supply_network", "Net3_15_141", 1.0 - 0.765625),
    ("water_supply_network", "Net3_35_203", 1.0 - 0.392695),
    ("water_supply_network", "Net3_35_219", 1.0 - 0.216378),
    ("water_supply_network", "Net3_35_225", 1.0 - 0.216378),
    ("water_supply_network", "Net3_35_231", 1.0 - 0.305247),
    ("water_supply_network", "Net3_35_243", 1.0 - 0.216378),
    ("water_supply_network", "Net3_35_251", 1.0 - 0.260059),
    ("water_supply_network", "Net3_35_253", 1.0 - 0.165664),
    ("water_supply_network", "Net3_147_141", 1.0 - 0.765625),
    ("water_supply_network", "Net3_147_153", 1.0 - 0.669921),
    ("water_supply_network", "Net3_167_203", 1.0 - 0.491746),
    ("water_supply_network", "Net3_167_219", 1.0 - 0.247413),
    ("water_supply_network", "Net3_167_225", 1.0 - 0.247413),
    ("water_supply_network", "Net3_167_231", 1.0 - 0.349029),
    ("water_supply_network", "Net3_167_243", 1.0 - 0.247413),
    ("water_supply_network", "Net3_167_251", 1.0 - 0.297359),
    ("water_supply_network", "Net3_167_253", 1.0 - 0.189425),
]


@pytest.mark.parametrize("directory,name,expected", EXPECTED)
def test_the_instances_have_their_probability(directory, name, expected):
    problem, weights = schlandals.read(os.path.join(INSTANCES, directory, name + ".cnf"))
    assert schlandals.solve(problem, weights).estimate == pytest.approx(expected, abs=1e-6)
    compilation = schlandals.compile(problem, weights)
    assert compilation.exact.value() == pytest.approx(expected, abs=1e-6)


def test_a_dimacs_file_and_a_query():
    path = os.path.join(INSTANCES, "bayesian_networks", "abc_chain_a0.cnf")
    problem, weights = schlandals.read(path)
    assert problem.domain_sizes == [len(w) for w in weights]
    # A query that makes the problem unsatisfiable: no model satisfies 1 and not 1
    plus, _ = schlandals.read_cnf(path, query="-1 0 1 0")
    assert plus.number_clauses == problem.number_clauses + 2


def test_a_probabilistic_graph():
    problem, weights = schlandals.read(os.path.join(PERF, "Hungary.graph"), "58 61")
    assert schlandals.solve(problem, weights).estimate == pytest.approx(0.07077772375551833, rel=1e-12)


def test_a_graph_of_two_edges(tmp_path):
    # a -> b (0.5) and b -> c (0.4): a reaches c with probability 0.2, and the problem is that it
    # does not, of probability 0.8; undirected, the same
    path = tmp_path / "g.graph"
    for header in ["DIRECTED", "UNDIRECTED"]:
        path.write_text(f"{header}\na b 0.5\nb c 0.4\n")
        problem, weights = schlandals.read(str(path), "a c")
        assert schlandals.solve(problem, weights).estimate == pytest.approx(0.8)
    with pytest.raises(schlandals.InvalidProblemError, match="node d"):
        schlandals.read(str(path), "a d")
    # the query from a file
    query = tmp_path / "q.txt"
    query.write_text("c a\n")
    problem, weights = schlandals.read(str(path), str(query))
    assert schlandals.solve(problem, weights).estimate == pytest.approx(0.8)


def test_a_graph_query_with_several_targets(tmp_path):
    # A square a - b - c - d - a: the probability that a does not reach both b and d, against the
    # enumeration of the 16 subsets of edges
    import itertools

    edges = [("a", "b", 0.5), ("b", "c", 0.6), ("c", "d", 0.7), ("d", "a", 0.8)]
    path = tmp_path / "square.graph"
    path.write_text("UNDIRECTED\n" + "".join(f"{u} {v} {p}\n" for u, v, p in edges))

    def reached(present, source):
        seen, stack = {source}, [source]
        while stack:
            x = stack.pop()
            for (u, v, _), up in zip(edges, present):
                for a, b in ((u, v), (v, u)):
                    if up and a == x and b not in seen:
                        seen.add(b)
                        stack.append(b)
        return seen

    def expected(targets):
        total = 0.0
        for present in itertools.product([True, False], repeat=len(edges)):
            weight = 1.0
            for (_, _, p), up in zip(edges, present):
                weight *= p if up else 1 - p
            if not set(targets) <= reached(present, "a"):
                total += weight
        return total

    for targets in [["c"], ["b", "d"], ["b", "c", "d"], ["c", "c"]]:
        problem, weights = schlandals.read(str(path), " ".join(["a", *targets]))
        assert schlandals.solve(problem, weights).estimate == pytest.approx(expected(targets), abs=1e-12)
    with pytest.raises(schlandals.InvalidProblemError, match="one or more targets"):
        schlandals.read(str(path), "a")


UAI = """BAYES
3
2 2 2
3
1 0
2 0 1
2 0 2

2
0.3 0.7
4
0.9 0.1 0.2 0.8
4
0.5 0.5 0.5 0.5
"""


def test_a_bayesian_network(tmp_path):
    # A, then B given A, then C given A (both lines alike: one distribution). P(B = 1) =
    # 0.3 * 0.1 + 0.7 * 0.8 = 0.59, and C is independent: P(B = 1, C = 0) = 0.295
    path = tmp_path / "net.uai"
    path.write_text(UAI)
    problem, weights = schlandals.read(str(path), "1 1 1")
    assert schlandals.solve(problem, weights).estimate == pytest.approx(0.59)
    problem, weights = schlandals.read(str(path), "2 1 1 2 0")
    assert schlandals.solve(problem, weights).estimate == pytest.approx(0.295)
    # The two lines of C share their distribution
    assert len(weights) == 4
    problem, weights = schlandals.read(str(path), "0")
    assert schlandals.solve(problem, weights).estimate == pytest.approx(1.0)


def test_malformed_files_are_refused_with_where(tmp_path):
    path = tmp_path / "bad.cnf"
    path.write_text("p cnf 3 1\nc p distribution 0.5 x\n-1 0\n")
    with pytest.raises(schlandals.InvalidProblemError, match="bad.cnf:2"):
        schlandals.read(str(path))
    path.write_text("p cnf 3 1\nc p distribution 0.5 -0.5\n-1 0\n")
    with pytest.raises(schlandals.InvalidProblemError, match="negative"):
        schlandals.read(str(path))
    path.write_text("hello\n")
    with pytest.raises(schlandals.InvalidProblemError, match="unknown format"):
        schlandals.read(str(path))
    with pytest.raises(OSError):
        schlandals.read(str(tmp_path / "missing.cnf"))
    uai = tmp_path / "bad.uai"
    uai.write_text("BAYES\n2\n2\n")
    with pytest.raises(schlandals.InvalidProblemError, match="bad.uai"):
        schlandals.read(str(uai), "0")
    with pytest.raises(schlandals.InvalidProblemError, match="query"):
        schlandals.read(str(uai))
