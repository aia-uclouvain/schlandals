import math

import pytest

import schlandals


def test_an_exact_circuit_computes_the_probability_for_any_weights(two_paths):
    problem, weights = two_paths
    compilation = schlandals.compile(problem, weights)
    assert compilation.is_exact
    circuit = compilation.exact
    assert circuit.value() == pytest.approx(0.58)
    assert circuit.value(log=True) == pytest.approx(math.log(0.58))
    # 1 - P(1) P(3) for other weights, as the search finds
    other = [[0.1, 0.9], [0.5, 0.5]]
    assert circuit.evaluate(other) == pytest.approx(1 - 0.1 * 0.5)
    assert circuit.evaluate(other) == pytest.approx(schlandals.solve(problem, other).estimate)
    log_other = [[math.log(w) for w in d] for d in other]
    assert circuit.evaluate(log_weights=log_other, log=True) == pytest.approx(math.log(0.95))
    assert circuit.evaluate_bound(other) == pytest.approx(0.95)
    assert circuit.number_nodes > 0
    assert circuit.to_dot().startswith("digraph")


def test_the_outside_values_are_the_derivatives(two_paths):
    # f = 1 - a1 b1 for A = (a1, a2) and B = (b1, b2), as a polynomial in all four weights:
    # f = (a1 + a2)(b1 + b2) - a1 b1, so df/da1 = b1 + b2 - b1 = b2, df/da2 = b1 + b2,
    # df/db1 = a2, df/db2 = a1 + a2
    problem, weights = two_paths
    circuit = schlandals.compile(problem, weights).exact
    (a1, a2), (b1, b2) = weights
    value, outside = circuit.outside(weights)
    assert value == pytest.approx(0.58)
    assert outside[0] == pytest.approx([b2, b1 + b2])
    assert outside[1] == pytest.approx([a2, a1 + a2])
    # and by finite differences
    h = 1e-6
    for d in range(2):
        for v in range(2):
            moved = [list(w) for w in weights]
            moved[d][v] += h
            assert (circuit.evaluate(moved) - value) / h == pytest.approx(outside[d][v], rel=1e-4)


def test_the_best_model_and_the_max_semiring(two_paths):
    problem, weights = two_paths
    compilation = schlandals.compile(problem, weights)
    # 2 (value 1 of A) and 3 (value 0 of B)
    assert compilation.best_model(weights) == [1, 0]
    assert compilation.exact.evaluate(weights, semiring="max") == pytest.approx(0.28)
    assert compilation.best_model([[0.9, 0.1], [0.2, 0.8]]) == [0, 1]


def test_a_compilation_stopped_by_its_time_limit_gives_bounds_and_no_exact_circuit(two_paths):
    problem, weights = two_paths
    compilation = schlandals.compile(problem, weights, config=schlandals.CompilationConfig(time_limit=0))
    if compilation.is_exact:
        pytest.skip("the compilation ended before its first check of the time")
    with pytest.raises(schlandals.IncompleteError):
        compilation.exact
    lower = compilation.lower.evaluate_bound(weights)
    upper = compilation.upper.evaluate_bound(weights)
    assert lower <= 0.58 <= upper


def test_weights_of_another_shape_are_refused(two_paths):
    problem, weights = two_paths
    circuit = schlandals.compile(problem, weights).exact
    with pytest.raises(schlandals.InvalidArgumentError):
        circuit.evaluate([[0.5, 0.5]])
