import math

import pytest

import schlandals


def test_the_probability_of_a_problem(two_paths):
    problem, weights = two_paths
    solution = schlandals.solve(problem, weights)
    assert solution.lower <= 0.58 <= solution.upper
    assert solution.estimate == pytest.approx(0.58, abs=1e-12)
    assert solution.log_estimate == pytest.approx(math.log(0.58))
    assert solution.log_lower <= math.log(0.58) <= solution.log_upper
    assert solution.epsilon < 1e-12


def test_log_weights_are_the_logarithms_of_the_weights(two_paths):
    problem, weights = two_paths
    log_weights = [[math.log(w) for w in d] for d in weights]
    by_logs = schlandals.solve(problem, log_weights=log_weights)
    assert by_logs.estimate == pytest.approx(0.58, abs=1e-12)


def test_the_max_semiring_gives_the_most_probable_model(two_paths):
    # Models: 1 false, and not (2, 4 and 3) -- the best is 2 (0.4) and 3 (0.7): 0.28
    problem, weights = two_paths
    solution = schlandals.solve(problem, weights, semiring="max")
    assert solution.estimate == pytest.approx(0.28)


def test_an_unsatisfiable_problem_has_probability_zero():
    builder = schlandals.ProblemBuilder()
    builder.add_distribution(2)
    builder.add_clause([-1])
    builder.add_clause([-2])
    solution = schlandals.solve(builder.build(), [[0.5, 0.5]])
    assert (solution.lower, solution.upper, solution.estimate) == (0.0, 0.0, 0.0)
    assert solution.epsilon == math.inf


@pytest.mark.parametrize("branching", [schlandals.Branching.MIN_IN_DEGREE, schlandals.Branching.MIN_OUT_DEGREE])
@pytest.mark.parametrize("caching", [schlandals.Caching.HYBRID, schlandals.Caching.OMIT_BINARY, schlandals.Caching.OMIT_IMPLICIT])
def test_every_setting_gives_the_probability(two_paths, branching, caching):
    problem, weights = two_paths
    config = schlandals.SearchConfig(branching=branching, caching=caching, clause_learning=True)
    assert schlandals.solve(problem, weights, config=config).estimate == pytest.approx(0.58)


def test_an_epsilon_gives_bounds_within_its_factor(two_paths):
    problem, weights = two_paths
    config = schlandals.SearchConfig(epsilon=0.5, lds=True)
    solution = schlandals.solve(problem, weights, config=config)
    assert solution.lower <= 0.58 <= solution.upper
    assert solution.upper <= solution.lower * 1.5**2 * (1 + 1e-12)


def test_the_settings_are_kept_and_shown():
    config = schlandals.SearchConfig(epsilon=0.1, time_limit=10, lds=True)
    assert (config.epsilon, config.time_limit, config.memory_limit, config.lds) == (0.1, 10, None, True)
    assert config.branching == schlandals.Branching.MIN_IN_DEGREE
    assert repr(config) == (
        "SearchConfig(branching=Branching.MIN_IN_DEGREE, caching=Caching.HYBRID, epsilon=0.1, "
        "time_limit=10, memory_limit=None, lds=True, approximate_subproblems=False, "
        "clause_learning=False)"
    )
    with pytest.raises(TypeError):
        schlandals.SearchConfig(0.1)  # keyword arguments only


def test_invalid_arguments_are_refused_with_what_is_wrong(two_paths):
    problem, weights = two_paths
    with pytest.raises(schlandals.InvalidArgumentError, match="epsilon"):
        schlandals.solve(problem, weights, config=schlandals.SearchConfig(epsilon=-1.0))
    with pytest.raises(schlandals.InvalidArgumentError, match="exactly one"):
        schlandals.solve(problem)
    with pytest.raises(schlandals.InvalidArgumentError, match="exactly one"):
        schlandals.solve(problem, weights, log_weights=weights)
    with pytest.raises(schlandals.InvalidArgumentError, match="semiring"):
        schlandals.solve(problem, weights, semiring="tropical")
    with pytest.raises(schlandals.InvalidArgumentError):
        schlandals.solve(problem, [[0.6, 0.4]])
    with pytest.raises(schlandals.InvalidArgumentError, match="at least 0, got -0.4"):
        schlandals.solve(problem, [[0.6, -0.4], [0.7, 0.3]])
    with pytest.raises(schlandals.InvalidArgumentError, match="log_weights"):
        schlandals.solve(problem, log_weights=[[math.nan, 0.0], [0.0, 0.0]])


def test_the_data_log_records_the_runs(two_paths, tmp_path):
    problem, weights = two_paths
    log = tmp_path / "log.jsonl"
    schlandals.set_data_log(str(log))
    schlandals.solve(problem, weights)
    schlandals.set_data_log(None)
    text = log.read_text()
    assert '"event":"search"' in text
    assert '"peak_cache_mb":' in text and "peak_memory_mb" not in text


def test_the_number_of_threads_is_set():
    n = schlandals.num_threads()
    schlandals.set_num_threads(2)
    assert schlandals.num_threads() == 2
    schlandals.set_num_threads(n)


def test_a_search_that_empties_its_cache_at_every_node_gives_the_same_count(two_paths):
    problem, weights = two_paths
    for clause_learning in [False, True]:
        config = schlandals.SearchConfig(memory_limit=0, clause_learning=clause_learning)
        assert schlandals.solve(problem, weights, config=config).estimate == pytest.approx(0.58)


def test_the_structure_of_a_problem(two_paths):
    # After preprocessing: 5 <- A1; not (5 and B1); 5 <- A2, B2 -- one existential variable
    problem, weights = two_paths
    assert schlandals.structure(problem, weights) == {
        "distributions": 2,
        "existential_variables": 1,
        "clauses": 3,
        "sweep_width": 0,
    }


def grid_query(tmp_path):
    """A 3 x 4 grid, from a corner to the opposite one"""
    at = lambda r, c: 4 * r + c
    edges = [(at(r, c), at(r, c + 1)) for r in range(3) for c in range(3)]
    edges += [(at(r, c), at(r + 1, c)) for r in range(2) for c in range(4)]
    path = tmp_path / "grid.graph"
    path.write_text("UNDIRECTED\n" + "".join(f"{u} {v} 0.5\n" for u, v in edges))
    return schlandals.read_graph(path, "0 11")


def test_the_structure_of_a_grid_graph(tmp_path):
    # Preprocessing fixes the source and the target: the graph measured is the grid without these
    # two corners; a sweep keeps about a column in its frontier
    problem, weights = grid_query(tmp_path)
    s = schlandals.structure(problem, weights)
    assert s["existential_variables"] == 10 and s["distributions"] == 17
    assert 2 <= s["sweep_width"] <= 4


def test_every_branching_gives_the_same_probability(tmp_path):
    problem, weights = grid_query(tmp_path)
    estimates = [
        schlandals.solve(problem, weights, config=schlandals.SearchConfig(branching=b)).estimate
        for b in [schlandals.Branching.MIN_IN_DEGREE, schlandals.Branching.MIN_OUT_DEGREE,
                  schlandals.Branching.BEAM_FRONTIER]
    ]
    assert estimates == pytest.approx([estimates[0]] * 3, abs=1e-12)
    assert repr(schlandals.Branching.BEAM_FRONTIER) == "Branching.BEAM_FRONTIER"


def test_an_unsatisfiable_problem_has_no_structure():
    builder = schlandals.ProblemBuilder()
    builder.add_distribution(2)
    builder.add_clause([-1])
    builder.add_clause([-2])
    assert schlandals.structure(builder.build(), [[0.5, 0.5]]) is None
