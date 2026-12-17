import pytest

import schlandals


def test_a_problem_gives_its_sizes(two_paths):
    problem, _ = two_paths
    assert problem.number_distributions == 2
    assert problem.number_variables == 6
    assert problem.number_clauses == 4
    assert problem.domain_sizes == [2, 2]
    assert repr(problem) == "Problem(distributions=2, variables=6, clauses=4)"


def test_invalid_problems_are_refused_with_what_is_wrong():
    builder = schlandals.ProblemBuilder()
    with pytest.raises(schlandals.InvalidProblemError, match="distribution 0 has no value"):
        builder.add_distribution(0)
    with pytest.raises(schlandals.InvalidProblemError, match="more than one positive literal"):
        builder.add_clause([1, 2])
    with pytest.raises(schlandals.InvalidProblemError, match="contains 0"):
        builder.add_clause([1, 0])
    with pytest.raises(schlandals.InvalidProblemError, match="no literal"):
        builder.add_clause([])
    # They are ValueErrors
    with pytest.raises(ValueError):
        builder.add_clause([])


def test_a_builder_builds_several_problems():
    builder = schlandals.ProblemBuilder(seed=7)
    builder.add_distribution(2)
    first = builder.build()
    builder.add_clause([-1])
    second = builder.build()
    assert (first.number_clauses, second.number_clauses) == (0, 1)
    assert schlandals.solve(second, [[0.2, 0.8]]).estimate == pytest.approx(0.8)
