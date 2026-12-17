import os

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
    builder.add_existential_variables(2)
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


def test_distributions_return_the_variables_of_their_values():
    builder = schlandals.ProblemBuilder()
    first = builder.add_distribution(2)
    second = builder.add_distribution(3)
    assert (first, second) == (range(1, 3), range(3, 6))
    assert (second[0], second[-1], len(second), -second[1]) == (3, 5, 3, -4)


def test_variables_are_numbered_in_the_order_of_their_declaration():
    builder = schlandals.ProblemBuilder()
    assert builder.add_distribution(2) == range(1, 3)
    assert builder.add_existential_variable() == 3
    assert builder.add_distribution(2) == range(4, 6)
    assert builder.add_existential_variables(2) == range(6, 8)


def test_clauses_on_undeclared_variables_are_refused():
    builder = schlandals.ProblemBuilder()
    builder.add_distribution(2)
    with pytest.raises(schlandals.InvalidProblemError, match="names variable 3, which is not declared"):
        builder.add_clause([3, -1])
    builder.add_existential_variable()
    builder.add_clause([3, -1])


def test_interleaved_declarations_give_the_same_problem(two_paths):
    numbered, weights = two_paths
    builder = schlandals.ProblemBuilder()
    a = builder.add_distribution(2)
    x, y = builder.add_existential_variables(2)
    b = builder.add_distribution(2)
    for clause in [[x, -a[0]], [y, -x, -b[0]], [x, -a[1], -b[1]], [-y]]:
        builder.add_clause(clause)
    interleaved = builder.build()
    assert repr(interleaved) == repr(numbered)
    assert schlandals.solve(interleaved, weights).estimate == pytest.approx(0.58)
    sizes = [schlandals.compile(p, weights).exact.number_nodes for p in (interleaved, numbered)]
    assert sizes[0] == sizes[1]


def test_the_returned_variables_build_the_problem_of_the_numbers(two_paths):
    numbered, weights = two_paths
    builder = schlandals.ProblemBuilder()
    a = builder.add_distribution(2)
    b = builder.add_distribution(2)
    x, y = builder.add_existential_variable(), builder.add_existential_variable()
    for clause in [[x, -a[0]], [y, -x, -b[0]], [x, -a[1], -b[1]], [-y]]:
        builder.add_clause(clause)
    named = builder.build()
    assert repr(named) == repr(numbered)
    assert schlandals.solve(named, weights).estimate == pytest.approx(0.58)
    sizes = [schlandals.compile(p, weights).exact.number_nodes for p in (named, numbered)]
    assert sizes[0] == sizes[1]


def test_the_package_has_the_version_of_the_crate():
    import re

    with open(os.path.join(os.path.dirname(__file__), "..", "..", "Cargo.toml")) as f:
        version = re.search(r'^version = "(.*)"', f.read(), re.M).group(1)
    assert schlandals.__version__ == version


def test_the_package_and_the_crate_have_the_license_of_the_license_file():
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    with open(os.path.join(root, "LICENSE")) as f:
        assert "Permission is hereby granted, free of charge" in f.read()
    with open(os.path.join(root, "Cargo.toml")) as f:
        assert 'license = "MIT"' in f.read()
    with open(os.path.join(root, "pyproject.toml")) as f:
        pyproject = f.read()
    assert 'license = { text = "MIT" }' in pyproject
    assert "License :: OSI Approved :: MIT License" in pyproject
