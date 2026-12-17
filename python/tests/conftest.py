import os

import pytest

# The instances of the repository
INSTANCES = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "instances")
PERF = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "perf")


@pytest.fixture
def two_paths():
    """1 and 2 form A (0.6 / 0.4), 3 and 4 form B (0.7 / 0.3); 5 <- 1, 6 <- 5 and 3,
    5 <- 2 and 4, and 6 must be false. With 3, 4 is false, so 6 is 1 and 3: the probability is
    1 - 0.6 * 0.7 = 0.58, and the most probable model is 2 and 3, of weight 0.28"""
    import schlandals

    builder = schlandals.ProblemBuilder()
    builder.add_distribution(2)
    builder.add_distribution(2)
    builder.add_existential_variables(2)
    for clause in [[5, -1], [6, -5, -3], [5, -2, -4], [-6]]:
        builder.add_clause(clause)
    return builder.build(), [[0.6, 0.4], [0.7, 0.3]]
