import math

import pytest

import schlandals


def two_queries():
    """Two distributions A = (a1, a2) and B = (b1, b2), and two queries: Q0, as `two_paths`, of
    probability 1 - a1 b1, and Q1: 5 <- 1, 5 <- 2 and 4, not 5, of probability a2 b1"""
    problems = []
    for clauses in ([[5, -1], [6, -5, -3], [5, -2, -4], [-6]], [[5, -1], [5, -2, -4], [-5]]):
        builder = schlandals.ProblemBuilder()
        builder.add_distribution(2)
        builder.add_distribution(2)
        builder.add_existential_variables(max(abs(l) for clause in clauses for l in clause) - 4)
        for clause in clauses:
            builder.add_clause(clause)
        problems.append(builder.build())
    weights = [[0.6, 0.4], [0.7, 0.3]]
    return schlandals.Queries(problems, [weights, weights])


def flat(shares):
    return [x for d in shares for x in d]


def logs(weights):
    return [[math.log(w) for w in d] for d in weights]


def test_the_queries_give_their_log_probabilities_and_shares():
    queries = two_queries()
    assert len(queries) == 2
    (a1, a2), (b1, b2) = weights = [[0.2, 0.8], [0.9, 0.1]]
    values, lower, upper = queries.forward([logs(weights), logs(weights)])
    assert values[0] == pytest.approx((math.log(1 - a1 * b1),) * 2)
    assert values[1] == pytest.approx((math.log(a2 * b1),) * 2)
    # Q1: as a polynomial in the four weights, f = a2 b1 (the models choose 2 and 3), so
    # d ln f / d ln a2 = d ln f / d ln b1 = 1, and 0 for the others
    assert flat(lower[1]) == pytest.approx([0.0, 1.0, 1.0, 0.0])
    assert lower == upper
    # Q0: f = (a1 + a2)(b1 + b2) - a1 b1, and d ln f / d ln w = (w / f) df/dw: df/da1 = b2,
    # df/da2 = b1 + b2, df/db1 = a2, df/db2 = a1 + a2
    f = 1 - a1 * b1
    expected = [a1 * b2 / f, a2 * (b1 + b2) / f, b1 * a2 / f, b2 * (a1 + a2) / f]
    assert flat(lower[0]) == pytest.approx(expected)
    # The circuit of a query gives the same value
    assert queries.compilation(0).exact.evaluate(weights) == pytest.approx(f)


def test_selected_queries_are_evaluated_in_order_with_repetitions():
    queries = two_queries()
    w, v = logs([[0.2, 0.8], [0.9, 0.1]]), logs([[0.5, 0.5], [0.5, 0.5]])
    values, _, _ = queries.forward([w, v, w], queries=[1, 0, 1])
    assert [x[0] for x in values] == pytest.approx([math.log(0.8 * 0.9), math.log(0.75), math.log(0.8 * 0.9)])


def test_invalid_queries_and_weights_are_refused():
    queries = two_queries()
    w = logs([[0.2, 0.8], [0.9, 0.1]])
    with pytest.raises(schlandals.InvalidArgumentError, match="one entry per query"):
        queries.forward([w])
    with pytest.raises(schlandals.InvalidArgumentError, match="index 2"):
        queries.forward([w], queries=[2])
    with pytest.raises(schlandals.InvalidArgumentError, match="index 5"):
        queries.compilation(5)
    with pytest.raises(schlandals.InvalidArgumentError):
        queries.forward([[w[0]]], queries=[0])
    with pytest.raises(schlandals.InvalidArgumentError, match="one entry per problem"):
        schlandals.Queries([], [[[0.5, 0.5]]])


torch = pytest.importorskip("torch")
from schlandals.torch import QueryLayer, query_function  # noqa: E402


def test_the_layer_gradient_is_that_of_finite_differences():
    queries = two_queries()
    a = torch.tensor([0.2, 0.8], dtype=torch.float64).log().requires_grad_()
    b = torch.tensor([0.9, 0.1], dtype=torch.float64).log().requires_grad_()
    # Both queries, then Q1 and Q0 again on shared tensors: the gradients of a tensor are added
    assert torch.autograd.gradcheck(lambda a, b: query_function(queries, [[a, b], [a, b]]), (a, b))
    assert torch.autograd.gradcheck(lambda a, b: query_function(queries, [[a, b], [b.flip(0), a]], [1, 0]), (a, b))


def test_the_layer_gradient_with_bounds_is_that_of_each_bound():
    # Q0 compiled with a time limit of 0: a lower and an upper circuit, of different values
    problem, _ = schlandals.problem_of([[0.6, 0.4], [0.7, 0.3]], [[5, -1], [6, -5, -3], [5, -2, -4], [-6]])
    problems = [problem]
    config = schlandals.CompilationConfig(time_limit=0)
    queries = schlandals.Queries(problems, [[[0.6, 0.4], [0.7, 0.3]]], config=config)
    if queries.compilation(0).is_exact:
        pytest.skip("the compilation ended before its first check of the time")
    a = torch.tensor([0.2, 0.8], dtype=torch.float64).log().requires_grad_()
    b = torch.tensor([0.9, 0.1], dtype=torch.float64).log().requires_grad_()
    out = query_function(queries, [[a, b]])
    assert out[0, 0] <= math.log(1 - 0.2 * 0.9) + 1e-12 <= out[0, 1] + 2e-12
    # The lower circuit has no model here: its log-value is minus infinity, with no gradient
    out[0, 0].backward(retain_graph=True)
    assert a.grad.abs().sum() == 0 and b.grad.abs().sum() == 0
    if out[0, 0] == -math.inf:
        bounds = [1]
    else:
        bounds = [0, 1]
    for bound in bounds:
        assert torch.autograd.gradcheck(lambda a, b: query_function(queries, [[a, b]])[:, bound], (a, b))


def test_a_network_learns_a_distribution_from_observed_queries():
    # The two queries observed with the probabilities of A = (0.3, 0.7), B = (0.6, 0.4): the
    # logits of A and B, learned by maximising the likelihood of the observations (a Bernoulli
    # cross-entropy of each query), find the weights back
    queries = QueryLayer(two_queries())
    torch.manual_seed(0)
    logits = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    targets = torch.tensor([1 - 0.3 * 0.6, 0.7 * 0.6], dtype=torch.float64)
    optimiser = torch.optim.Adam([logits], lr=0.05)
    for _ in range(500):
        optimiser.zero_grad()
        log_p = torch.log_softmax(logits, dim=1)
        out = queries([[log_p[0], log_p[1]], [log_p[0], log_p[1]]]).mean(dim=1)
        p = out.exp().clamp(1e-12, 1 - 1e-12)
        loss = -(targets * p.log() + (1 - targets) * torch.log1p(-p)).sum()
        loss.backward()
        optimiser.step()
    learned = torch.softmax(logits, dim=1).detach()
    assert learned[0, 0].item() == pytest.approx(0.3, abs=1e-3)
    assert learned[1, 0].item() == pytest.approx(0.6, abs=1e-3)


def test_a_log_weight_that_is_not_a_vector_is_refused():
    queries = two_queries()
    with pytest.raises(schlandals.InvalidArgumentError, match="1-D"):
        query_function(queries, [[torch.zeros(2, 2), torch.zeros(2)], [torch.zeros(2), torch.zeros(2)]])
    assert repr(QueryLayer(queries)) == "QueryLayer(queries=2)"
