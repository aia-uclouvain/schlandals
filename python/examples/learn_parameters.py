"""Learns the probabilities of the edges of a probabilistic graph from observed queries.

The probability that two nodes are not connected is observed for random pairs of nodes (here,
computed with the probabilities of the file, which are then forgotten). Each edge is a
distribution (up, down) whose logits are learned by maximising the likelihood of the
observations, as a Bernoulli event per pair: the queries are compiled once, and evaluated with
their gradients at each step (``schlandals.torch``). No network: the logits are the parameters.

    python learn_parameters.py tests/perf/Hungary.graph --pairs 40 --steps 300
"""

import argparse
import random

import torch

import schlandals
from schlandals.torch import QueryLayer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("graph", help="a .graph file")
    parser.add_argument("--pairs", type=int, default=40, help="the number of observed pairs of nodes")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    with open(args.graph) as f:
        nodes = sorted({name for line in f.readlines()[1:] for name in line.split()[:2]})
    problems, targets = [], []
    true_weights = None
    while len(problems) < args.pairs:
        source, target = rng.sample(nodes, 2)
        problem, weights = schlandals.read(args.graph, f"{source} {target}")
        probability = schlandals.solve(problem, weights).estimate
        if 1e-6 < probability < 1 - 1e-6:
            problems.append(problem)
            targets.append(probability)
            true_weights = weights
    # Every query has the edges of the graph as its distributions, in the order of the file. They
    # are compiled with uniform weights: none is 0, so every value is in the circuits.
    uniform = [[0.5, 0.5] for _ in true_weights]
    queries = QueryLayer(schlandals.Queries(problems, [uniform] * len(problems)))
    print(f"{len(problems)} queries over {len(true_weights)} edges compiled")

    logits = torch.nn.Parameter(torch.zeros(len(true_weights), 2, dtype=torch.float64))
    targets = torch.tensor(targets, dtype=torch.float64)
    optimiser = torch.optim.Adam([logits], lr=0.05)
    for step in range(args.steps + 1):
        optimiser.zero_grad()
        log_p = torch.log_softmax(logits, dim=1)
        edges = list(log_p)
        # The mean of the two bounds (equal here: the compilations are exact)
        p = queries([edges] * len(problems)).mean(dim=1).exp().clamp(1e-12, 1 - 1e-12)
        loss = -(targets * p.log() + (1 - targets) * torch.log1p(-p)).mean()
        loss.backward()
        optimiser.step()
        if step % 50 == 0:
            error = (p - targets).abs().max().item()
            print(f"step {step:4d}: loss {loss.item():.6f}, largest error on the queries {error:.2e}")

    learned = torch.softmax(logits, dim=1)[:, 0].detach()
    truth = torch.tensor([w[0] for w in true_weights], dtype=torch.float64)
    print(f"mean absolute error on the edges: {(learned - truth).abs().mean().item():.3f} "
          "(the queries do not determine every edge)")


if __name__ == "__main__":
    main()
