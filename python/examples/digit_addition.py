"""Learns to recognise digits from the sums of pairs of them, the neuro-symbolic benchmark of
"MNIST addition" (Manhaeve et al., "DeepProbLog: Neural Probabilistic Logic Programming",
NeurIPS 2018), on the 8x8 digits bundled with scikit-learn (``pip install scikit-learn``), so that
it runs offline in a minute on a CPU.

Each example is two images and their sum. A network gives, for each image, the log-weights of the
ten values of a distribution (its digit). The query "the sum is s" is the problem of two
distributions of ten values whose clauses forbid every pair (i, j) with i + j != s: a negative
clause (not i or not j) each. Its probability is the sum of p_i q_j over the pairs of sum s. The
19 queries are compiled once; each batch evaluates, for each example, the query of its sum, and
the loss is its negative log-likelihood. The digits are never shown to the network.

    python digit_addition.py --epochs 10
"""

import argparse

import torch
from sklearn.datasets import load_digits

import schlandals
from schlandals.torch import QueryLayer


def sum_query(s):
    """The problem "the sum of the two digits is s": the digit i of the first image is the
    variable i + 1, the digit j of the second the variable 11 + j"""
    builder = schlandals.ProblemBuilder()
    builder.add_distribution(10)
    builder.add_distribution(10)
    for i in range(10):
        for j in range(10):
            if i + j != s:
                builder.add_clause([-(i + 1), -(11 + j)])
    return builder.build()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    digits = load_digits()
    images = torch.tensor(digits.data, dtype=torch.float32) / 16.0
    labels = torch.tensor(digits.target)
    order = torch.randperm(len(images))
    train, test = order[:1400], order[1400:]

    uniform = [[0.1] * 10, [0.1] * 10]
    queries = QueryLayer(schlandals.Queries([sum_query(s) for s in range(19)], [uniform] * 19))
    network = torch.nn.Sequential(
        torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10), torch.nn.LogSoftmax(dim=1)
    )
    optimiser = torch.optim.Adam(network.parameters(), lr=1e-3)

    for epoch in range(args.epochs):
        # Pairs of training images, and their sums: the only supervision
        shuffled = train[torch.randperm(len(train))]
        pairs = shuffled[: len(shuffled) // 2 * 2].reshape(-1, 2)
        total = 0.0
        for start in range(0, len(pairs), args.batch):
            batch = pairs[start : start + args.batch]
            log_p = network(images[batch.flatten()]).reshape(len(batch), 2, 10)
            sums = (labels[batch[:, 0]] + labels[batch[:, 1]]).tolist()
            out = queries([[x[0], x[1]] for x in log_p], sums)
            loss = -out.mean(dim=1).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        with torch.no_grad():
            accuracy = (network(images[test]).argmax(dim=1) == labels[test]).float().mean().item()
        print(f"epoch {epoch + 1}: loss {total / len(pairs):.4f}, digit accuracy on the test images {accuracy:.3f}")


if __name__ == "__main__":
    main()
