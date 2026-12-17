"""Reads a problem from a file, solves it by search and by compilation, and prints the results.

    python solve.py tests/instances/bayesian_networks/asia_xray_true.cnf
    python solve.py tests/perf/Hungary.graph "58 61" --epsilon 0.1
"""

import argparse
import time

import schlandals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="a .cnf, .uai or .graph file")
    parser.add_argument("query", nargs="?", help="the evidence of a .uai file, the source and target of a .graph")
    parser.add_argument("--epsilon", type=float, default=0.0, help="the approximation factor of the search")
    parser.add_argument("--branching", choices=["in", "out"], default="in", help="MIN_IN_DEGREE or MIN_OUT_DEGREE")
    args = parser.parse_args(argv)

    problem, weights = schlandals.read(args.path, args.query)
    print(problem)
    branching = {"in": schlandals.Branching.MIN_IN_DEGREE, "out": schlandals.Branching.MIN_OUT_DEGREE}[args.branching]

    start = time.perf_counter()
    solution = schlandals.solve(
        problem, weights, config=schlandals.SearchConfig(branching=branching, epsilon=args.epsilon)
    )
    print(f"search: {solution} in {time.perf_counter() - start:.3f}s")

    start = time.perf_counter()
    compilation = schlandals.compile(problem, weights, config=schlandals.CompilationConfig(branching=branching))
    circuit = compilation.exact
    print(f"compilation: {circuit} of value {circuit.value()} in {time.perf_counter() - start:.3f}s")
    print(f"most probable model: {compilation.best_model(weights)}")


if __name__ == "__main__":
    main()
