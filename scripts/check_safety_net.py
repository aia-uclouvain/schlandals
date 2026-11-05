#!/usr/bin/env python3
"""Check that the test suite notices a broken solver.

Each mutation below breaks one mechanism of the solver on purpose, in a copy of the source that
is restored afterwards. The specification tests of `tests/oracle_tests.rs` (brute-force
enumeration) must fail for every one of them, otherwise they are not a safety net for that
mechanism and the clean-up must not touch it yet.

    scripts/check_safety_net.py

Run it after changing the mutated functions, since the text to replace must still exist.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MUTATIONS = {
    "unit propagation: never count the deterministic variables of a body that became true": (
        "src/propagator.rs",
        """                for clause in g[variable].iter_clauses_negative_occurence(state) {
                    g[clause].decrement_deterministic_in_body(state);
                }""",
        """                for _clause in g[variable].iter_clauses_negative_occurence(state) {}""",
    ),
    "reachability: no clause is ever false-reachable (everything looks unconstrained)": (
        "src/propagator.rs",
        """        if !self.clause_flags[clause.0].is_set(ClauseFlag::FalseReachable) {
            self.clause_flags[clause.0].set(ClauseFlag::FalseReachable);""",
        """        if false {
            self.clause_flags[clause.0].set(ClauseFlag::FalseReachable);""",
    ),
    "components: clauses that share a distribution are not put in the same component": (
        "src/core/components.rs",
        """                                        for c in g[v]
                                            .iter_clauses_negative_occurence(state)
                                            .filter(|c| !g[*c].is_learned())
                                        {
                                            self.exploration_stack.push(c);
                                        }
                                        for c in g[v]
                                            .iter_clauses_positive_occurence(state)
                                            .filter(|c| !g[*c].is_learned())
                                        {
                                            self.exploration_stack.push(c);
                                        }""",
        "",
    ),
}


def main():
    escaped = []
    for name, (path, old, new) in MUTATIONS.items():
        full = os.path.join(ROOT, path)
        original = open(full).read()
        if old not in original:
            sys.exit(f"cannot apply the mutation '{name}': the text to replace is not in {path}")
        try:
            open(full, "w").write(original.replace(old, new, 1))
            result = subprocess.run(
                ["cargo", "test", "--release", "--test", "oracle_tests"],
                cwd=ROOT, capture_output=True, text=True,
            )
        finally:
            open(full, "w").write(original)
        caught = result.returncode != 0
        print(("caught   " if caught else "ESCAPED  ") + name)
        if not caught:
            escaped.append(name)
    if escaped:
        sys.exit(f"{len(escaped)} mutation(s) not caught by the specification tests")


main()
