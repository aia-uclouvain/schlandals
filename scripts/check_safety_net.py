#!/usr/bin/env python3
"""Check that the test suite notices a broken solver.

Each mutation below breaks one mechanism of the solver on purpose, in a copy of the source that
is restored afterwards. The specification tests of `tests/oracle_tests.rs` (brute-force
enumeration) must fail for every one of them, otherwise they are not a safety net for that
mechanism and the clean-up must not touch it yet. A mechanism that random instances do not
exercise names the test that catches it instead.

    scripts/check_safety_net.py

Run it after changing the mutated functions, since the text to replace must still exist.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MUTATIONS = {
    "unit propagation: never count the deterministic variables of a body that became true": (
        "src/search_state.rs",
        """        for clause in problem[variable].clauses_negative() {
            self.trail
                .decrement_usize(self.clauses[clause.0].number_deterministic_in_body);
        }""",
        """        for _clause in problem[variable].clauses_negative() {}""",
        None,
    ),
    "reachability: the reachability stops at the clauses it starts from": (
        "src/propagator.rs",
        """                if !flags[n.0].is_set(flag) {""",
        """                if false {""",
        None,
    ),
    "components: clauses that share a distribution are not put in the same component": (
        "src/components.rs",
        """                                        self.push_occurrences(state, v);""",
        "",
        None,
    ),
    "components: a deterministic variable connects its clauses without a head or a body": (
        "src/components.rs",
        """                        } else if state.positive_occurrences(variable).next().is_some()
                            && state.negative_occurrences(variable).next().is_some()
                        {""",
        """                        } else {""",
        ["--lib", "components::detection_tests"],
    ),
    "components: a deterministic variable connects nothing": (
        "src/components.rs",
        """                            self.push_occurrences(state, variable);""",
        "",
        None,
    ),
    "clause learning: the cache keeps the explorations of the branches without a model": (
        "src/solver.rs",
        """                        if self.learning && branch_lower.is_zero() {
                            self.undo_since(mark);
                        }""",
        "",
        # Poisoning needs a learned clause that a sibling without model implies, which random
        # instances did not give in 40 000 tries: a constructed problem catches it
        ["--lib", "solver::tests::a_learned_clause_does_not_poison_the_cache"],
    ),
    "clause learning: the learned clause keeps the unique implication point true": (
        "src/propagator.rs",
        """        let mut literals = vec![Literal::from_variable(
            uip.to_variable(),
            !uip.is_positive(),
        )];""",
        """        let mut literals = vec![Literal::from_variable(
            uip.to_variable(),
            uip.is_positive(),
        )];""",
        None,
    ),
    "implication graph: a deactivated clause stays in the active occurrences of its variables": (
        "src/search_state.rs",
        """        self.occurrences.remove(&mut self.trail, clause);""",
        "",
        # A stale clause only makes the reachability keep more clauses, which the counts survive
        ["--lib", "search_state::tests"],
    ),
    "incidence lists: the entry moved by a removal keeps its old position": (
        "src/incidence.rs",
        """            self.positions[self.entries[position].1 as usize] = position as u32;
""",
        "",
        ["--lib", "incidence::tests"],
    ),
    "incidence lists: a clause removed twice from a list is removed twice": (
        "src/incidence.rs",
        """        if position >= last {
            return;
        }""",
        "",
        ["--lib"],
    ),
    "branching: a tie on the degree goes to the first clause, whatever its other degree": (
        "src/branching.rs",
        """        let key = (first, Reverse(other(clause)), clause.0);""",
        """        let key = (first, Reverse(0), clause.0);""",
        ["--lib", "branching::tests"],
    ),
    "caching: a clause that loses an unwatched literal is not marked modified (not in the key)": (
        "src/propagator.rs",
        """            state.set_modified_occurrences(variable);
""",
        "",
        None,
    ),
}


def main():
    escaped = []
    for name, (path, old, new, tests) in MUTATIONS.items():
        full = os.path.join(ROOT, path)
        original = open(full).read()
        if old not in original:
            sys.exit(f"cannot apply the mutation '{name}': the text to replace is not in {path}")
        try:
            open(full, "w").write(original.replace(old, new, 1))
            result = subprocess.run(
                ["cargo", "test", "--release"] + (tests or ["--test", "oracle_tests"]),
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
