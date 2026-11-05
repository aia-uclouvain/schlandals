//! Specification tests for exact counting.
//!
//! The expected value of every instance is computed here by enumeration, straight from the
//! definition of the problem (the probability, over the assignments of the distributions, that
//! the Horn formula is satisfiable), and not read from the solver. Instances are small random
//! formulas so that a wrong answer can be traced back by hand.
//!
//! The randomised tests draw "query-style" instances, the shape of every encoding in the papers:
//! binary distributions that all occur in the formula, definite clauses with a non-empty
//! implicant, and one unit negative clause on the head of a clause (the query). Instances that are
//! unsatisfiable or trivially true are skipped. Inputs outside that shape are covered by the
//! reproducers at the end of the file, which are ignored while their bug is parked.
//!
//! Semantics used by the oracle. A probabilistic variable is true exactly when it is the chosen
//! value of its distribution. The formula is a set of Horn clauses: definite clauses (one
//! positive literal, the head, which is a deterministic variable; every other literal is
//! negative) and negative clauses (no positive literal). For a fixed choice the formula is
//! satisfiable iff the least model of the definite clauses falsifies at least one literal of
//! every negative clause.

use schlandals::args::Args;
use schlandals::{Branching, solve};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Small deterministic generator (xorshift), so the tests need no extra dependency and a failing
/// instance can be regenerated from its seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `lo..=hi`
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % ((hi - lo + 1) as u64)) as usize
    }
}

struct Instance {
    /// Weights of each distribution; the variables of the distributions are numbered 1, 2, ...
    /// consecutively, in order.
    distributions: Vec<Vec<f64>>,
    n_deterministic: usize,
    /// DIMACS literals. Definite clauses have exactly one positive literal.
    clauses: Vec<Vec<isize>>,
}

impl Instance {
    fn n_vars(&self) -> usize {
        self.distributions.iter().map(|d| d.len()).sum::<usize>() + self.n_deterministic
    }

    fn to_dimacs(&self) -> String {
        let mut out = format!("p cnf {} {}\n", self.n_vars(), self.clauses.len());
        for d in self.distributions.iter() {
            out.push_str("c p distribution ");
            for w in d.iter() {
                out.push_str(&format!(" {}", w));
            }
            out.push('\n');
        }
        for c in self.clauses.iter() {
            for l in c.iter() {
                out.push_str(&format!("{} ", l));
            }
            out.push_str("0\n");
        }
        out
    }

    /// Probability that the formula is satisfiable, by enumeration of the choices.
    fn brute_force(&self) -> f64 {
        let n_prob = self.n_vars() - self.n_deterministic;
        let mut total = 0.0;
        let mut choice = vec![0usize; self.distributions.len()];
        loop {
            let mut weight = 1.0;
            let mut model = vec![false; self.n_vars() + 1];
            let mut first = 1;
            for (d, c) in self.distributions.iter().zip(choice.iter()) {
                weight *= d[*c];
                model[first + *c] = true;
                first += d.len();
            }
            debug_assert_eq!(first, n_prob + 1);
            // Least model of the definite clauses, by forward chaining
            loop {
                let mut changed = false;
                for c in self.clauses.iter() {
                    if let Some(head) = c.iter().find(|l| **l > 0) {
                        let head = *head as usize;
                        if !model[head]
                            && c.iter().filter(|l| **l < 0).all(|l| model[(-*l) as usize])
                        {
                            model[head] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let satisfiable = self
                .clauses
                .iter()
                .filter(|c| c.iter().all(|l| *l < 0))
                .all(|c| c.iter().any(|l| !model[(-*l) as usize]));
            if satisfiable {
                total += weight;
            }
            // Next choice
            let mut i = 0;
            loop {
                if i == choice.len() {
                    return total;
                }
                choice[i] += 1;
                if choice[i] < self.distributions[i].len() {
                    break;
                }
                choice[i] = 0;
                i += 1;
            }
        }
    }
}

impl Instance {
    /// A random query-style instance (see the module documentation), with its exact probability.
    fn random_query(seed: u64) -> (Self, f64) {
        for attempt in 0.. {
            let mut rng = Rng::new(seed * 1000 + attempt);
            let n_dist = rng.range(2, 6);
            let distributions: Vec<Vec<f64>> = (0..n_dist)
                .map(|_| {
                    let p = rng.range(1, 9) as f64 / 10.0;
                    vec![p, 1.0 - p]
                })
                .collect();
            let n_prob = 2 * n_dist;
            let n_deterministic = rng.range(3, 9);
            let n_vars = n_prob + n_deterministic;
            let mut clauses: Vec<Vec<isize>> = vec![];
            for _ in 0..rng.range(3, 12) {
                let head = n_prob + rng.range(1, n_deterministic);
                let mut clause = vec![head as isize];
                for _ in 0..rng.range(1, 3) {
                    // Half of the implicants are probabilistic, so that the problem splits in
                    // components and the deterministic variables chain.
                    let v = if rng.range(0, 1) == 0 {
                        rng.range(1, n_prob)
                    } else {
                        rng.range(n_prob + 1, n_vars)
                    };
                    if v != head && !clause.contains(&-(v as isize)) {
                        clause.push(-(v as isize));
                    }
                }
                if clause.len() > 1 {
                    clauses.push(clause);
                }
            }
            if clauses.is_empty() {
                continue;
            }
            let query = clauses[rng.range(0, clauses.len() - 1)][0];
            clauses.push(vec![-query]);
            let instance = Self {
                distributions,
                n_deterministic,
                clauses,
            };
            let all_used = (1..=n_prob).all(|v| {
                instance
                    .clauses
                    .iter()
                    .any(|c| c.iter().any(|l| l.unsigned_abs() == v))
            });
            let expected = instance.brute_force();
            if all_used && expected > 1e-9 && expected < 1.0 - 1e-9 {
                return (instance, expected);
            }
        }
        unreachable!()
    }
}

/// The value found by the solver, or `None` if it panicked.
fn solve_file(instance: &Instance, branching: Branching, compile: bool) -> Option<f64> {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(instance.to_dimacs().as_bytes()).unwrap();
    let mut args = Args::default();
    args.set_input(file.path().to_path_buf());
    args.set_branching(branching);
    args.set_compile(compile);
    catch_unwind(AssertUnwindSafe(|| solve(args))).ok()
}

fn assert_exact(instance: &Instance, branching: Branching, compile: bool, context: &str) {
    let expected = instance.brute_force();
    let got = solve_file(instance, branching, compile);
    assert!(
        got.is_some_and(|g| (g - expected).abs() < 1e-9),
        "{context}, branching {branching:?}, compile {compile}: got {got:?}, expected {expected}\n{}",
        instance.to_dimacs()
    );
}

fn check_random_queries(branching: Branching, compile: bool) {
    for seed in 0..300 {
        let (instance, _) = Instance::random_query(seed);
        assert_exact(&instance, branching, compile, &format!("seed {seed}"));
    }
}

macro_rules! random_query_tests {
    ($($name:ident: $branching:ident, $compile:expr $(, $ignore:literal)?;)*) => {
        $(
            #[test]
            $(#[ignore = $ignore])?
            fn $name() {
                check_random_queries(Branching::$branching, $compile);
            }
        )*
    };
}

random_query_tests! {
    search_min_in_degree: MinInDegree, false;
    search_min_out_degree: MinOutDegree, false;
    search_dlcs: DLCS, false, "parked: DLCS panics on distribution choice";
    search_dlcs_var: DLCSVar, false, "parked: DLCS panics on distribution choice";
    compile_min_in_degree: MinInDegree, true, "parked: compile panics in the circuit builder";
    compile_min_out_degree: MinOutDegree, true, "parked: compile panics in the circuit builder";
    compile_dlcs: DLCS, true, "parked: DLCS panics on distribution choice";
    compile_dlcs_var: DLCSVar, true, "parked: DLCS panics on distribution choice";
}

#[test]
fn the_oracle_matches_a_hand_computed_instance() {
    // 1 and 2 form one distribution (0.2 / 0.8), 3 and 4 another (0.3 / 0.7); 5 <- 1 and 3,
    // 5 <- 2 and 4, and 5 must be false.
    let instance = Instance {
        distributions: vec![vec![0.2, 0.8], vec![0.3, 0.7]],
        n_deterministic: 1,
        clauses: vec![vec![5, -1, -3], vec![5, -2, -4], vec![-5]],
    };
    // Satisfiable when neither body holds: (1,4) and (2,3): 0.2 * 0.7 + 0.8 * 0.3
    assert!((instance.brute_force() - 0.38).abs() < 1e-12);
}

// Reproducers. Each one is the smallest instance found for a defect of the solver that is parked
// (see the task notes of the Schlandals v1 release plan). They state what the solver must do, so
// they are ignored until the defect is fixed; run them with `cargo test -- --ignored`.

fn instance(
    distributions: Vec<Vec<f64>>,
    n_deterministic: usize,
    clauses: Vec<Vec<isize>>,
) -> Instance {
    Instance {
        distributions,
        n_deterministic,
        clauses,
    }
}

#[test]
#[ignore = "parked: inconsistent bounds after propagation"]
fn a_distribution_with_three_values_solved_by_propagation() {
    // 4 <- 1 and not 4: only the first value of the distribution is excluded, the answer is 0.6.
    // Search returns the bounds [1.0, 0.6], compile returns 0.
    let i = instance(vec![vec![0.4, 0.3, 0.3]], 1, vec![vec![4, -1], vec![-4]]);
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
#[ignore = "parked: compile returns 0 for a trivially true formula"]
fn compiling_a_formula_without_constraint() {
    // The only clause is the fact `3`: every choice satisfies the formula, the answer is 1.
    // Search gives 1, compile gives 0.
    let i = instance(vec![vec![0.5, 0.5]], 1, vec![vec![3]]);
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
#[ignore = "parked: unsatisfiable formula panics"]
fn an_unsatisfiable_formula_has_probability_zero() {
    let i = instance(vec![vec![0.5, 0.5]], 1, vec![vec![3], vec![-3]]);
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
#[ignore = "parked: negative clause with several literals"]
fn a_negative_clause_with_two_literals() {
    // 8 <- 2, 9 <- 3, and 8 and 9 must not both hold: 1 - 0.5 * 0.6 = 0.7.
    // Search gives 1, compile gives 0.
    let i = instance(
        vec![vec![0.5, 0.5], vec![0.6, 0.4], vec![0.4, 0.6]],
        3,
        vec![vec![8, -2], vec![9, -3], vec![-8, -9]],
    );
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
#[ignore = "parked: negative unit clause on a probabilistic variable"]
fn a_negative_unit_clause_on_a_probabilistic_variable() {
    // Variable 1 must be false: probability 0.5. Panics.
    let i = instance(vec![vec![0.5, 0.5]], 1, vec![vec![-1]]);
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
}

#[test]
#[ignore = "parked: panic in notify_variable_value"]
fn a_chain_of_implications_does_not_panic() {
    // Panics with an index out of bounds in `core/clause.rs`, probably when a learned clause is
    // added. The answer is 0.6 * 0.4 = 0.24.
    let i = instance(
        vec![vec![0.6, 0.4], vec![0.4, 0.6]],
        3,
        vec![
            vec![5, -3],
            vec![7, -6, -5],
            vec![6, -5],
            vec![5, -1],
            vec![-7],
        ],
    );
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
}

#[test]
#[ignore = "parked: DLCS panics on distribution choice"]
fn dlcs_finds_a_distribution_to_branch_on() {
    // DLCS only accepts a distribution whose score is strictly below the number of clauses and
    // `unwrap`s the result, so it panics when none qualifies.
    let i = instance(
        vec![vec![0.4, 0.6], vec![0.4, 0.6]],
        3,
        vec![vec![5, -1, -4], vec![-5]],
    );
    assert_exact(&i, Branching::DLCS, false, "reproducer");
}

#[test]
#[ignore = "parked: compile panics in the circuit builder"]
fn compilation_does_not_panic() {
    // Panics with an index out of bounds in `ac/ac.rs`. The answer is 0.3; search gives it.
    let i = instance(
        vec![
            vec![0.6, 0.4],
            vec![0.7, 0.3],
            vec![0.4, 0.6],
            vec![0.8, 0.2],
        ],
        2,
        vec![vec![9, -3], vec![9, -5, -6], vec![-9]],
    );
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}
