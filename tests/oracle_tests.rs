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
//! unsatisfiable or trivially true are skipped. A second generator draws general Horn instances:
//! distributions with two or three values, some of them in no clause, several negative clauses
//! with up to three literals, and bodies that mix probabilistic and existential variables.
//! Other inputs are covered by the reproducers at the end of the file.
//!
//! Semantics used by the oracle. A probabilistic variable is true exactly when it is the chosen
//! value of its distribution. The formula is a set of Horn clauses: definite clauses (one
//! positive literal, the head, which is an existential variable; every other literal is
//! negative) and negative clauses (no positive literal). For a fixed choice the formula is
//! satisfiable iff the least model of the definite clauses falsifies at least one literal of
//! every negative clause.

use schlandals::compilation::ArithmeticCircuit;
use schlandals::compilation::{self, Compilation, CompilationConfig};
use schlandals::learning::Queries;
use schlandals::modelling::{Labels, Problem, ProblemBuilder};
use schlandals::search::{self, Branching, SearchConfig};
use schlandals::semiring::{
    Boolean, FromWeight, LogProbability, MaxLogProbability, OrderedSemiring, Semiring,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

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
    n_existential: usize,
    /// DIMACS literals. Definite clauses have exactly one positive literal.
    clauses: Vec<Vec<isize>>,
}

impl Instance {
    /// The problem of the instance, and the labels of its weights
    fn problem(&self) -> (Arc<Problem>, Labels<LogProbability>) {
        let mut builder = ProblemBuilder::new();
        for weights in &self.distributions {
            builder.add_distribution(weights.len()).unwrap();
        }
        builder.add_existential_variables(self.n_existential);
        for clause in &self.clauses {
            builder.add_clause(clause.clone()).unwrap();
        }
        let problem = builder.build();
        let labels = Labels::from_weights(&problem, &self.distributions).unwrap();
        (Arc::new(problem), labels)
    }

    fn n_vars(&self) -> usize {
        self.distributions.iter().map(|d| d.len()).sum::<usize>() + self.n_existential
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
        let mut total = 0.0;
        self.for_each_model(|_, weight| total += weight);
        total
    }

    /// The weight of the models, and for each value of each distribution the weight of the
    /// models that choose it, by enumeration of the choices.
    fn brute_force_marginals(&self) -> (f64, Vec<Vec<f64>>) {
        let mut total = 0.0;
        let mut by_value: Vec<Vec<f64>> = self
            .distributions
            .iter()
            .map(|d| vec![0.0; d.len()])
            .collect();
        self.for_each_model(|choice, weight| {
            total += weight;
            for (d, c) in choice.iter().enumerate() {
                by_value[d][*c] += weight;
            }
        });
        (total, by_value)
    }

    /// The weight of the most probable model, 0 if there is none: the count in the max semiring
    fn brute_force_max(&self) -> f64 {
        let mut best: f64 = 0.0;
        self.for_each_model(|_, weight| best = best.max(weight));
        best
    }

    /// Whether a model has a weight above 0: the count in the Boolean semiring, whose labels are
    /// true for the weights above 0
    fn brute_force_exists(&self) -> bool {
        let mut exists = false;
        self.for_each_model(|_, weight| exists |= weight > 0.0);
        exists
    }

    /// The instance with the first value of each distribution impossible (weight 0), which makes
    /// some formulas unsatisfiable
    fn without_first_values(&self) -> Instance {
        let mut distributions = self.distributions.clone();
        for weights in distributions.iter_mut() {
            weights[0] = 0.0;
        }
        Instance {
            distributions,
            n_existential: self.n_existential,
            clauses: self.clauses.clone(),
        }
    }

    /// The weight of a choice of one value per distribution
    fn weight(&self, choice: &[usize]) -> f64 {
        self.distributions
            .iter()
            .zip(choice)
            .map(|(d, c)| d[*c])
            .product()
    }

    /// Whether the formula is satisfiable for the choice of one value per distribution: the least
    /// model of the definite clauses, by forward chaining, falsifies a literal of every negative
    /// clause
    fn is_model(&self, choice: &[usize]) -> bool {
        let n_prob = self.n_vars() - self.n_existential;
        let mut model = vec![false; self.n_vars() + 1];
        let mut first = 1;
        for (d, c) in self.distributions.iter().zip(choice.iter()) {
            model[first + *c] = true;
            first += d.len();
        }
        debug_assert_eq!(first, n_prob + 1);
        loop {
            let mut changed = false;
            for c in self.clauses.iter() {
                if let Some(head) = c.iter().find(|l| **l > 0) {
                    let head = *head as usize;
                    if !model[head] && c.iter().filter(|l| **l < 0).all(|l| model[(-*l) as usize]) {
                        model[head] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.clauses
            .iter()
            .filter(|c| c.iter().all(|l| *l < 0))
            .all(|c| c.iter().any(|l| !model[(-*l) as usize]))
    }

    /// Calls `f` with the choice (one value per distribution) and the weight of every model.
    fn for_each_model(&self, mut f: impl FnMut(&[usize], f64)) {
        let mut choice = vec![0usize; self.distributions.len()];
        loop {
            if self.is_model(&choice) {
                f(&choice, self.weight(&choice));
            }
            // Next choice
            let mut i = 0;
            loop {
                if i == choice.len() {
                    return;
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
            let n_existential = rng.range(3, 9);
            let n_vars = n_prob + n_existential;
            let mut clauses: Vec<Vec<isize>> = vec![];
            for _ in 0..rng.range(3, 12) {
                let head = n_prob + rng.range(1, n_existential);
                let mut clause = vec![head as isize];
                for _ in 0..rng.range(1, 3) {
                    // Half of the implicants are probabilistic, so that the problem splits in
                    // components and the existential variables chain.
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
                n_existential,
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

impl Instance {
    /// A random undirected graph query, encoded as `schlandals.read_graph` does: five to eight
    /// nodes, seven to twelve edges (parallel edges allowed), each a distribution {present,
    /// absent} and the clauses v <- u, e and u <- v, e; the source a fact and, for `targets`
    /// targets (the last nodes), the clause that not all of them are reached.
    /// Present edges between nodes not reached make equivalent variables, whose parts the cache
    /// keys leave out. Instances that are trivially decided are skipped.
    fn random_graph(seed: u64, targets: usize) -> (Self, f64) {
        for attempt in 0.. {
            let mut rng = Rng::new(seed * 1000 + attempt + 13);
            let nodes = rng.range(5, 8);
            let edges: Vec<(usize, usize)> = (0..rng.range(7, 12))
                .map(|_| {
                    let u = rng.range(0, nodes - 1);
                    let v = (u + rng.range(1, nodes - 1)) % nodes;
                    (u, v)
                })
                .collect();
            let distributions: Vec<Vec<f64>> = edges
                .iter()
                .map(|_| {
                    let p = rng.range(1, 9) as f64 / 10.0;
                    vec![p, 1.0 - p]
                })
                .collect();
            let node = |v: usize| (2 * edges.len() + v + 1) as isize;
            let mut clauses = vec![];
            for (i, &(u, v)) in edges.iter().enumerate() {
                let present = 2 * i as isize + 1;
                clauses.push(vec![node(v), -node(u), -present]);
                clauses.push(vec![node(u), -node(v), -present]);
            }
            clauses.push(vec![node(0)]);
            clauses.push((nodes - targets..nodes).map(|v| -node(v)).collect());
            let instance = Self {
                distributions,
                n_existential: nodes,
                clauses,
            };
            let expected = instance.brute_force();
            if expected > 1e-9 && expected < 1.0 - 1e-9 {
                return (instance, expected);
            }
        }
        unreachable!()
    }
}

impl Instance {
    /// A random general Horn instance (see the module documentation), with its exact probability:
    /// five to eight distributions with two or three values, some of them in no clause; two to
    /// four definite clauses with one or two literals in the body; and two negative clauses of up
    /// to three literals. Half of the literals are on probabilistic variables. Instances that are
    /// unsatisfiable or trivially true are skipped.
    fn random_horn(seed: u64) -> (Self, f64) {
        for attempt in 0.. {
            let mut rng = Rng::new(seed * 1000 + attempt + 7);
            let distributions: Vec<Vec<f64>> = (0..rng.range(5, 8))
                .map(|_| {
                    let weights: Vec<f64> = (0..rng.range(2, 3))
                        .map(|_| rng.range(1, 8) as f64)
                        .collect();
                    let total: f64 = weights.iter().sum();
                    weights.iter().map(|w| w / total).collect()
                })
                .collect();
            let n_prob: usize = distributions.iter().map(|d| d.len()).sum();
            let n_existential = rng.range(6, 9);
            let n_vars = n_prob + n_existential;
            let mut clauses: Vec<Vec<isize>> = vec![];
            let body = |rng: &mut Rng, clause: &mut Vec<isize>, size: usize| {
                for _ in 0..size {
                    let v = if rng.range(0, 1) == 0 {
                        rng.range(1, n_prob)
                    } else {
                        rng.range(n_prob + 1, n_vars)
                    } as isize;
                    if !clause.contains(&v) && !clause.contains(&-v) {
                        clause.push(-v);
                    }
                }
            };
            for _ in 0..rng.range(2, 4) {
                let mut clause = vec![(n_prob + rng.range(1, n_existential)) as isize];
                let size = rng.range(1, 2);
                body(&mut rng, &mut clause, size);
                if clause.len() > 1 {
                    clauses.push(clause);
                }
            }
            for _ in 0..2 {
                let mut clause = vec![];
                body(&mut rng, &mut clause, 3);
                clauses.push(clause);
            }
            let instance = Self {
                distributions,
                n_existential,
                clauses,
            };
            let expected = instance.brute_force();
            if expected > 1e-9 && expected < 1.0 - 1e-9 {
                return (instance, expected);
            }
        }
        unreachable!()
    }
}

/// The value of `circuit` for its compiled labels, as a probability
fn value(circuit: &ArithmeticCircuit) -> f64 {
    circuit.value().to_linear()
}

/// The value of `circuit` for the weights `w` of the values of `problem`, rounded in its
/// direction
fn at(circuit: &ArithmeticCircuit, problem: &Problem, w: &[Vec<f64>]) -> f64 {
    let labels = Labels::<LogProbability>::from_weights(problem, w).unwrap();
    circuit.evaluate_bound(&labels).unwrap().to_linear()
}

/// The value of `circuit` for the weights `w` of the values of `problem`, and its derivative in
/// each weight: the outside values in probabilities
fn derivatives(
    circuit: &ArithmeticCircuit,
    problem: &Problem,
    w: &[Vec<f64>],
) -> (f64, Vec<Vec<f64>>) {
    let labels = Labels::<LogProbability>::from_weights(problem, w).unwrap();
    let (value, outside) = circuit.outside(&labels).unwrap();
    let outside = outside
        .iter()
        .map(|d| d.iter().map(|o| o.to_linear()).collect())
        .collect();
    (value.to_linear(), outside)
}

/// The value found by the solver, or `None` if it panicked.
fn solve_exact(
    instance: &Instance,
    branching: Branching,
    compile: bool,
    learning: bool,
) -> Option<f64> {
    let (problem, labels) = instance.problem();
    catch_unwind(AssertUnwindSafe(|| {
        if compile {
            let config = CompilationConfig::default()
                .with_branching(branching)
                .with_clause_learning(learning);
            match compilation::compile(&problem, &labels, &config).unwrap() {
                Compilation::Exact(circuit) => circuit.value().to_linear(),
                _ => unreachable!("an exact compilation"),
            }
        } else {
            let config = SearchConfig::default()
                .with_branching(branching)
                .with_clause_learning(learning);
            search::solve(&problem, &labels, &config)
                .unwrap()
                .estimate()
        }
    }))
    .ok()
}

fn assert_exact(instance: &Instance, branching: Branching, compile: bool, context: &str) {
    for learning in [false, true] {
        assert_exact_with(instance, branching, compile, learning, context);
    }
}

fn assert_exact_with(
    instance: &Instance,
    branching: Branching,
    compile: bool,
    learning: bool,
    context: &str,
) {
    let expected = instance.brute_force();
    let got = solve_exact(instance, branching, compile, learning);
    assert!(
        got.is_some_and(|g| (g - expected).abs() < 1e-9),
        "{context}, branching {branching:?}, compile {compile}, learning {learning}: got {got:?}, expected {expected}\n{}",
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
    compile_min_in_degree: MinInDegree, true;
    compile_min_out_degree: MinOutDegree, true;
    search_beam_frontier: BeamFrontier, false;
    compile_beam_frontier: BeamFrontier, true;
}

fn check_random_horn(branching: Branching, compile: bool) {
    for seed in 0..300 {
        let (instance, _) = Instance::random_horn(seed);
        assert_exact(&instance, branching, compile, &format!("horn seed {seed}"));
    }
}

#[test]
fn graph_queries_are_counted_exactly() {
    for branching in ALL_BRANCHINGS {
        for (seed, targets) in (0..150).flat_map(|seed| (1..=3).map(move |k| (seed, k))) {
            let (instance, _) = Instance::random_graph(seed, targets);
            let name = format!("graph seed {seed}, {targets} targets");
            assert_exact(&instance, branching, false, &name);
            assert_exact(&instance, branching, true, &name);
        }
    }
}

#[test]
fn general_horn_instances_are_counted_exactly() {
    for branching in ALL_BRANCHINGS {
        check_random_horn(branching, false);
        check_random_horn(branching, true);
    }
}

#[test]
fn general_horn_instances_keep_their_bounds() {
    // More seeds with LDS: the cache key defect of
    // `sub_problems_whose_clauses_lost_an_unwatched_literal_are_not_confused_in_the_cache` showed
    // first at seeds 1455 and 2095, under LDS, which explores the same sub-problems again
    for seed in 0..2100 {
        let (instance, _) = Instance::random_horn(seed);
        for mode in MODES.iter().filter(|m| seed < 300 || m.lds) {
            for branching in ALL_BRANCHINGS {
                assert_bounds_with(&instance, branching, *mode, &format!("horn seed {seed}"));
            }
        }
    }
}

#[test]
fn the_oracle_matches_a_hand_computed_instance() {
    // 1 and 2 form one distribution (0.2 / 0.8), 3 and 4 another (0.3 / 0.7); 5 <- 1 and 3,
    // 5 <- 2 and 4, and 5 must be false.
    let instance = Instance {
        distributions: vec![vec![0.2, 0.8], vec![0.3, 0.7]],
        n_existential: 1,
        clauses: vec![vec![5, -1, -3], vec![5, -2, -4], vec![-5]],
    };
    // Satisfiable when neither body holds: (1,4) and (2,3): 0.2 * 0.7 + 0.8 * 0.3
    assert!((instance.brute_force() - 0.38).abs() < 1e-12);
}

// Bounds and epsilon-approximation.
//
// The solver returns an interval [lb, ub] that contains the probability p. With a requested
// epsilon it stops as soon as ub <= lb * (1 + epsilon)^2, so that the estimate sqrt(lb * ub) is
// within a factor 1 + epsilon of p: p / (1 + epsilon) <= estimate <= p * (1 + epsilon). These
// tests state that contract; they do not depend on how the search reaches it.

/// Slack for floating point arithmetic on the bounds.
const TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
struct Mode {
    epsilon: f64,
    lds: bool,
    approx_subproblems: bool,
    learning: bool,
}

/// The bounds found by the solver, or `None` if it panicked.
fn solve_bounds(instance: &Instance, branching: Branching, mode: Mode) -> Option<(f64, f64)> {
    let config = SearchConfig::default()
        .with_branching(branching)
        .with_epsilon(mode.epsilon)
        .with_lds(mode.lds)
        .with_approximate_subproblems(mode.approx_subproblems)
        .with_clause_learning(mode.learning);
    catch_unwind(AssertUnwindSafe(|| {
        let (problem, labels) = instance.problem();
        let solution = search::solve(&problem, &labels, &config).unwrap();
        (solution.lower_bound(), solution.upper_bound())
    }))
    .ok()
}

/// Checks the bounds of `instance` in `mode`, and with clause learning
fn assert_bounds(instance: &Instance, branching: Branching, mode: Mode, context: &str) {
    assert_bounds_with(instance, branching, mode, context);
    if !mode.learning {
        let learning = Mode {
            learning: true,
            ..mode
        };
        assert_bounds_with(instance, branching, learning, context);
    }
}

fn assert_bounds_with(instance: &Instance, branching: Branching, mode: Mode, context: &str) {
    let p = instance.brute_force();
    let bounds = solve_bounds(instance, branching, mode);
    let ok = bounds.is_some_and(|(lb, ub)| {
        let factor = (1.0 + mode.epsilon).powi(2);
        lb <= p + TOLERANCE && p <= ub + TOLERANCE && ub <= lb * factor + TOLERANCE
    });
    assert!(
        ok,
        "{context}, branching {branching:?}, {mode:?}: bounds {bounds:?}, probability {p}\n{}",
        instance.to_dimacs()
    );
}

fn check_bounds(branching: Branching, mode: Mode) {
    for seed in 0..300 {
        let (instance, _) = Instance::random_query(seed);
        assert_bounds(&instance, branching, mode, &format!("seed {seed}"));
    }
}

macro_rules! bounds_tests {
    ($($name:ident: $epsilon:expr, $lds:expr, $approx:expr, $learning:expr $(, $ignore:literal)?;)*) => {
        $(
            #[test]
            $(#[ignore = $ignore])?
            fn $name() {
                let mode = Mode {
                    epsilon: $epsilon,
                    lds: $lds,
                    approx_subproblems: $approx,
                    learning: $learning,
                };
                check_bounds(Branching::MinInDegree, mode);
            }
        )*
    };
}

bounds_tests! {
    bounds_are_exact_without_epsilon: 0.0, false, false, false;
    bounds_contain_the_probability_with_small_epsilon: 0.1, false, false, false;
    bounds_contain_the_probability_with_large_epsilon: 1.0, false, false, false;
    lds_bounds_contain_the_probability: 0.1, true, false, false;
    approximated_subproblems_keep_the_guarantee: 0.1, false, true, false;
}

#[test]
fn the_estimate_is_within_a_factor_of_the_probability() {
    // The statement of the guarantee, as the paper writes it.
    for seed in 0..300 {
        let (instance, p) = Instance::random_query(seed);
        for epsilon in [0.05, 0.3, 1.0] {
            let mode = Mode {
                epsilon,
                lds: false,
                approx_subproblems: false,
                learning: false,
            };
            let (lb, ub) = solve_bounds(&instance, Branching::MinInDegree, mode).unwrap();
            let estimate = (lb * ub).sqrt();
            assert!(
                p / (1.0 + epsilon) - TOLERANCE <= estimate
                    && estimate <= p * (1.0 + epsilon) + TOLERANCE,
                "seed {seed}, epsilon {epsilon}: estimate {estimate}, probability {p}"
            );
        }
    }
}

/// Several independent query-style instances side by side, so that the search splits the problem
/// in components. The probability is the product of the probabilities of the blocks.
fn independent_blocks(seed: u64, blocks: usize) -> Instance {
    let parts: Vec<Instance> = (0..blocks)
        .map(|b| Instance::random_query(seed * 7 + b as u64).0)
        .collect();
    let total_prob: usize = parts
        .iter()
        .map(|p| p.distributions.iter().map(|d| d.len()).sum::<usize>())
        .sum();
    let mut distributions = vec![];
    let mut clauses = vec![];
    let (mut prob_offset, mut existential_offset) = (0, 0);
    for part in parts.iter() {
        let n_prob = part.n_vars() - part.n_existential;
        for clause in part.clauses.iter() {
            clauses.push(
                clause
                    .iter()
                    .map(|&l| {
                        let v = l.unsigned_abs();
                        let new = if v <= n_prob {
                            v + prob_offset
                        } else {
                            total_prob + existential_offset + (v - n_prob)
                        };
                        if l > 0 { new as isize } else { -(new as isize) }
                    })
                    .collect(),
            );
        }
        distributions.extend(part.distributions.iter().cloned());
        prob_offset += n_prob;
        existential_offset += part.n_existential;
    }
    Instance {
        distributions,
        n_existential: existential_offset,
        clauses,
    }
}

fn check_independent_blocks(mode: Mode) {
    for seed in 0..200 {
        let instance = independent_blocks(seed, 3);
        assert_bounds(
            &instance,
            Branching::MinInDegree,
            mode,
            &format!("blocks {seed}"),
        );
    }
}

#[test]
fn bounds_hold_when_the_problem_splits_in_components() {
    let mode = Mode {
        epsilon: 0.3,
        lds: false,
        approx_subproblems: false,
        learning: false,
    };
    check_independent_blocks(mode);
}

#[test]
fn approximated_subproblems_keep_the_guarantee_across_components() {
    // The sub-problems of k components must each be solved with an epsilon such that the product
    // of the bounds is within (1 + epsilon)^2 at the root, i.e. (1 + epsilon)^(1/k) - 1. The
    // solver used epsilon^(1/k), which is larger below 1: 31 of 200 instances gave bounds wider
    // than the guarantee.
    for epsilon in [0.3, 1.0] {
        let mode = Mode {
            epsilon,
            lds: false,
            approx_subproblems: true,
            learning: false,
        };
        check_independent_blocks(mode);
    }
}

// Reproducers. Each one is the smallest instance found for a defect of the solver that is parked
// (see the task notes of the Schlandals v1 release plan). They state what the solver must do, so
// they are ignored until the defect is fixed; run them with `cargo test -- --ignored`.

fn instance(
    distributions: Vec<Vec<f64>>,
    n_existential: usize,
    clauses: Vec<Vec<isize>>,
) -> Instance {
    Instance {
        distributions,
        n_existential,
        clauses,
    }
}

#[test]
fn a_distribution_with_three_values_solved_by_propagation() {
    // 4 <- 1 and not 4: only the first value of the distribution is excluded, the answer is 0.6.
    // Search returned the bounds [1.0, 0.6] (no clause is left after preprocessing, and the lower
    // bound ignored the mass of the distribution), compile returned 0.
    let i = instance(vec![vec![0.4, 0.3, 0.3]], 1, vec![vec![4, -1], vec![-4]]);
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
fn compiling_a_formula_without_constraint() {
    // The only clause is the fact `3`: every choice satisfies the formula, the answer is 1.
    // Search gave 1, compile 0: the root of the circuit was a product without input, which was
    // evaluated to 0.
    let i = instance(vec![vec![0.5, 0.5]], 1, vec![vec![3]]);
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
fn an_unsatisfiable_formula_has_probability_zero() {
    // Compile panicked: it reduced the problem after preprocessing had found a conflict.
    let i = instance(vec![vec![0.5, 0.5]], 1, vec![vec![3], vec![-3]]);
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
fn a_negative_clause_with_two_literals() {
    // 8 <- 2, 9 <- 3, and 8 and 9 must not both hold: 1 - 0.5 * 0.6 = 0.7.
    // Search gave 1 and compile 0: preprocessing did not see that the clause without head can be
    // falsified, and removed every clause.
    let i = instance(
        vec![vec![0.5, 0.5], vec![0.6, 0.4], vec![0.4, 0.6]],
        3,
        vec![vec![8, -2], vec![9, -3], vec![-8, -9]],
    );
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
fn a_negative_unit_clause_on_a_probabilistic_variable() {
    // Variable 1 must be false: probability 0.5. Panicked before the search state was split from
    // the problem.
    let i = instance(vec![vec![0.5, 0.5]], 1, vec![vec![-1]]);
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
}

#[test]
fn a_chain_of_implications_does_not_panic() {
    // Panicked with an index out of bounds in `core/clause.rs` while clause learning was in the
    // solver. The answer is 0.6 * 0.4 = 0.24.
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
fn every_heuristic_finds_a_distribution_to_branch_on() {
    // MinDomain (named DLCS then, and since removed) only accepted a distribution whose score is
    // strictly below the number of clauses and `unwrap`ped the result, so it panicked when none
    // qualified.
    let i = instance(
        vec![vec![0.4, 0.6], vec![0.4, 0.6]],
        3,
        vec![vec![5, -1, -4], vec![-5]],
    );
    for branching in ALL_BRANCHINGS {
        assert_exact(&i, branching, false, "reproducer");
        assert_exact(&i, branching, true, "reproducer");
    }
}

#[test]
fn compilation_does_not_panic() {
    // Panicked with an index out of bounds in `ac/ac.rs`: the circuit named the values forced by
    // preprocessing with the indexes of the problem before its reduction. The answer is 0.3.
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

#[test]
fn lds_does_not_panic() {
    // Seed 28 of the random instances. Panicked with an index out of bounds in
    // `Propagator::propagate` under LDS while clause learning was in the solver. The answer is 0.4.
    let i = instance(
        vec![vec![0.4, 0.6], vec![0.6, 0.4]],
        3,
        vec![
            vec![6, -5, -7],
            vec![7, -1, -3],
            vec![6, -2, -3, -4],
            vec![6, -2, -3],
            vec![5, -7],
            vec![5, -6, -2],
            vec![-6],
        ],
    );
    let mode = Mode {
        epsilon: 0.1,
        lds: true,
        approx_subproblems: false,
        learning: false,
    };
    assert_bounds(&i, Branching::MinInDegree, mode, "reproducer");
}

#[test]
fn independent_components_do_not_panic() {
    // Two independent query instances (the answer is the product of their probabilities).
    // Panicked with an index out of bounds in `core/clause.rs` while clause learning was in the
    // solver, whatever the epsilon.
    let i = instance(
        vec![
            vec![0.2, 0.8],
            vec![0.9, 0.1],
            vec![0.3, 0.7],
            vec![0.8, 0.2],
            vec![0.1, 0.9],
            vec![0.1, 0.9],
        ],
        8,
        vec![
            vec![14, -5],
            vec![13, -7, -15, -3],
            vec![14, -1, -15],
            vec![14, -8, -13],
            vec![15, -4, -8],
            vec![15, -8, -6],
            vec![14, -2, -15],
            vec![-14],
            vec![20, -12, -11],
            vec![17, -18],
            vec![18, -12],
            vec![17, -9, -19],
            vec![20, -11],
            vec![17, -16, -10, -18],
            vec![17, -11],
            vec![18, -10, -16],
            vec![-20],
        ],
    );
    assert_exact(&i, Branching::MinInDegree, false, "reproducer");
}

const ALL_BRANCHINGS: [Branching; 3] = [
    Branching::MinInDegree,
    Branching::MinOutDegree,
    Branching::BeamFrontier,
];

#[test]
fn a_distribution_left_in_no_clause_keeps_its_remaining_mass() {
    // Reduced from the `child_10` network. The formula is falsified only by 2, 13, 16, 5 and 7
    // together, of mass 0.9 * 0.05102041 * 0.72 * 0.5 * 0.1, so the answer is 0.998346938716.
    // When a branch left a distribution in no clause after some of its values were set to false,
    // the search counted it with mass 1 instead of the mass of its remaining values: MinDomain (a
    // heuristic since removed) gave the bounds [1, 0.99835].
    let i = instance(
        vec![
            vec![0.1, 0.9],
            vec![0.45, 0.05, 0.5],
            vec![0.9, 0.1],
            vec![
                0.03061224, 0.33673469, 0.29591837, 0.23469388, 0.05102041, 0.05102041,
            ],
            vec![0.03, 0.25, 0.72],
        ],
        5,
        vec![
            vec![-2, 17],
            vec![-21, -5, 18],
            vec![-18, -7, 19],
            vec![-17, -13, 20],
            vec![-20, -16, 21],
            vec![-19],
        ],
    );
    for branching in ALL_BRANCHINGS {
        assert_exact(&i, branching, false, "reproducer");
    }
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
fn sub_problems_that_differ_by_a_value_in_no_clause_are_not_confused_in_the_cache() {
    // Reduced from the `child_1` network; the answer is 0.979160203875. Two sub-problems with
    // the same clauses, one of whose distributions had a value set to false that is in none of
    // them, had the same cache key, so the bounds of one were used for the other: MinOutDegree
    // gave the bounds [0.97863, 0.97916].
    let i = instance(
        vec![
            vec![0.1, 0.9],
            vec![0.9, 0.1],
            vec![0.2, 0.3, 0.25, 0.15, 0.05, 0.05],
            vec![
                0.03061224, 0.33673469, 0.29591837, 0.23469388, 0.05102041, 0.05102041,
            ],
            vec![0.1, 0.9],
            vec![0.05, 0.95],
        ],
        7,
        vec![
            vec![-1, 21],
            vec![-2, 22],
            vec![-27, -4, 23],
            vec![-21, -7, 24],
            vec![-21, -8, 25],
            vec![-22, -14, 25],
            vec![-22, -15, 26],
            vec![-24, -17, 27],
            vec![-25, -18, 27],
            vec![-26, -19, 27],
            vec![-23],
        ],
    );
    for branching in ALL_BRANCHINGS {
        assert_exact(&i, branching, false, "reproducer");
    }
    assert_exact(&i, Branching::MinInDegree, true, "reproducer");
}

#[test]
fn sub_problems_whose_clauses_lost_an_unwatched_literal_are_not_confused_in_the_cache() {
    // A clause was marked modified only when one of its two watched variables was fixed, and the
    // cache keys hold only the modified clauses: a clause that lost an unwatched literal was left
    // out of its key, and two different sub-problems got the same key. With LDS, which explores
    // the same sub-problems several times, the answer 0.9905462184873959 became 1.
    let i = instance(
        vec![
            vec![0.7142857142857143, 0.2857142857142857],
            vec![0.5294117647058824, 0.47058823529411764],
            vec![0.375, 0.5, 0.125],
            vec![0.5, 0.07142857142857142, 0.42857142857142855],
            vec![0.875, 0.125],
            vec![0.2857142857142857, 0.7142857142857143],
            vec![0.375, 0.625],
            vec![0.5625, 0.125, 0.3125],
        ],
        9,
        vec![
            vec![25, -10],
            vec![20, -13],
            vec![23, -15, -4],
            vec![-20, -25, -27],
            vec![-25, -7, -23],
        ],
    );
    assert!((i.brute_force() - 0.9905462184873959).abs() < 1e-12);
    for branching in ALL_BRANCHINGS {
        for epsilon in [0.0, 0.1] {
            let mode = Mode {
                epsilon,
                lds: true,
                approx_subproblems: false,
                learning: false,
            };
            assert_bounds(&i, branching, mode, "reproducer");
        }
        assert_exact(&i, branching, false, "reproducer");
        assert_exact(&i, branching, true, "reproducer");
    }
}

#[test]
fn preprocessing_counts_the_mass_of_a_distribution_it_leaves_in_no_clause() {
    // Not 1, 8 <- 4, 6 and not 8: preprocessing sets 1 to false and leaves the first
    // distribution in no clause, with the mass 0.6 of its two other values. The answer is
    // 0.6 * (1 - 0.5 * 0.3) = 0.51; the search gave the bounds [0.85, 0.45].
    let i = instance(
        vec![vec![0.4, 0.3, 0.3], vec![0.5, 0.5], vec![0.3, 0.7]],
        1,
        vec![vec![-1], vec![8, -4, -6], vec![-8]],
    );
    for branching in ALL_BRANCHINGS {
        assert_exact(&i, branching, false, "reproducer");
        assert_exact(&i, branching, true, "reproducer");
    }
}

#[test]
fn a_sub_component_left_unexplored_counts_its_mass_in_the_upper_bound() {
    // Distributions A = {1, 2}, B = {3, 4}, C = {5, 6}, D = {7, 8}, each of mass 3; 9 <- 1, 3,
    // 10 <- 9, not (9 and 10), 11 <- 5, not (7 and 11). The formula holds iff not (1 and 3) and
    // not (5 and 7): its count is (9 - 1.2 * 1.8) * (9 - 2.4 * 2.1) = 27.0864. With LDS, the
    // first iteration explores only the first value of each distribution: after 1, the
    // sub-problem of B has the lower bound 0 (3 fails), and the search skipped its sibling, the
    // sub-problem of C and D, counting it with mass 1 instead of 9 in the upper bound: the
    // bounds were [21.384, 22.824].
    let i = instance(
        vec![
            vec![1.2, 1.8],
            vec![1.8, 1.2],
            vec![2.4, 0.6],
            vec![2.1, 0.9],
        ],
        3,
        vec![
            vec![9, -1, -3],
            vec![10, -9],
            vec![-9, -10],
            vec![11, -5],
            vec![-7, -11],
        ],
    );
    assert!((i.brute_force() - 27.0864).abs() < 1e-9);
    for epsilon in [1.0, 1e6] {
        let mode = Mode {
            epsilon,
            lds: true,
            approx_subproblems: false,
            learning: false,
        };
        assert_bounds(&i, Branching::MinInDegree, mode, "reproducer");
    }
}

#[test]
fn lds_bounds_contain_the_count_for_any_mass() {
    // As `lds_bounds_contain_the_probability`, with every weight multiplied by 3 and an epsilon
    // large enough that the search stops after few iterations.
    for seed in 0..300 {
        for blocks in [1, 3] {
            let mut instance = if blocks == 1 {
                Instance::random_query(seed).0
            } else {
                independent_blocks(seed, blocks)
            };
            for weight in instance.distributions.iter_mut().flatten() {
                *weight *= 3.0;
            }
            for epsilon in [1.0, 1e6] {
                let mode = Mode {
                    epsilon,
                    lds: true,
                    approx_subproblems: false,
                    learning: false,
                };
                let context = format!("seed {seed}, {blocks} blocks");
                assert_bounds(&instance, Branching::MinInDegree, mode, &context);
            }
        }
    }
}

#[test]
fn partial_compilations_bound_the_count_and_its_gradient() {
    // For random queries and blocks of queries, with weights of sum 1 and of sum 3, compiled with
    // limited discrepancy search, approximated sub-problems, an epsilon alone or a time limit
    // of 0:
    // - the lower circuit is at most the count and the upper one at least, for the compiled
    //   weights and for others;
    // - the derivative of the count in each weight, the weight of the models that choose the
    //   value divided by the weight, is between the derivatives of the two circuits;
    // - the circuits are within the bounds of the search with the same settings (they are equal
    //   or tighter: a sub-problem explored again later in the iteration, with a larger
    //   discrepancy, has its last exploration in the circuit).
    let configs: [(&str, Mode, u64); 5] = [
        (
            "first LDS iteration",
            Mode {
                epsilon: 1e6,
                lds: true,
                approx_subproblems: false,
                learning: false,
            },
            u64::MAX,
        ),
        (
            "LDS",
            Mode {
                epsilon: 0.5,
                lds: true,
                approx_subproblems: false,
                learning: false,
            },
            u64::MAX,
        ),
        (
            "approximated sub-problems",
            Mode {
                epsilon: 0.3,
                lds: false,
                approx_subproblems: true,
                learning: false,
            },
            u64::MAX,
        ),
        (
            "time limit",
            Mode {
                epsilon: 0.0,
                lds: false,
                approx_subproblems: false,
                learning: false,
            },
            0,
        ),
        (
            "epsilon alone",
            Mode {
                epsilon: 1.0,
                lds: false,
                approx_subproblems: false,
                learning: false,
            },
            u64::MAX,
        ),
    ];
    let mut bounded = 0;
    for seed in 0..150 {
        for blocks in [1, 3] {
            for scale in [1.0, 3.0] {
                let mut instance = if blocks == 1 {
                    Instance::random_query(seed).0
                } else {
                    independent_blocks(seed, blocks)
                };
                for weight in instance.distributions.iter_mut().flatten() {
                    *weight *= scale;
                }
                let (count, by_value) = instance.brute_force_marginals();
                // Other weights, and the count for them
                let mut rng = Rng::new(seed + 17);
                let other = Instance {
                    distributions: instance
                        .distributions
                        .iter()
                        .map(|d| d.iter().map(|_| rng.range(1, 20) as f64 / 10.0).collect())
                        .collect(),
                    n_existential: instance.n_existential,
                    clauses: instance.clauses.clone(),
                };
                let other_count = other.brute_force();
                let (problem, labels) = instance.problem();
                let with_learning = configs.into_iter().flat_map(|(name, mode, time_limit)| {
                    let learning = Mode {
                        learning: true,
                        ..mode
                    };
                    [(name, mode, time_limit), (name, learning, time_limit)]
                });
                for (name, mode, time_limit) in with_learning {
                    let context = format!(
                        "seed {seed}, {blocks} blocks, scale {scale}, {name}, learning {}",
                        mode.learning
                    );
                    let config = CompilationConfig::default()
                        .with_epsilon(mode.epsilon)
                        .with_lds(mode.lds)
                        .with_approximate_subproblems(mode.approx_subproblems)
                        .with_clause_learning(mode.learning)
                        .with_time_limit(time_limit);
                    let compilation = compilation::compile(&problem, &labels, &config).unwrap();
                    if matches!(compilation, Compilation::Bounds { .. }) {
                        bounded += 1;
                    }
                    let (lower, upper) = (compilation.lower(), compilation.upper());
                    let tolerance = TOLERANCE * count.max(1.0);
                    assert!(
                        value(lower) <= count + tolerance && count <= value(upper) + tolerance,
                        "{context}: [{}, {}], count {count}",
                        value(lower),
                        value(upper)
                    );
                    let search = SearchConfig::default()
                        .with_epsilon(mode.epsilon)
                        .with_lds(mode.lds)
                        .with_approximate_subproblems(mode.approx_subproblems)
                        .with_clause_learning(mode.learning)
                        .with_time_limit(time_limit);
                    let solution = search::solve(&problem, &labels, &search).unwrap();
                    assert!(
                        solution.lower_bound() <= value(lower) + tolerance
                            && value(upper) <= solution.upper_bound() + tolerance,
                        "{context}: circuits [{}, {}], search [{}, {}]",
                        value(lower),
                        value(upper),
                        solution.lower_bound(),
                        solution.upper_bound()
                    );
                    let (l, u) = (
                        at(lower, &problem, &other.distributions),
                        at(upper, &problem, &other.distributions),
                    );
                    assert!(
                        l <= other_count + TOLERANCE * other_count.max(1.0)
                            && other_count <= u + TOLERANCE * other_count.max(1.0),
                        "{context}, other weights: [{l}, {u}], count {other_count}"
                    );
                    let (_, gl) = derivatives(lower, &problem, &instance.distributions);
                    let (_, gu) = derivatives(upper, &problem, &instance.distributions);
                    for (d, weights) in instance.distributions.iter().enumerate() {
                        for (v, w) in weights.iter().enumerate() {
                            let derivative = by_value[d][v] / w;
                            assert!(
                                gl[d][v] <= derivative + tolerance
                                    && derivative <= gu[d][v] + tolerance,
                                "{context}, value {v} of {d}: {} {derivative} {}",
                                gl[d][v],
                                gu[d][v]
                            );
                        }
                    }
                }
            }
        }
    }
    // Most compilations are stopped before the end
    assert!(bounded > 1000, "{bounded} compilations with bounds");
}

#[test]
fn an_epsilon_alone_stops_the_search_once_the_global_bounds_are_close() {
    // The formula holds iff not (2 and 4) and not (3 and 5): its probability is
    // 1 - 0.05 * 0.5 - 0.05 * 0.5 = 0.95. After the value 1 of the first distribution, of weight
    // 0.9 and a model with any value of the second one, the bounds are [0.9, 1], within
    // (1 + 0.1)^2: the search stops there, and goes on to the end with epsilon 0.01.
    let i = instance(
        vec![vec![0.9, 0.05, 0.05], vec![0.5, 0.5]],
        2,
        vec![vec![6, -2, -4], vec![-6], vec![7, -3, -5], vec![-7]],
    );
    let mode = |epsilon| Mode {
        epsilon,
        lds: false,
        approx_subproblems: false,
        learning: false,
    };
    let bounds = solve_bounds(&i, Branching::MinInDegree, mode(0.1)).unwrap();
    assert!(
        (bounds.0 - 0.9).abs() < 1e-9 && (bounds.1 - 1.0).abs() < 1e-9,
        "{bounds:?}"
    );
    let bounds = solve_bounds(&i, Branching::MinInDegree, mode(0.01)).unwrap();
    assert!(
        (bounds.0 - 0.95).abs() < 1e-9 && (bounds.1 - 0.95).abs() < 1e-9,
        "{bounds:?}"
    );
}

#[test]
fn the_global_bounds_keep_the_guarantee_and_stop_early() {
    // Random queries, alone and in blocks of 2 to 4, with an epsilon alone and with approximated
    // sub-problems: the bounds always meet the guarantee (a stop on global bounds computed too
    // tight would break it), and most runs with a large epsilon stop before the end.
    let mut stopped = 0;
    for seed in 0..300 {
        for blocks in 1..=4 {
            let instance = if blocks == 1 {
                Instance::random_query(seed).0
            } else {
                independent_blocks(seed, blocks)
            };
            for epsilon in [0.05, 0.3, 1.0, 3.0] {
                for approx_subproblems in [false, true] {
                    let mode = Mode {
                        epsilon,
                        lds: false,
                        approx_subproblems,
                        learning: false,
                    };
                    let context = format!("seed {seed}, {blocks} blocks");
                    assert_bounds(&instance, Branching::MinInDegree, mode, &context);
                    let (lb, ub) = solve_bounds(&instance, Branching::MinInDegree, mode).unwrap();
                    if epsilon == 1.0 && !approx_subproblems && ub > lb + TOLERANCE {
                        stopped += 1;
                    }
                }
            }
        }
    }
    assert!(
        stopped > 600,
        "{stopped} of 1200 runs with epsilon 1 stopped early"
    );
}

#[test]
fn a_sub_problem_in_the_cache_is_explored_again_for_a_smaller_epsilon() {
    // The formula holds iff not 1, not (3 and 5) and not (7 and 9): its probability is
    // 0.8 * (1 - 0.2 * 0.6) * (1 - 0.4 * 0.6) = 0.53504. With epsilon 0.3, the sub-problem of 7
    // and 9 is first explored alone, with epsilon 0.3, and stops at [0.6, 1]; in another branch
    // it is one of two components and needs epsilon 1.3^(1/2) - 1 = 0.14, but the cache gave it
    // back unchanged, and the bounds were [0.4224, 0.72], of ratio 1.705 > 1.3^2.
    let i = instance(
        vec![
            vec![0.2, 0.8],
            vec![0.6, 0.4],
            vec![0.2, 0.8],
            vec![0.6, 0.4],
            vec![0.4, 0.6],
            vec![0.1, 0.9],
        ],
        8,
        vec![
            vec![-5, -3],
            vec![-15, -6],
            vec![15, -1],
            vec![-1, -15],
            vec![-13],
            vec![19, -9],
            vec![-19, -7],
            vec![-20],
        ],
    );
    assert!((i.brute_force() - 0.53504).abs() < 1e-9);
    let mode = Mode {
        epsilon: 0.3,
        lds: false,
        approx_subproblems: true,
        learning: false,
    };
    assert_bounds(&i, Branching::MinInDegree, mode, "reproducer");
}

#[test]
fn approximated_subproblems_keep_the_guarantee_for_many_components_and_epsilons() {
    // Random queries, alone and in blocks of 2 to 4, for small and large epsilons
    for seed in 0..500 {
        for blocks in 1..=4 {
            let instance = if blocks == 1 {
                Instance::random_query(seed).0
            } else {
                independent_blocks(seed, blocks)
            };
            for epsilon in [0.05, 0.3, 1.0, 3.0] {
                let mode = Mode {
                    epsilon,
                    lds: false,
                    approx_subproblems: true,
                    learning: false,
                };
                let context = format!("seed {seed}, {blocks} blocks");
                assert_bounds(&instance, Branching::MinInDegree, mode, &context);
            }
        }
    }
}

#[test]
fn the_shares_of_the_queries_are_the_shares_of_the_models() {
    // For random queries and random weights given as logarithms (not normalised, as a network
    // may give them), the log-value of a query is the log of its count, and the share of a
    // value, d ln f / d ln p, is the weight of the models that choose it over the weight of all
    // the models: both by enumeration
    let mut rng = Rng::new(42);
    let instances = (0..100)
        .map(|seed| Instance::random_query(seed).0)
        .collect::<Vec<Instance>>();
    let (problems, labels): (Vec<_>, Vec<_>) = instances.iter().map(Instance::problem).unzip();
    let queries = Queries::compile(&problems, &labels, &CompilationConfig::default()).unwrap();
    let reweighted = instances
        .iter()
        .map(|instance| Instance {
            distributions: instance
                .distributions
                .iter()
                .map(|d| d.iter().map(|_| rng.range(1, 30) as f64 / 10.0).collect())
                .collect(),
            n_existential: instance.n_existential,
            clauses: instance.clauses.clone(),
        })
        .collect::<Vec<Instance>>();
    let log_weights = reweighted
        .iter()
        .map(|i| {
            i.distributions
                .iter()
                .map(|d| d.iter().map(|w| w.ln()).collect())
                .collect()
        })
        .collect::<Vec<Vec<Vec<f64>>>>();
    let evaluations = queries.forward(&log_weights).unwrap();
    for (q, (instance, evaluation)) in reweighted.iter().zip(evaluations).enumerate() {
        let (count, by_value) = instance.brute_force_marginals();
        assert!(
            (count.ln() - evaluation.lower.log_value).abs() < 1e-9,
            "query {q}: {count} {}",
            evaluation.lower.log_value
        );
        for (d, values) in by_value.iter().enumerate() {
            for (v, weight) in values.iter().enumerate() {
                let share = evaluation.lower.shares[d][v];
                assert!(
                    (weight / count - share).abs() < 1e-9,
                    "query {q}, value {v} of {d}: {} {share}",
                    weight / count
                );
            }
        }
    }
}

#[test]
fn the_circuit_gives_the_derivatives_and_the_mass_of_the_models_of_each_value() {
    // For random queries, a weight times the derivative of the circuit in it is the mass of the
    // models that choose the value, by enumeration, and the derivative matches central
    // differences of the value.
    for seed in 0..100 {
        let (instance, _) = Instance::random_query(seed);
        let (problem, labels) = instance.problem();
        let circuit =
            match compilation::compile(&problem, &labels, &CompilationConfig::default()).unwrap() {
                Compilation::Exact(circuit) => circuit,
                _ => unreachable!("an exact compilation"),
            };
        let weights = instance.distributions.clone();
        let (total, by_value) = instance.brute_force_marginals();
        let (value, gradient) = derivatives(&circuit, &problem, &weights);
        assert!((value - total).abs() < 1e-9, "seed {seed}");
        let h = 1e-6;
        for d in 0..weights.len() {
            for v in 0..weights[d].len() {
                let mass = weights[d][v] * gradient[d][v];
                assert!(
                    (mass - by_value[d][v]).abs() < 1e-9,
                    "seed {seed}, value {v} of {d}: {mass} {}\n{}",
                    by_value[d][v],
                    instance.to_dimacs()
                );
                let mut above = weights.clone();
                above[d][v] += h;
                let mut below = weights.clone();
                below[d][v] -= h;
                let numeric =
                    (at(&circuit, &problem, &above) - at(&circuit, &problem, &below)) / (2.0 * h);
                assert!(
                    (numeric - gradient[d][v]).abs() < 1e-6,
                    "seed {seed}, value {v} of {d}: {numeric} {}",
                    gradient[d][v]
                );
            }
        }
    }
}

// Other semirings. The search counts in the semiring of its labels: the weight of the most
// probable model with `MaxLogProbability`, whether a model exists with `Boolean`. The oracles are
// the same enumeration, with max and "or" in place of the sum.

/// The bounds found by the search in the semiring `S`, the weights of `instance` made labels
fn solve_in<S: FromWeight + OrderedSemiring>(instance: &Instance, mode: Mode) -> (S, S) {
    let (problem, _) = instance.problem();
    let labels = Labels::<S>::from_weights(&problem, &instance.distributions).unwrap();
    let config = SearchConfig::default()
        .with_epsilon(mode.epsilon)
        .with_lds(mode.lds)
        .with_approximate_subproblems(mode.approx_subproblems)
        .with_clause_learning(mode.learning);
    let solution = search::solve(&problem, &labels, &config).unwrap();
    (solution.lower().clone(), solution.upper().clone())
}

/// The modes of the search the other semirings are checked with
const MODES: [Mode; 10] = [
    Mode {
        epsilon: 0.0,
        lds: false,
        approx_subproblems: false,
        learning: false,
    },
    Mode {
        epsilon: 0.1,
        lds: false,
        approx_subproblems: false,
        learning: false,
    },
    Mode {
        epsilon: 1.0,
        lds: false,
        approx_subproblems: false,
        learning: false,
    },
    Mode {
        epsilon: 0.1,
        lds: true,
        approx_subproblems: false,
        learning: false,
    },
    Mode {
        epsilon: 0.1,
        lds: false,
        approx_subproblems: true,
        learning: false,
    },
    Mode {
        epsilon: 0.0,
        lds: false,
        approx_subproblems: false,
        learning: true,
    },
    Mode {
        epsilon: 0.1,
        lds: false,
        approx_subproblems: false,
        learning: true,
    },
    Mode {
        epsilon: 1.0,
        lds: false,
        approx_subproblems: false,
        learning: true,
    },
    Mode {
        epsilon: 0.1,
        lds: true,
        approx_subproblems: false,
        learning: true,
    },
    Mode {
        epsilon: 0.1,
        lds: false,
        approx_subproblems: true,
        learning: true,
    },
];

/// The random queries, and the same with the first value of each distribution impossible
fn queries_and_variants() -> Vec<(String, Instance)> {
    (0..300)
        .flat_map(|seed| {
            let (instance, _) = Instance::random_query(seed);
            let variant = instance.without_first_values();
            [
                (format!("seed {seed}"), instance),
                (format!("seed {seed} without first values"), variant),
            ]
        })
        .collect()
}

#[test]
fn the_max_semiring_bounds_the_weight_of_the_most_probable_model() {
    for (context, instance) in queries_and_variants() {
        let best = instance.brute_force_max();
        for mode in MODES {
            let (lower, upper) = solve_in::<MaxLogProbability>(&instance, mode);
            let (lb, ub) = (lower.ln().exp(), upper.ln().exp());
            let factor = (1.0 + mode.epsilon).powi(2);
            assert!(
                lb <= best + TOLERANCE && best <= ub + TOLERANCE && ub <= lb * factor + TOLERANCE,
                "{context}, {mode:?}: bounds [{lb}, {ub}], most probable model {best}\n{}",
                instance.to_dimacs()
            );
        }
    }
}

#[test]
fn the_boolean_semiring_finds_whether_a_model_exists() {
    let mut unsatisfiable = 0;
    for (context, instance) in queries_and_variants() {
        let exists = instance.brute_force_exists();
        unsatisfiable += usize::from(!exists);
        for mode in MODES {
            let (lower, upper) = solve_in::<Boolean>(&instance, mode);
            // The search stops only on equal bounds: `is_within` ignores the epsilon
            assert_eq!(
                (Boolean(exists), Boolean(exists)),
                (lower, upper),
                "{context}, {mode:?}\n{}",
                instance.to_dimacs()
            );
        }
    }
    // Both answers are checked
    assert!(
        unsatisfiable > 10,
        "{unsatisfiable} unsatisfiable instances"
    );
}

// Circuits in other semirings. A circuit compiled once counts in the semiring of the labels it is
// evaluated with, and `compile_exact` compiles in a semiring without an order.

/// For each value of each distribution, the weight of the most probable model that chooses it
fn brute_force_max_by_value(instance: &Instance) -> Vec<Vec<f64>> {
    let mut best: Vec<Vec<f64>> = instance
        .distributions
        .iter()
        .map(|d| vec![0.0; d.len()])
        .collect();
    instance.for_each_model(|choice, weight| {
        for (d, c) in choice.iter().enumerate() {
            best[d][*c] = best[d][*c].max(weight);
        }
    });
    best
}

#[test]
fn a_circuit_compiled_in_probabilities_counts_in_the_max_and_boolean_semirings() {
    for (context, instance) in queries_and_variants() {
        let (problem, labels) = instance.problem();
        let Compilation::Exact(circuit) =
            compilation::compile(&problem, &labels, &CompilationConfig::default()).unwrap()
        else {
            unreachable!("an exact compilation")
        };
        let max_labels =
            Labels::<MaxLogProbability>::from_weights(&problem, &instance.distributions).unwrap();
        let (best, outside) = circuit.outside(&max_labels).unwrap();
        let expected = instance.brute_force_max();
        assert!(
            (best.ln().exp() - expected).abs() < TOLERANCE,
            "{context}: {best:?} {expected}"
        );
        // A label times its outside value is the best model that chooses the value
        let by_value = brute_force_max_by_value(&instance);
        for (d, values) in by_value.iter().enumerate() {
            for (v, expected) in values.iter().enumerate() {
                let got = max_labels.get(d, v).mul(&outside[d][v]).ln().exp();
                assert!(
                    (got - expected).abs() < TOLERANCE,
                    "{context}, value {v} of {d}: {got} {expected}"
                );
            }
        }
        let boolean = Labels::<Boolean>::from_weights(&problem, &instance.distributions).unwrap();
        assert_eq!(
            Boolean(instance.brute_force_exists()),
            circuit.evaluate(&boolean).unwrap(),
            "{context}"
        );
    }
}

/// The number of models, a semiring with no order given to `compile_exact`
#[derive(Clone, Debug, PartialEq)]
struct Count(u64);

impl Semiring for Count {
    fn zero() -> Self {
        Count(0)
    }

    fn one() -> Self {
        Count(1)
    }

    fn add(&self, other: &Self) -> Self {
        Count(self.0 + other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        Count(self.0 * other.0)
    }
}

#[test]
fn an_exact_compilation_counts_in_a_semiring_without_order() {
    // Labels 1 for the values of weight above 0 and 0 for the others: the circuit counts the
    // models of positive weight, and a label times its outside value counts those that choose
    // the value
    for (context, instance) in queries_and_variants() {
        let (problem, _) = instance.problem();
        let ones = instance
            .distributions
            .iter()
            .map(|d| d.iter().map(|w| Count(u64::from(*w > 0.0))).collect())
            .collect();
        let labels = Labels::new(&problem, ones).unwrap();
        let circuit =
            compilation::compile_exact(&problem, &labels, &CompilationConfig::default()).unwrap();
        let mut total = 0;
        let mut by_value: Vec<Vec<u64>> = instance
            .distributions
            .iter()
            .map(|d| vec![0; d.len()])
            .collect();
        instance.for_each_model(|choice, weight| {
            if weight > 0.0 {
                total += 1;
                for (d, c) in choice.iter().enumerate() {
                    by_value[d][*c] += 1;
                }
            }
        });
        assert_eq!(&Count(total), circuit.value(), "{context}");
        let (count, outside) = circuit.outside(&labels).unwrap();
        assert_eq!(Count(total), count, "{context}");
        for (d, values) in by_value.iter().enumerate() {
            for (v, expected) in values.iter().enumerate() {
                assert_eq!(
                    Count(*expected),
                    labels.get(d, v).mul(&outside[d][v]),
                    "{context}, value {v} of {d}"
                );
            }
        }
    }
}

#[test]
fn an_exact_compilation_refuses_what_could_stop_it_early() {
    let (instance, _) = Instance::random_query(0);
    let (problem, _) = instance.problem();
    let labels = Labels::<Boolean>::from_weights(&problem, &instance.distributions).unwrap();
    for config in [
        CompilationConfig::default().with_epsilon(0.1),
        CompilationConfig::default().with_lds(true),
        CompilationConfig::default().with_approximate_subproblems(true),
    ] {
        assert!(matches!(
            compilation::compile_exact(&problem, &labels, &config),
            Err(schlandals::Error::InvalidArgument(_))
        ));
    }
    let stopped = CompilationConfig::default().with_time_limit(0);
    assert!(matches!(
        compilation::compile_exact(&problem, &labels, &stopped),
        Err(schlandals::Error::Incomplete(_))
    ));
}

// Best models. In a selective semiring, the circuit gives a model whose weight is its count: the
// most probable model with `MaxLogProbability`, some model with `Boolean`.

/// The weight of the model `model` of `instance`, checking that it is one
fn weight_of_model(instance: &Instance, model: &[usize], context: &str) -> f64 {
    assert_eq!(instance.distributions.len(), model.len(), "{context}");
    assert!(
        instance.is_model(model),
        "{context}: {model:?} is not a model\n{}",
        instance.to_dimacs()
    );
    instance.weight(model)
}

#[test]
fn the_most_probable_model_is_decoded_from_the_circuit() {
    for (context, instance) in queries_and_variants() {
        let (problem, _) = instance.problem();
        let labels =
            Labels::<MaxLogProbability>::from_weights(&problem, &instance.distributions).unwrap();
        let compilation =
            compilation::compile(&problem, &labels, &CompilationConfig::default()).unwrap();
        let Compilation::Exact(circuit) = &compilation else {
            unreachable!("an exact compilation")
        };
        let best = instance.brute_force_max();
        match compilation.best_model(&labels).unwrap() {
            None => assert_eq!(0.0, best, "{context}"),
            Some(model) => {
                let weight = weight_of_model(&instance, &model, &context);
                assert!(
                    (weight - best).abs() < TOLERANCE,
                    "{context}: {weight} {best}"
                );
                let value = circuit.value().ln().exp();
                assert!(
                    (weight - value).abs() < TOLERANCE,
                    "{context}: {weight} {value}"
                );
            }
        }
    }
}

#[test]
fn a_bounded_compilation_decodes_a_model_of_the_lower_bound() {
    let (mut decoded, mut bounded) = (0, 0);
    for (context, instance) in queries_and_variants() {
        let (problem, _) = instance.problem();
        let labels =
            Labels::<MaxLogProbability>::from_weights(&problem, &instance.distributions).unwrap();
        let best = instance.brute_force_max();
        for mode in MODES {
            let config = CompilationConfig::default()
                .with_epsilon(mode.epsilon)
                .with_lds(mode.lds)
                .with_approximate_subproblems(mode.approx_subproblems)
                .with_clause_learning(mode.learning);
            let compilation = compilation::compile(&problem, &labels, &config).unwrap();
            if matches!(compilation, Compilation::Bounds { .. }) {
                bounded += 1;
            }
            let (lower, upper) = (
                compilation.lower().value().ln().exp(),
                compilation.upper().value().ln().exp(),
            );
            let context = format!("{context}, {mode:?}");
            match compilation.best_model(&labels).unwrap() {
                None => assert_eq!(0.0, lower, "{context}"),
                Some(model) => {
                    decoded += 1;
                    let weight = weight_of_model(&instance, &model, &context);
                    assert!(
                        (weight - lower).abs() < TOLERANCE,
                        "{context}: {weight} {lower}"
                    );
                    // The best weight is at most the upper bound, so at most u / l times the
                    // weight of the model, and (1 + epsilon)^2 times when the bounds met it
                    assert!(best <= weight * upper / lower + TOLERANCE, "{context}");
                    let factor = (1.0 + mode.epsilon).powi(2);
                    if upper <= lower * factor {
                        assert!(best <= weight * factor + TOLERANCE, "{context}");
                    }
                }
            }
        }
    }
    assert!(decoded > 1000, "{decoded} models decoded");
    assert!(bounded > 100, "{bounded} bounded compilations");
}

#[test]
fn a_boolean_compilation_decodes_a_model_when_one_exists() {
    for (context, instance) in queries_and_variants() {
        let (problem, _) = instance.problem();
        let labels = Labels::<Boolean>::from_weights(&problem, &instance.distributions).unwrap();
        let circuit =
            compilation::compile_exact(&problem, &labels, &CompilationConfig::default()).unwrap();
        match circuit.best_model(&labels).unwrap() {
            None => assert!(!instance.brute_force_exists(), "{context}"),
            Some(model) => {
                let weight = weight_of_model(&instance, &model, &context);
                assert!(weight > 0.0, "{context}: {model:?} has an impossible value");
            }
        }
    }
}

#[test]
fn a_search_that_empties_its_cache_at_every_node_counts_exactly() {
    // A memory limit of 0 empties the cache (and the undo log of clause learning) before each
    // sub-problem: every count is found again, and the result does not change.
    for seed in 0..100 {
        let (instance, _) = Instance::random_query(seed);
        let expected = instance.brute_force();
        let (problem, labels) = instance.problem();
        for learning in [false, true] {
            let config = SearchConfig::default()
                .with_memory_limit(0)
                .with_clause_learning(learning);
            let got = search::solve(&problem, &labels, &config)
                .unwrap()
                .estimate();
            assert!(
                (got - expected).abs() < 1e-9,
                "seed {seed}, learning {learning}: got {got}, expected {expected}\n{}",
                instance.to_dimacs()
            );
        }
    }
}
