//! The examples of the documentation chapter "Adding a semiring" (`docs/extending/semiring.md`),
//! which includes the code between the `[docs:start name]` and `[docs:end name]` markers. They
//! are written as a crate that uses Schlandals would write them: only the public API.
//!
//! The two semirings are those the crate already has, the probability and the max-product, kept
//! as plain floats instead of logarithms so that the code is short: the point is how a semiring
//! is added, not a new one.

use schlandals::compilation::{self, Compilation, CompilationConfig};
use schlandals::error::Error;
use schlandals::modelling::{Labels, Problem, ProblemBuilder};
use schlandals::search::{self, SearchConfig};
use schlandals::semiring::{FromWeight, OrderedSemiring, Rounding, SelectiveSemiring, Semiring};
use std::sync::Arc;

// The probabilistic graph of the guide: (source, target, probability that the edge is present)
const EDGES: [(usize, usize, f64); 6] = [
    (0, 1, 0.4),
    (0, 2, 0.8),
    (1, 3, 0.5),
    (2, 3, 0.6),
    (2, 4, 0.7),
    (3, 4, 0.3),
];

/// The problem "node 0 does not reach node 4": each edge is a distribution (present, absent),
/// each node an existential variable
fn not_connected() -> Arc<Problem> {
    let mut builder = ProblemBuilder::new();
    let present: Vec<isize> = EDGES
        .iter()
        .map(|_| builder.add_distribution(2).unwrap().start)
        .collect();
    let node: Vec<isize> = builder.add_existential_variables(5).collect();
    for (&(u, v, _), &edge) in EDGES.iter().zip(&present) {
        builder.add_clause(vec![node[v], -node[u], -edge]).unwrap();
    }
    builder.add_clause(vec![node[0]]).unwrap();
    builder.add_clause(vec![-node[4]]).unwrap();
    Arc::new(builder.build())
}

/// The weights of the edges: (p, 1 - p)
fn weights() -> Vec<Vec<f64>> {
    EDGES.iter().map(|&(_, _, p)| vec![p, 1.0 - p]).collect()
}

/// Every subgraph in which node 0 does not reach node 4, with its probability
fn models() -> Vec<(Vec<bool>, f64)> {
    (0..1u32 << EDGES.len())
        .map(|mask| {
            (0..EDGES.len())
                .map(|e| mask >> e & 1 == 1)
                .collect::<Vec<_>>()
        })
        .filter(|kept| {
            let mut reached = [true, false, false, false, false];
            for _ in 0..EDGES.len() {
                for (&(u, v, _), &k) in EDGES.iter().zip(kept) {
                    reached[v] |= k && reached[u];
                }
            }
            !reached[4]
        })
        .map(|kept| {
            let w = EDGES
                .iter()
                .zip(&kept)
                .map(|(&(_, _, p), &k)| if k { p } else { 1.0 - p })
                .product();
            (kept, w)
        })
        .collect()
}

// [docs:start probability]
/// Probabilities: non-negative floats with + and ×.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Probability(f64);

impl Semiring for Probability {
    fn zero() -> Self {
        Probability(0.0)
    }

    fn one() -> Self {
        Probability(1.0)
    }

    fn add(&self, other: &Self) -> Self {
        Probability(self.0 + other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        Probability(self.0 * other.0)
    }
}
// [docs:end probability]

// [docs:start probability-ordered]
impl OrderedSemiring for Probability {
    fn leq(&self, other: &Self) -> bool {
        self.0 <= other.0
    }

    /// The float sum is the exact sum rounded to the nearest float, so the float below it is at
    /// most the exact sum (and 0 stays 0, so that an impossible branch stays impossible)
    fn add_down(&self, other: &Self) -> Self {
        Probability(down(self.0 + other.0))
    }

    fn add_up(&self, other: &Self) -> Self {
        Probability(up(self.0 + other.0))
    }

    fn mul_down(&self, other: &Self) -> Self {
        Probability(down(self.0 * other.0))
    }

    fn mul_up(&self, other: &Self) -> Self {
        Probability(up(self.0 * other.0))
    }

    /// u ≤ l (1 + ε)²: the geometric mean of the bounds is then within a factor 1 + ε
    fn is_within(&self, lower: &Self, epsilon: f64) -> bool {
        self.0 <= lower.0 * (1.0 + epsilon) * (1.0 + epsilon)
    }

    fn diagnostic_value(&self) -> Option<f64> {
        Some(self.0)
    }
}

/// The float below `x`, and 0 for 0
fn down(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x.next_down().max(0.0)
    }
}

/// The float above `x`, and 0 for 0
fn up(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.next_up() }
}
// [docs:end probability-ordered]

// [docs:start from-weight]
impl FromWeight for Probability {
    /// A weight is its own label: it is a float already, so no rounding is needed
    fn from_weight(weight: f64, _rounding: Rounding) -> schlandals::Result<Self> {
        if weight.is_finite() && weight >= 0.0 {
            Ok(Probability(weight))
        } else {
            Err(Error::InvalidArgument(format!(
                "a probability is finite and at least 0, got {weight}"
            )))
        }
    }
}
// [docs:end from-weight]

#[test]
fn the_probability_semiring_gives_the_probability() {
    // [docs:start probability-search]
    let problem = not_connected();
    let labels = Labels::<Probability>::from_weights(&problem, &weights()).unwrap();
    let solution = search::solve(&problem, &labels, &SearchConfig::default()).unwrap();
    // The bounds contain the probability that node 0 does not reach node 4
    let (lower, upper) = (solution.lower().0, solution.upper().0);
    // [docs:end probability-search]

    let expected: f64 = models().iter().map(|(_, w)| w).sum();
    assert!(
        lower <= expected && expected <= upper,
        "{lower} {expected} {upper}"
    );
    assert!((upper - lower) / expected < 1e-12);
    // With an epsilon, limited discrepancy search stops early, with bounds within it
    let config = SearchConfig::default().with_epsilon(0.1).with_lds(true);
    let approximate = search::solve(&problem, &labels, &config).unwrap();
    assert!(approximate.upper().is_within(approximate.lower(), 0.1));
    assert!(approximate.lower().0 <= expected && expected <= approximate.upper().0);
}

// [docs:start max]
/// The max-product semiring: non-negative floats with max and ×. Its count is the weight of the
/// most probable model.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MaxProduct(f64);

impl Semiring for MaxProduct {
    fn zero() -> Self {
        MaxProduct(0.0)
    }

    fn one() -> Self {
        MaxProduct(1.0)
    }

    fn add(&self, other: &Self) -> Self {
        MaxProduct(self.0.max(other.0))
    }

    fn mul(&self, other: &Self) -> Self {
        MaxProduct(self.0 * other.0)
    }
}

impl OrderedSemiring for MaxProduct {
    fn leq(&self, other: &Self) -> bool {
        self.0 <= other.0
    }

    /// The maximum is one of the two, exactly: no rounding
    fn add_down(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn add_up(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn mul_down(&self, other: &Self) -> Self {
        MaxProduct(down(self.0 * other.0))
    }

    fn mul_up(&self, other: &Self) -> Self {
        MaxProduct(up(self.0 * other.0))
    }

    fn is_within(&self, lower: &Self, epsilon: f64) -> bool {
        self.0 <= lower.0 * (1.0 + epsilon) * (1.0 + epsilon)
    }
}

/// max(a, b) is a or b: a circuit can then be decoded into a best model
impl SelectiveSemiring for MaxProduct {}

impl FromWeight for MaxProduct {
    fn from_weight(weight: f64, rounding: Rounding) -> schlandals::Result<Self> {
        Probability::from_weight(weight, rounding).map(|p| MaxProduct(p.0))
    }
}
// [docs:end max]

#[test]
fn the_max_product_semiring_gives_the_most_probable_model() {
    // [docs:start max-model]
    let problem = not_connected();
    let labels = Labels::<MaxProduct>::from_weights(&problem, &weights()).unwrap();
    // The weight of the most probable subgraph in which node 0 does not reach node 4
    let best = search::solve(&problem, &labels, &SearchConfig::default()).unwrap();
    // The subgraph itself, from the circuit: the value of each distribution (0 present, 1 absent)
    let Compilation::Exact(circuit) =
        compilation::compile(&problem, &labels, &CompilationConfig::default()).unwrap()
    else {
        unreachable!("an exact compilation")
    };
    let model = circuit.best_model(&labels).unwrap().unwrap();
    // [docs:end max-model]

    let (kept, weight) = models()
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(best.lower().0 <= weight && weight <= best.upper().0);
    let present: Vec<bool> = model.iter().map(|&value| value == 0).collect();
    assert_eq!(kept, present);
}

#[test]
fn the_laws_of_the_example_semirings_hold() {
    // [docs:start laws]
    let elements = [0.0, 1e-300, 0.25, 0.5, 1.0, 3.0].map(Probability);
    let same = |a: &Probability, b: &Probability| (a.0 - b.0).abs() <= 1e-12 * a.0.abs().max(1.0);
    for a in &elements {
        assert!(same(&a.add(&Probability::zero()), a));
        assert!(same(&a.mul(&Probability::one()), a));
        assert!(a.mul(&Probability::zero()).is_zero());
        for b in &elements {
            assert!(same(&a.add(b), &b.add(a)) && same(&a.mul(b), &b.mul(a)));
            // The order: a ≤ a ⊕ b, and the rounded operations around the exact one
            assert!(a.leq(&a.add_up(b)));
            assert!(a.add_down(b).leq(&a.add(b)) && a.add(b).leq(&a.add_up(b)));
            assert!(a.mul_down(b).leq(&a.mul(b)) && a.mul(b).leq(&a.mul_up(b)));
            for c in &elements {
                assert!(same(&a.add(&b.add(c)), &a.add(b).add(c)));
                assert!(same(&a.mul(&b.mul(c)), &a.mul(b).mul(c)));
                assert!(same(&a.mul(&b.add(c)), &a.mul(b).add(&a.mul(c))));
            }
        }
    }
    // [docs:end laws]
    let maxima = [0.0, 0.25, 0.5, 1.0, 3.0].map(MaxProduct);
    for a in &maxima {
        for b in &maxima {
            let sum = a.add(b);
            assert!(sum == *a || sum == *b, "max selects one of its arguments");
            assert!(a.leq(&sum));
            for c in &maxima {
                assert_eq!(a.mul(&b.add(c)), a.mul(b).add(&a.mul(c)));
            }
        }
    }
}
