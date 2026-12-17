//! Compiling a problem into arithmetic circuits.
//!
//! # Meaning
//!
//! [`compile`] searches the problem as [`crate::search::solve`] does, with the settings of a
//! [`CompilationConfig`], and records the search as [`ArithmeticCircuit`]s: their leaves are the
//! labels of the values, their other nodes sums ($\oplus$) and products ($\otimes$). A circuit
//! gives the count for any labels, of any semiring, and its outside values (the gradient, for
//! probabilities), each in time linear in its size (see [`crate::ac`]); the learning
//! ([`crate::learning`]) compiles its queries so. [`compile`] needs labels of an ordered semiring,
//! as the search; [`compile_exact`] compiles in any semiring, searching in
//! [`Boolean`].
//!
//! The result is a [`Compilation`]. When the search explores the whole problem, it is
//! [`Compilation::Exact`]: the circuit of the models. When the search is stopped before (by the
//! time limit, by an epsilon, by limited discrepancy search, or by approximated sub-problems), it is
//! [`Compilation::Bounds`]: a circuit that counts some of the models, and one that counts the
//! models and some of the non-models, so that for any non-negative weights
//! $$\ell(w) \le f(w) \le u(w),$$
//! with $f$ the weighted count of the models (Dierckx, Dubray and Nijssen, "Learning from Logical
//! Constraints with Lower- and Upper-Bound Arithmetic Circuits", IJCAI 2025). Statistics of the
//! run are written to the data log when one is enabled ([`crate::diagnostics`]).
//!
//! # The bounds, step by step
//!
//! **Notation.** A sub-problem $C$ of the search is a set of distributions, with their remaining
//! values, and the clauses over them; it branches on one of its distributions, $D$. For a
//! distribution $d$, $S_d$ is the sum of the weights of its remaining values. The mass of $C$,
//! the weight of all its assignments, models or not, is
//! $$M(C) = \prod_{d \in C} S_d = S_D \thinspace U, \qquad U = \prod_{d \in C,\thinspace d \ne D} S_d.$$
//! Setting a value $v$ of $D$ to true and propagating either fails (every assignment with $v$
//! falsifies the formula), or succeeds. It then gives $p_v$, the product of $w_v$, of the
//! weights of the values that propagation set to true, and of the sums $S_d$ of the
//! distributions it left in no clause; and the sub-components, sub-problems with no distribution
//! in common, whose counts multiply. The weights are not assumed to sum to 1.
//!
//! **Lower bound.** The search adds up the models it finds:
//! $$\mathrm{In}(C) = \sum_{v \text{ explored, propagation succeeds}} p_v
//!   \prod_{\text{sub}} \mathrm{In}(\text{sub}).$$
//! A term counts the models with $v$, the values that propagation forced, any value of the
//! distributions in no clause, and a model of each sub-component found below.
//!
//! **Upper bound.** The non-models found, $\mathrm{Out}(C)$, give the upper bound
//! $\mathrm{UB}(C) = M(C) - \mathrm{Out}(C)$. For an explored value $v$:
//!
//! 1. if propagation fails, all the assignments with $v$ are non-models: $w_v U$;
//! 2. if it succeeds, the non-models with $v$ are those that propagation excluded,
//!    $w_v \big(U - \prod_{d \ne D} A_d\big)$, with $A_d$ the sum of the weights of the values
//!    of $d$ left by propagation, and those that falsify a sub-component,
//!    $p_v \big(\prod_{\text{sub}} M(\text{sub}) - \prod_{\text{sub}} \mathrm{UB}(\text{sub})\big)$.
//!
//! After propagation, each distribution $d \ne D$ of $C$ is forced ($A_d$ is the weight of its
//! true value, a factor of $p_v$), in no clause ($A_d = S_d$, a factor of $p_v$), or in exactly
//! one sub-component (a factor of its mass). So $w_v \prod_{d \ne D} A_d = p_v
//! \prod_{\text{sub}} M(\text{sub})$, and case 2 simplifies to
//! $$w_v U - p_v \prod_{\text{sub}} \mathrm{UB}(\text{sub});$$
//! case 1 is the same with the product equal to 0. Adding up the explored values, and writing
//! $M(C) = S_D U = \sum_{v} w_v U$ over all the values of $D$, the terms $w_v U$ of the explored
//! values cancel:
//! $$\mathrm{UB}(C) = \Big(\sum_{v \text{ not explored}} w_v\Big) U \thinspace +
//!   \sum_{v \text{ explored, propagation succeeds}} p_v \prod_{\text{sub}} \mathrm{UB}(\text{sub}).$$
//! When the lower bound of a branch is already 0 after some sub-components, the others are not
//! explored, and their upper bound is their mass: $\mathrm{UB}(\text{sub}) = M(\text{sub})$.
//! The search computes the upper bound in this last form, a sum of products of non-negative
//! numbers: in floating point, the difference $M(C) - \mathrm{Out}(C)$ would lose the precision of
//! the small bounds.
//!
//! **At the root.** Preprocessing sets values to true and leaves distributions in no clause,
//! whose weights multiply to $I$, and excludes assignments of weight $O$; $T$ is the mass of the
//! problem and $R$ the problem that preprocessing leaves. The bounds of the problem are
//! $\ell = I \thinspace \mathrm{In}(R)$ and $u = T - \big(O + I \thinspace \mathrm{Out}(R)\big)$.
//! By the same argument as in case 2, $T - O = I \thinspace M(R)$, so
//! $u = I \thinspace \mathrm{UB}(R)$, which is how the search computes it.
//!
//! **The circuits.** $\mathrm{In}$ and $\mathrm{UB}$ are sums of products of weights, recorded
//! from the cache as two circuits. The lower-bound circuit has, for each sub-problem, a sum with
//! a product per explored value whose lower bound is not 0. The upper-bound circuit has the same
//! products over the upper-bound circuits of the sub-components (and, for the sub-components not
//! explored, the sum of the weights of each of their distributions), and a product per value not
//! explored: its leaf times the sum of the weights of each other distribution of the
//! sub-problem. Neither has a subtraction, so both stay in a semiring whatever the mass of the
//! distributions (the paper writes the upper bound with $1 - w$ terms, which needs the weights
//! of each distribution to sum to 1 and a ring). When nothing is left unexplored, the two
//! circuits are the same and the compilation is exact.
//!
//! **Any weights.** Every product of either circuit has exactly one leaf, or one sum of leaves,
//! of each distribution of its sub-problem: each circuit is the weighted count of a set of
//! assignments, the lower one of models, the upper one of the models and of some non-models.
//! These sets do not depend on the weights, so $\ell(w) \le f(w) \le u(w)$ for all non-negative
//! weights, not only the compiled ones. Each count is linear in each weight (see
//! [`crate::ac`]), and its derivative in $w_{dv}$ is the weight, without $w_{dv}$, of the
//! assignments of its set that choose $v$ for $d$; the sets being nested,
//! $$\frac{\partial \ell}{\partial w_{dv}} \le \frac{\partial f}{\partial w_{dv}}
//!   \le \frac{\partial u}{\partial w_{dv}}.$$
//! [`crate::learning`] derives from it the bounds on the gradient of the learning (Theorem 1 of
//! the paper).
//!
//! # Design notes
//!
//! - **Its own configuration.** [`CompilationConfig`] has the settings of the search that apply
//!   to a compilation; the memory limit does not (the cache of a compilation holds the circuits
//!   and cannot be emptied). The learning holds a [`CompilationConfig`] for its queries.
//! - **With limited discrepancy search**, the circuits are those of the last iteration that
//!   ended within the time limit, or of the first one. The iterations give smaller circuits with
//!   wider bounds or larger ones with tighter bounds; the paper chooses among them, and the
//!   compilation does not yet.
//!
//! # Example
//!
//! ```
//! use schlandals::compilation::{self, Compilation, CompilationConfig};
//! use schlandals::modelling::{Labels, ProblemBuilder};
//! use schlandals::semiring::{LogProbability, MaxLogProbability};
//! use std::sync::Arc;
//!
//! // x <- a0, b0 and x <- a1, b1, and x is false: the probability is 0.2 * 0.7 + 0.8 * 0.3.
//! let mut builder = ProblemBuilder::new();
//! let a: Vec<isize> = builder.add_distribution(2)?.collect();
//! let b: Vec<isize> = builder.add_distribution(2)?.collect();
//! let x = builder.add_existential_variable();
//! builder.add_clause(vec![x, -a[0], -b[0]])?;
//! builder.add_clause(vec![x, -a[1], -b[1]])?;
//! builder.add_clause(vec![-x])?;
//! let problem = Arc::new(builder.build());
//! let labels = Labels::<LogProbability>::from_weights(&problem, &[vec![0.2, 0.8], vec![0.3, 0.7]])?;
//!
//! let config = CompilationConfig::default();
//! let Compilation::Exact(circuit) = compilation::compile(&problem, &labels, &config)? else {
//!     unreachable!("an exact compilation")
//! };
//! assert!((circuit.value().to_linear() - 0.38).abs() < 1e-9);
//! // With the first distribution at 0.5 / 0.5: 0.5 * 0.7 + 0.5 * 0.3
//! let other = Labels::<LogProbability>::from_weights(&problem, &[vec![0.5, 0.5], vec![0.3, 0.7]])?;
//! assert!((circuit.evaluate(&other)?.to_linear() - 0.5).abs() < 1e-9);
//! // In the max semiring, the weight of the most probable model, 0.8 * 0.3 against 0.2 * 0.7,
//! // and the model: the values a1 and b0 (indexes 1 and 0)
//! let max = Labels::<MaxLogProbability>::from_weights(&problem, &[vec![0.2, 0.8], vec![0.3, 0.7]])?;
//! assert!((circuit.evaluate(&max)?.ln() - 0.24f64.ln()).abs() < 1e-9);
//! assert_eq!(Some(vec![1, 0]), circuit.best_model(&max)?);
//!
//! // With limited discrepancy search, stopped at the first iteration (an epsilon of 2 accepts
//! // bounds within a factor 9): it explores only the first value of the first distribution,
//! // 2 (the values are tried by decreasing label), which forces 3. The lower bound counts that
//! // model, 0.8 * 0.3; the upper bound adds the value 1 with any value of the second
//! // distribution, 0.2 * (0.3 + 0.7).
//! let config = CompilationConfig::default().with_lds(true).with_epsilon(2.0);
//! let compilation = compilation::compile(&problem, &labels, &config)?;
//! assert!(matches!(compilation, Compilation::Bounds { .. }));
//! assert!((compilation.lower().value().to_linear() - 0.24).abs() < 1e-9);
//! assert!((compilation.upper().value().to_linear() - 0.44).abs() < 1e-9);
//! # Ok::<(), schlandals::Error>(())
//! ```

use crate::diagnostics::{self, data_log};
use crate::error::Result;
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::preprocess::Preprocessing;
use crate::search::check_epsilon;
use crate::semiring::{
    Boolean, LogProbability, OrderedSemiring, Rounding, SelectiveSemiring, Semiring,
};
use crate::solver::{GenericSolver, SolverParameters, generic_solver, preprocessed};
use std::sync::Arc;

pub use crate::ac::ArithmeticCircuit;
use crate::ac::circuit::leaves_of;
pub use crate::common::{Branching, Caching};

/// The settings of a compilation. Built from the default (exact compilation, no time limit, the
/// [`Branching::MinInDegree`] heuristic and [`Caching::Hybrid`] keys) with the `with_*` methods:
/// `CompilationConfig::default().with_lds(true).with_time_limit(60)`.
#[derive(Debug, Clone)]
pub struct CompilationConfig {
    branching: Branching,
    caching: Caching,
    epsilon: f64,
    time_limit: u64,
    lds: bool,
    approximate_subproblems: bool,
    clause_learning: bool,
}

impl Default for CompilationConfig {
    fn default() -> Self {
        Self {
            branching: Branching::MinInDegree,
            caching: Caching::Hybrid,
            epsilon: 0.0,
            time_limit: u64::MAX,
            lds: false,
            approximate_subproblems: false,
            clause_learning: false,
        }
    }
}

impl CompilationConfig {
    /// Chooses the distribution to branch on with `branching`.
    pub fn with_branching(mut self, branching: Branching) -> Self {
        self.branching = branching;
        self
    }

    /// Identifies the sub-problems in the cache with `caching`.
    pub fn with_caching(mut self, caching: Caching) -> Self {
        self.caching = caching;
        self
    }

    /// Stops as soon as the bounds $\ell \le u$ of the circuits satisfy
    /// $u \le \ell (1 + \varepsilon)^2$, with $\varepsilon$ = `epsilon`, as
    /// [`crate::search::SearchConfig::with_epsilon`]. 0, the default, compiles the whole problem.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Stops the compilation after `seconds` seconds: [`compile`] then gives bounds.
    pub fn with_time_limit(mut self, seconds: u64) -> Self {
        self.time_limit = seconds;
        self
    }

    /// Compiles with limited discrepancy search, as [`crate::search::SearchConfig::with_lds`],
    /// until the bounds are within the epsilon or the time limit is reached.
    pub fn with_lds(mut self, lds: bool) -> Self {
        self.lds = lds;
        self
    }

    /// Stops compiling a sub-problem as soon as its own bounds are within its share of the
    /// epsilon, as [`crate::search::SearchConfig::with_approximate_subproblems`].
    pub fn with_approximate_subproblems(mut self, approximate: bool) -> Self {
        self.approximate_subproblems = approximate;
        self
    }

    /// Learns a clause at each conflict of the propagation, and uses the learned clauses to
    /// propagate (see [Clause learning](crate::search#clause-learning)). Off by default.
    pub fn with_clause_learning(mut self, learning: bool) -> Self {
        self.clause_learning = learning;
        self
    }

    /// Refuses the settings that no compilation accepts
    pub(crate) fn check(&self) -> Result<()> {
        check_epsilon(self.epsilon)
    }
}

/// The circuits of a compiled problem.
#[derive(Debug, Clone)]
#[non_exhaustive]
// `Bounds` holds two circuits and `Exact` one; a compilation is built once and moved rarely, so
// boxing them would only make the matches heavier
#[allow(clippy::large_enum_variant)]
pub enum Compilation<S = LogProbability> {
    /// The circuit of all the models of the problem
    Exact(ArithmeticCircuit<S>),
    /// Circuits that bound the count of the models from below and from above, for any labels of
    /// an ordered semiring (see the [module documentation](self))
    Bounds {
        /// The circuit of some of the models, whose bounds round down
        lower: ArithmeticCircuit<S>,
        /// The circuit of the models and of some non-models, whose bounds round up
        upper: ArithmeticCircuit<S>,
    },
}

impl<S> Compilation<S> {
    /// The circuit of the lower bound: the exact one for [`Compilation::Exact`].
    pub fn lower(&self) -> &ArithmeticCircuit<S> {
        match self {
            Compilation::Exact(circuit) => circuit,
            Compilation::Bounds { lower, .. } => lower,
        }
    }

    /// A model of the largest count for `labels`, of a selective semiring, decoded from the lower
    /// circuit (the exact one for [`Compilation::Exact`]): the value of each distribution, in the
    /// order of the input, `None` if no model has a count above $\bar 0$. For
    /// [`Compilation::Bounds`], its count is the lower bound, so the best count is at most
    /// `upper / lower` times its count (see [`ArithmeticCircuit::best_model`]). The upper circuit
    /// is not decoded: it counts non-models too.
    ///
    /// # Errors
    ///
    /// As [`ArithmeticCircuit::best_model`].
    pub fn best_model<T: SelectiveSemiring>(&self, labels: &Labels<T>) -> Result<Option<Vec<usize>>>
    where
        S: Semiring,
    {
        self.lower().best_model(labels)
    }

    /// The circuit of the upper bound: the exact one for [`Compilation::Exact`].
    pub fn upper(&self) -> &ArithmeticCircuit<S> {
        match self {
            Compilation::Exact(circuit) => circuit,
            Compilation::Bounds { upper, .. } => upper,
        }
    }
}

/// Compiles `problem`, its values labelled by `labels` in an ordered semiring, with the settings
/// of `config`: the exact circuit if the search explored the whole problem, and circuits of a
/// lower and an upper bound otherwise. The labels decide the structure of the circuits (the values
/// labelled $\bar 0$ are not in them, see [`crate::ac`]), and are those of their
/// [`ArithmeticCircuit::value`].
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::error::Error::InvalidArgument) if the epsilon of `config` is
/// negative or not finite, or if `labels` are not those of the distributions of `problem`.
pub fn compile<S: OrderedSemiring>(
    problem: &Arc<Problem>,
    labels: &Labels<S>,
    config: &CompilationConfig,
) -> Result<Compilation<S>> {
    config.check()?;
    labels.check(problem)?;
    let (mut lower, upper) = circuits(problem, labels, config);
    Ok(match upper {
        None => {
            let value = lower.count_bound(&leaves_of(labels, Rounding::Nearest));
            lower.set_labels(labels.clone(), value);
            Compilation::Exact(lower)
        }
        Some(mut upper) => {
            // Each circuit stays a bound despite the rounding of its evaluation
            lower.set_rounding(Rounding::Down);
            upper.set_rounding(Rounding::Up);
            let value = lower.count_bound(&leaves_of(labels, Rounding::Down));
            lower.set_labels(labels.clone(), value);
            let value = upper.count_bound(&leaves_of(labels, Rounding::Up));
            upper.set_labels(labels.clone(), value);
            Compilation::Bounds { lower, upper }
        }
    })
}

/// Compiles `problem`, its values labelled by `labels` in any semiring, into the circuit of all its
/// models: the search runs in [`Boolean`], a value being possible when its label is not
/// $\bar 0$, and the circuit takes `labels`. Without an order, a semiring has no bounds, so the
/// compilation must explore the whole problem: `config` has no epsilon, no limited discrepancy
/// search and no approximated sub-problems.
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::error::Error::InvalidArgument) if `config` has an epsilon
/// above 0, limited discrepancy search or approximated sub-problems, or if `labels` are not those
/// of the distributions of `problem`; [`Error::Incomplete`](crate::error::Error::Incomplete) if
/// the time limit stops the compilation.
pub fn compile_exact<S: Semiring>(
    problem: &Arc<Problem>,
    labels: &Labels<S>,
    config: &CompilationConfig,
) -> Result<ArithmeticCircuit<S>> {
    config.check()?;
    if config.epsilon > 0.0 || config.lds || config.approximate_subproblems {
        return Err(crate::error::Error::invalid_argument(
            "config: an exact compilation has no epsilon, no limited discrepancy search and no \
             approximated sub-problems",
        ));
    }
    labels.check(problem)?;
    let possible = labels.map(|label| Boolean(!label.is_zero()));
    let (mut circuit, upper) = circuits::<Boolean, S>(problem, &possible, config);
    if upper.is_some() {
        return Err(crate::error::Error::incomplete(
            "the exact compilation was stopped by its time limit",
        ));
    }
    let value = circuit.count_nearest(&leaves_of(labels, Rounding::Nearest));
    circuit.set_labels(labels.clone(), value);
    Ok(circuit)
}

/// The circuits of `problem`, searched with `labels` in `R` and built for labels in `T`: the
/// lower-bound circuit, and the upper-bound one if the search did not explore the whole problem
fn circuits<R: OrderedSemiring, T: Semiring>(
    problem: &Arc<Problem>,
    labels: &Labels<R>,
    config: &CompilationConfig,
) -> (ArithmeticCircuit<T>, Option<ArithmeticCircuit<T>>) {
    // The memory limit is not applied when compiling
    let parameters = SolverParameters::new(
        u64::MAX,
        config.epsilon,
        config.time_limit,
        config.lds,
        config.approximate_subproblems,
    );
    let (lower, upper) = match preprocessed(problem, labels, &parameters) {
        // No model: the empty circuit, of value 0 whatever the labels
        Preprocessing::Unsatisfiable => (ArithmeticCircuit::default(), None),
        Preprocessing::Reduced(reduced) => {
            let compiler = generic_solver(
                reduced,
                labels,
                config.caching,
                config.branching,
                true,
                diagnostics::is_enabled(),
                config.clause_learning,
            );
            match compiler {
                GenericSolver::Compiler(mut solver) => solver.compile(&parameters),
                GenericSolver::LogCompiler(mut solver) => solver.compile(&parameters),
                GenericSolver::Search(_) | GenericSolver::LogSearch(_) => {
                    unreachable!("a search was built for a compilation")
                }
            }
        }
    };
    data_log!(
        "compilation",
        nodes = lower.number_nodes(),
        upper_nodes = upper.as_ref().map(ArithmeticCircuit::number_nodes),
        complete = upper.is_none(),
        elapsed_s = parameters.elapsed().as_secs_f64(),
    );
    (lower, upper)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{
        Weighted, labels_of_shape, two_paths_weighted, weighted,
    };
    use crate::search::{self, SearchConfig};

    /// The value of `circuit` for its compiled labels, as a probability
    fn value(circuit: &ArithmeticCircuit) -> f64 {
        circuit.value().to_linear()
    }

    /// The value of `circuit` for the weights `w`, rounded in its direction
    fn at(circuit: &ArithmeticCircuit, w: &[Vec<f64>]) -> f64 {
        circuit
            .evaluate_bound(&labels_of_shape::<LogProbability>(w))
            .unwrap()
            .to_linear()
    }

    /// The value of `circuit` for the weights `w`, and its derivative in each of them: the outside
    /// values in probabilities
    fn derivatives(circuit: &ArithmeticCircuit, w: &[Vec<f64>]) -> (f64, Vec<Vec<f64>>) {
        let (value, outside) = circuit
            .outside(&labels_of_shape::<LogProbability>(w))
            .unwrap();
        let outside = outside
            .iter()
            .map(|d| d.iter().map(|o| o.to_linear()).collect())
            .collect();
        (value.to_linear(), outside)
    }

    fn circuit_of(w: &Weighted) -> ArithmeticCircuit {
        match compile(&w.problem, &w.labels, &CompilationConfig::default()).unwrap() {
            Compilation::Exact(circuit) => circuit,
            Compilation::Bounds { .. } => panic!("an exact compilation"),
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn the_settings_are_kept_by_the_builder() {
        let config = CompilationConfig::default()
            .with_branching(Branching::MinOutDegree)
            .with_caching(Caching::OmitImplicit)
            .with_epsilon(0.25)
            .with_time_limit(7)
            .with_lds(true)
            .with_approximate_subproblems(true);
        assert!(matches!(config.branching, Branching::MinOutDegree));
        assert!(matches!(config.caching, Caching::OmitImplicit));
        assert_eq!((0.25, 7), (config.epsilon, config.time_limit));
        assert!(config.lds && config.approximate_subproblems);
    }

    #[test]
    fn an_invalid_epsilon_is_refused() {
        let w = two_paths_weighted(&[]);
        for epsilon in [-1.0, f64::NAN] {
            let config = CompilationConfig::default().with_epsilon(epsilon);
            assert!(matches!(
                compile(&w.problem, &w.labels, &config),
                Err(crate::error::Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn labels_of_another_problem_are_refused() {
        let w = two_paths_weighted(&[]);
        let other = weighted(&[vec![0.5, 0.5]], &[vec![-1]]);
        assert!(matches!(
            compile(&w.problem, &other.labels, &CompilationConfig::default()),
            Err(crate::error::Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn an_exact_compilation_is_its_own_lower_and_upper_bound() {
        let w = two_paths_weighted(&[]);
        let compilation = compile(&w.problem, &w.labels, &CompilationConfig::default()).unwrap();
        assert!(std::ptr::eq(compilation.lower(), compilation.upper()));
    }

    #[test]
    fn the_circuit_gives_the_probability_for_any_weights() {
        // See the same test of the search: P = 1 - P(1) P(3) = 1 - 0.6 * 0.7 = 0.58. The leaves
        // are indexed by distribution and value in the order of the input: with P(1) = 0.3 and
        // P(3) = 0.2, P = 1 - 0.3 * 0.2 = 0.94.
        let w = two_paths_weighted(&[]);
        let circuit = circuit_of(&w);
        assert_eq!(&w.labels, circuit.labels());
        assert!(close(0.58, value(&circuit)));
        let reweighted = at(&circuit, &[vec![0.3, 0.7], vec![0.2, 0.8]]);
        assert!(close(0.94, reweighted));
    }

    #[test]
    fn the_gradient_is_the_derivative_of_the_value() {
        // Central differences: df/dw ~ (f(w + h) - f(w - h)) / 2h, with an error in h^2.
        let w = two_paths_weighted(&[]);
        let circuit = circuit_of(&w);
        let weights = w.weights;
        let (value, gradient) = derivatives(&circuit, &weights);
        assert!(close(0.58, value));
        let h = 1e-6;
        for d in 0..2 {
            for v in 0..2 {
                let mut above = weights.clone();
                above[d][v] += h;
                let mut below = weights.clone();
                below[d][v] -= h;
                let numeric = (at(&circuit, &above) - at(&circuit, &below)) / (2.0 * h);
                assert!(
                    (numeric - gradient[d][v]).abs() < 1e-6,
                    "{d} {v}: {numeric} {}",
                    gradient[d][v]
                );
            }
        }
    }

    #[test]
    fn a_weight_times_its_derivative_is_the_mass_of_the_models_that_choose_it() {
        // w_v df/dw_v = P(formula and v), the probability of the problem with the fact v,
        // computed by the search
        let w = two_paths_weighted(&[]);
        let (_, d) = derivatives(&circuit_of(&w), &w.weights);
        let probability = |w: Weighted| {
            search::solve(&w.problem, &w.labels, &SearchConfig::default())
                .unwrap()
                .estimate()
        };
        for (variable, (dist, v)) in [(1, (0, 0)), (2, (0, 1)), (3, (1, 0)), (4, (1, 1))] {
            let with = probability(two_paths_weighted(&[vec![variable]]));
            let share = w.weights[dist][v] * d[dist][v];
            assert!(close(with, share), "{variable}: {with} {share}");
        }
    }

    /// A = {1: 0.4, 2: 0.3, 3: 0.3} times `a`, B = {4: 0.5, 5: 0.5} times `b`, C = {6: 0.3, 7: 0.7},
    /// and the clauses not 1, 8 <- 4, 6 and not 8. Preprocessing sets 1 to false and leaves A in
    /// no clause with two values. The formula holds iff A is not 1 and not both 4 and 6, so its
    /// weighted count is a * 0.6 * b * (1 - 0.5 * 0.3) = 0.51 a b (the weights are used as they
    /// are given, without normalising them).
    fn preprocessed_distribution(a: f64, b: f64) -> Weighted {
        weighted(
            &[
                vec![0.4 * a, 0.3 * a, 0.3 * a],
                vec![0.5 * b, 0.5 * b],
                vec![0.3, 0.7],
            ],
            &[vec![-1], vec![8, -4, -6], vec![-8]],
        )
    }

    #[test]
    fn the_mass_of_a_distribution_preprocessing_left_in_no_clause_is_counted() {
        for (a, b) in [(1.0, 1.0), (2.0, 3.0)] {
            let value = value(&circuit_of(&preprocessed_distribution(a, b)));
            assert!(close(0.51 * a * b, value), "{a} {b}: {value}");
        }
        // Compiled with normalised weights, the circuit still counts the weights it is given
        let circuit = circuit_of(&preprocessed_distribution(1.0, 1.0));
        let value = at(
            &circuit,
            &[vec![0.8, 0.6, 0.6], vec![1.5, 1.5], vec![0.3, 0.7]],
        );
        assert!(close(0.51 * 2.0 * 3.0, value), "{value}");
    }

    #[test]
    fn an_unsatisfiable_problem_compiles_to_an_empty_circuit() {
        let circuit = circuit_of(&weighted(&[vec![0.5, 0.5]], &[vec![3], vec![-3]]));
        assert_eq!(0.0, value(&circuit));
        assert_eq!(0, circuit.number_nodes());
    }

    #[test]
    fn values_of_weight_1_stay_in_the_circuit() {
        // A = {1: 1, 2: 0}, B = {3: 0.4, 4: 0.6}, 5 <- 1, 3 and not 5. Preprocessing sets 2, of
        // weight 0, to false, and so 1 to true, of weight 1: the probability is 1 * (1 - 0.4) =
        // 0.6, and the circuit is that of A = 1. Evaluated with 0.3 for value 1, it gives
        // 0.3 * 0.6 = 0.18, if the leaf of value 1 is in it; the circuit gave 0.6 when a leaf of
        // weight 1 was left out.
        let circuit = circuit_of(&weighted(
            &[vec![1.0, 0.0], vec![0.4, 0.6]],
            &[vec![5, -1, -3], vec![-5]],
        ));
        assert!(close(0.6, value(&circuit)));
        let reweighted = at(&circuit, &[vec![0.3, 0.0], vec![0.4, 0.6]]);
        assert!(close(0.18, reweighted), "{reweighted}");
    }

    #[test]
    fn a_distribution_in_no_clause_stays_in_the_circuit() {
        // A = {1: 0.6, 2: 0.4, 3: 0}, B = {4: 0.5, 5: 0.5}, 6 <- 4 and not 6: A is in no clause,
        // and preprocessing removes its value 3, of weight 0, leaving it the mass 1. With the
        // weights of A changed to {0.5, 0.3, 0.2}, the circuit, compiled without value 3, gives
        // 0.5 * (0.5 + 0.3) = 0.4 if it kept the sum of the values of A, and 0.5 otherwise; and
        // with the weights of A doubled, 0.5 * 2 = 1.
        let circuit = circuit_of(&weighted(
            &[vec![0.6, 0.4, 0.0], vec![0.5, 0.5]],
            &[vec![6, -4], vec![-6]],
        ));
        let value = at(&circuit, &[vec![0.5, 0.3, 0.2], vec![0.5, 0.5]]);
        assert!(close(0.4, value), "{value}");
        let value = at(&circuit, &[vec![1.2, 0.8, 0.0], vec![0.5, 0.5]]);
        assert!(close(1.0, value), "{value}");
    }

    #[test]
    fn a_compilation_stopped_by_the_time_limit_gives_bounds() {
        // Stopped before the first value: no model is found, and every assignment may be one. The
        // upper bound is the mass of the problem for any weights: 1, and 2 * 3 with the weights
        // of the distributions doubled and tripled.
        let w = two_paths_weighted(&[]);
        let config = CompilationConfig::default().with_time_limit(0);
        let Compilation::Bounds { lower, upper } = compile(&w.problem, &w.labels, &config).unwrap()
        else {
            panic!("an exact compilation");
        };
        // (the upper circuit rounds up: at least 1, by a few ulps)
        assert_eq!(0.0, value(&lower));
        assert!(1.0 <= value(&upper) && value(&upper) < 1.0 + 1e-12);
        let doubled = at(&upper, &[vec![1.2, 0.8], vec![2.1, 0.9]]);
        assert!(close(6.0, doubled), "{doubled}");
    }

    /// The problem of the test above, with LDS stopped at its first iteration (the epsilon
    /// accepts any bounds above 0)
    fn first_iteration(w: &Weighted) -> (ArithmeticCircuit, ArithmeticCircuit) {
        let config = CompilationConfig::default()
            .with_lds(true)
            .with_epsilon(1e6);
        match compile(&w.problem, &w.labels, &config).unwrap() {
            Compilation::Bounds { lower, upper } => (lower, upper),
            Compilation::Exact(_) => panic!("an exact compilation"),
        }
    }

    /// A = {1, 2}, B = {3, 4}, C = {5, 6}, D = {7, 8}, with weights of sum 3; 9 <- 1, 3,
    /// 10 <- 9, not (9 and 10), 11 <- 5, not (7 and 11). The formula holds iff not (1 and 3) and
    /// not (5 and 7): its count is (9 - 1.2 * 1.8) * (9 - 2.4 * 2.1) = 27.0864.
    fn two_blocks() -> Weighted {
        weighted(
            &[
                vec![1.2, 1.8],
                vec![1.8, 1.2],
                vec![2.4, 0.6],
                vec![2.1, 0.9],
            ],
            &[
                vec![9, -1, -3],
                vec![10, -9],
                vec![-9, -10],
                vec![11, -5],
                vec![-7, -11],
            ],
        )
    }

    #[test]
    fn the_bounds_hold_for_any_mass_and_any_weights() {
        // The first iteration explores only the first value of each distribution. After 1, the
        // sub-problem of B has the lower bound 0 (3 fails) and the sub-problem of C and D is not
        // explored: the upper bound counts it with its mass.
        let (lower, upper) = first_iteration(&two_blocks());
        let count = |w: &[Vec<f64>]| {
            (w[0].iter().sum::<f64>() * w[1].iter().sum::<f64>() - w[0][0] * w[1][0])
                * (w[2].iter().sum::<f64>() * w[3].iter().sum::<f64>() - w[2][0] * w[3][0])
        };
        let weights = two_blocks().weights;
        assert!(close(27.0864, count(&weights)));
        for w in [
            weights,
            vec![
                vec![0.5, 0.5],
                vec![0.1, 0.9],
                vec![0.7, 0.3],
                vec![0.2, 0.8],
            ],
            vec![
                vec![2.0, 1.0],
                vec![1.0, 3.0],
                vec![0.5, 4.0],
                vec![1.5, 1.5],
            ],
        ] {
            let (l, u) = (at(&lower, &w), at(&upper, &w));
            assert!(
                l <= count(&w) + 1e-9 && count(&w) <= u + 1e-9,
                "{w:?}: {l} {u}"
            );
            assert!(l < u);
        }
    }

    #[test]
    fn the_gradients_of_the_bounds_bound_the_gradient() {
        // d count / d w_dv for the formula of `two_blocks`, by central differences of the closed
        // form, is between the derivatives of the two circuits
        let (lower, upper) = first_iteration(&two_blocks());
        let count = |w: &[Vec<f64>]| {
            (w[0].iter().sum::<f64>() * w[1].iter().sum::<f64>() - w[0][0] * w[1][0])
                * (w[2].iter().sum::<f64>() * w[3].iter().sum::<f64>() - w[2][0] * w[3][0])
        };
        let weights = vec![
            vec![0.5, 0.5],
            vec![0.1, 0.9],
            vec![0.7, 0.3],
            vec![0.2, 0.8],
        ];
        let (_, gl) = derivatives(&lower, &weights);
        let (_, gu) = derivatives(&upper, &weights);
        let h = 1e-6;
        for d in 0..4 {
            for v in 0..2 {
                let mut above = weights.clone();
                above[d][v] += h;
                let mut below = weights.clone();
                below[d][v] -= h;
                let numeric = (count(&above) - count(&below)) / (2.0 * h);
                assert!(
                    gl[d][v] <= numeric + 1e-6 && numeric <= gu[d][v] + 1e-6,
                    "{d} {v}: {} {numeric} {}",
                    gl[d][v],
                    gu[d][v]
                );
            }
        }
    }
}
