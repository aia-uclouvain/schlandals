//! Compiling a problem into an arithmetic circuit, and its probability from the circuit.
//!
//! # Meaning
//!
//! [`compile`] searches the problem as [`crate::search::solve`] does, with the settings of a
//! [`CompilationConfig`], and records the search as an arithmetic circuit: its leaves are the
//! weights of the distributions, its inner nodes sums and products. Evaluating the circuit gives
//! the probability, or bounds on it when the compilation is partial (an epsilon, a time limit).
//! The value of a circuit for other weights is a new evaluation, not a new search, which is what
//! the learning uses ([`crate::learning`]).
//!
//! For now [`compile`] returns the value of the circuit, as a [`Solution`]; the circuit itself is
//! not public yet. Statistics of the run are written to the data log when one is enabled
//! ([`crate::diagnostics`]).
//!
//! # Design notes
//!
//! - **Its own configuration.** [`CompilationConfig`] has the settings of the search that apply
//!   to compilation; the memory limit does not (the cache of a compilation holds the circuit and
//!   cannot be emptied). The learning holds a [`CompilationConfig`] for its queries.
//! - **Same settings as the search, a separate type.** The two may diverge with the rework of the
//!   compilation, and one type per entry point keeps each `with_*` chain short.
//!
//! # Example
//!
//! ```
//! use schlandals::compilation::{self, CompilationConfig};
//! use schlandals::modelling::ProblemBuilder;
//! use std::sync::Arc;
//!
//! // 5 <- 1, 3 and 5 <- 2, 4, and 5 is false: the probability is 0.2 * 0.7 + 0.8 * 0.3.
//! let mut builder = ProblemBuilder::new();
//! builder.add_distribution(vec![0.2, 0.8])?;
//! builder.add_distribution(vec![0.3, 0.7])?;
//! builder.add_clause(vec![5, -1, -3])?;
//! builder.add_clause(vec![5, -2, -4])?;
//! builder.add_clause(vec![-5])?;
//! let problem = Arc::new(builder.build());
//!
//! let solution = compilation::compile(&problem, &CompilationConfig::default())?;
//! assert!((solution.estimate() - 0.38).abs() < 1e-9);
//! # Ok::<(), schlandals::Error>(())
//! ```

use crate::ac::ac::Dac;
use crate::caching::CachingScheme;
use crate::components::ComponentExtractor;
use crate::diagnostics::{self, data_log};
use crate::error::Result;
use crate::modelling::problem::Problem;
use crate::propagator::Propagator;
use crate::search::{Solution, check_epsilon};
use crate::search_state::SearchState;
use crate::solver::{GenericSolver, SolverParameters, generic_solver};
use std::sync::Arc;

pub use crate::common::{Branching, Caching};

/// The settings of a compilation. Built from the default (exact compilation, no time limit, the
/// [`Branching::MinInDegree`] heuristic and [`Caching::Hybrid`] keys) with the `with_*` methods:
/// `CompilationConfig::default().with_epsilon(0.1).with_time_limit(60)`.
#[derive(Debug, Clone)]
pub struct CompilationConfig {
    branching: Branching,
    caching: Caching,
    epsilon: f64,
    time_limit: u64,
    lds: bool,
    approximate_subproblems: bool,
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

    /// Stops as soon as the value of the circuit is within a factor $1 + \varepsilon$ of the
    /// probability, with $\varepsilon$ = `epsilon`. 0, the default, compiles the whole problem.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Stops the compilation after `seconds` seconds.
    pub fn with_time_limit(mut self, seconds: u64) -> Self {
        self.time_limit = seconds;
        self
    }

    /// Explores with limited discrepancy search, as [`crate::search::SearchConfig::with_lds`].
    pub fn with_lds(mut self, lds: bool) -> Self {
        self.lds = lds;
        self
    }

    /// Stops compiling a sub-problem as soon as its own bounds are within the epsilon.
    pub fn with_approximate_subproblems(mut self, approximate: bool) -> Self {
        self.approximate_subproblems = approximate;
        self
    }

    /// Refuses the settings that no compilation accepts
    pub(crate) fn check(&self) -> Result<()> {
        check_epsilon(self.epsilon)
    }
}

/// Compiles `problem` with the settings of `config` and returns the value of the circuit: bounds
/// on the probability of the problem, equal when the compilation is complete.
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::error::Error::InvalidArgument) if the epsilon of `config` is
/// negative or not finite.
pub fn compile(problem: &Arc<Problem>, config: &CompilationConfig) -> Result<Solution> {
    config.check()?;
    let mut circuit = compile_circuit(problem, config);
    circuit.evaluate();
    let (lower_bound, upper_bound) = circuit.solution().bounds();
    Ok(Solution::new(lower_bound, upper_bound))
}

/// The circuit of `problem`, not evaluated, and the `compilation` event. `config` must have been
/// checked.
pub(crate) fn compile_circuit(problem: &Arc<Problem>, config: &CompilationConfig) -> Dac {
    let mut state = SearchState::new(problem);
    let propagator = Propagator::new(&mut state);
    let component_extractor =
        ComponentExtractor::new(problem, CachingScheme::new(config.caching), &mut state);
    let compiler = generic_solver(
        problem.clone(),
        state,
        component_extractor,
        propagator,
        config.branching,
        true,
        diagnostics::is_enabled(),
    );
    // The memory limit is not applied when compiling
    let parameters = SolverParameters::new(
        u64::MAX,
        config.epsilon,
        config.time_limit,
        config.lds,
        config.approximate_subproblems,
    );
    let circuit = match compiler {
        GenericSolver::Compiler(mut solver) => solver.compile(&parameters),
        GenericSolver::LogCompiler(mut solver) => solver.compile(&parameters),
        GenericSolver::Search(_) | GenericSolver::LogSearch(_) => {
            unreachable!("a search was built for a compilation")
        }
    };
    data_log!(
        "compilation",
        nodes = circuit.number_nodes(),
        elapsed_s = parameters.elapsed().as_secs_f64(),
    );
    circuit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::modelling::problem::examples::two_paths;

    #[test]
    fn the_settings_are_kept_by_the_builder() {
        let config = CompilationConfig::default()
            .with_branching(Branching::MinDomain)
            .with_caching(Caching::OmitImplicit)
            .with_epsilon(0.25)
            .with_time_limit(7)
            .with_lds(true)
            .with_approximate_subproblems(true);
        assert!(matches!(config.branching, Branching::MinDomain));
        assert!(matches!(config.caching, Caching::OmitImplicit));
        assert_eq!((0.25, 7), (config.epsilon, config.time_limit));
        assert!(config.lds && config.approximate_subproblems);
    }

    #[test]
    fn an_invalid_epsilon_is_refused() {
        let problem = Arc::new(two_paths());
        for epsilon in [-1.0, f64::NAN] {
            let config = CompilationConfig::default().with_epsilon(epsilon);
            assert!(matches!(
                compile(&problem, &config),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn the_circuit_gives_the_probability() {
        // See the same test of the search: P = 1 - P(1) P(3) = 1 - 0.6 * 0.7 = 0.58.
        let problem = Arc::new(two_paths());
        let s = compile(&problem, &CompilationConfig::default()).unwrap();
        assert!((s.lower_bound() - 0.58).abs() < 1e-9, "{s:?}");
        assert!((s.upper_bound() - 0.58).abs() < 1e-9, "{s:?}");
    }

    #[test]
    fn the_circuit_can_be_evaluated_for_other_weights() {
        // The leaves are indexed by distribution and value in the order of the input, so new
        // weights in that order give the probability of the reweighted problem: with P(1) = 0.3
        // and P(3) = 0.2, P = 1 - 0.3 * 0.2 = 0.94.
        let problem = Arc::new(two_paths());
        let config = CompilationConfig::default();
        let mut circuit = compile_circuit(&problem, &config);
        let weights = [vec![0.3, 0.7], vec![0.2, 0.8]];
        let rationals = weights
            .iter()
            .map(|d| d.iter().map(|w| crate::common::rational(*w)).collect())
            .collect::<Vec<_>>();
        circuit.reset_distributions(&rationals);
        circuit.evaluate();
        let value = crate::common::rational_to_f64(&circuit.circuit_probability());
        assert!((value - 0.94).abs() < 1e-9, "{value}");
    }

    /// A = {1: 0.4, 2: 0.3, 3: 0.3} times `a`, B = {4: 0.5, 5: 0.5} times `b`, C = {6: 0.3, 7: 0.7},
    /// and the clauses not 1, 8 <- 4, 6 and not 8. Preprocessing sets 1 to false and leaves A in
    /// no clause with two values. The formula holds iff A is not 1 and not both 4 and 6, so its
    /// weighted count is a * 0.6 * b * (1 - 0.5 * 0.3) = 0.51 a b (the weights are used as they
    /// are given, without normalising them).
    fn preprocessed_distribution(a: f64, b: f64) -> Arc<Problem> {
        let mut builder = crate::modelling::builder::ProblemBuilder::new();
        builder
            .add_distribution(vec![0.4 * a, 0.3 * a, 0.3 * a])
            .unwrap();
        builder.add_distribution(vec![0.5 * b, 0.5 * b]).unwrap();
        builder.add_distribution(vec![0.3, 0.7]).unwrap();
        for clause in [vec![-1], vec![8, -4, -6], vec![-8]] {
            builder.add_clause(clause).unwrap();
        }
        Arc::new(builder.build())
    }

    #[test]
    fn the_mass_of_a_distribution_preprocessing_left_in_no_clause_is_counted() {
        for (a, b) in [(1.0, 1.0), (2.0, 3.0)] {
            let problem = preprocessed_distribution(a, b);
            let s = compile(&problem, &CompilationConfig::default()).unwrap();
            let expected = 0.51 * a * b;
            assert!((s.lower_bound() - expected).abs() < 1e-9, "{a} {b}: {s:?}");
            assert!((s.upper_bound() - expected).abs() < 1e-9, "{a} {b}: {s:?}");
        }
    }
}
