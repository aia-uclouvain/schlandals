//! Compiling a problem into an arithmetic circuit.
//!
//! # Meaning
//!
//! [`compile`] searches the problem as [`crate::search::solve`] does, with the settings of a
//! [`CompilationConfig`], and records the search as an [`ArithmeticCircuit`]: its leaves are the
//! weights of the distributions, its other nodes sums and products. The circuit gives the
//! weighted count of the models for any weights, its gradient and the marginals, each in time
//! linear in its size (see [`crate::ac`]); the learning ([`crate::learning`]) compiles its queries
//! so.
//!
//! The result is a [`Compilation`]: for now always the exact circuit. When a compilation stops
//! before the end, it will give a pair of circuits that bound the count from below and from above
//! (Dierckx, Dubray and Nijssen, "Learning from Logical Constraints with Lower- and Upper-Bound
//! Arithmetic Circuits", IJCAI 2025); until then, a compilation cut by the time limit is an
//! error. Statistics of the run are written to the data log when one is enabled
//! ([`crate::diagnostics`]).
//!
//! # Design notes
//!
//! - **Its own configuration.** [`CompilationConfig`] has the settings of the search that apply
//!   to an exact compilation; the memory limit does not (the cache of a compilation holds the
//!   circuit and cannot be emptied). The learning holds a [`CompilationConfig`] for its queries.
//!
//! # Example
//!
//! ```
//! use schlandals::compilation::{self, Compilation, CompilationConfig};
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
//! let Compilation::Exact(circuit) = compilation::compile(&problem, &CompilationConfig::default())?
//! else {
//!     unreachable!("an exact compilation")
//! };
//! assert!((circuit.value() - 0.38).abs() < 1e-9);
//! // With the first distribution at 0.5 / 0.5: 0.5 * 0.7 + 0.5 * 0.3
//! let reweighted = circuit.evaluate(&[vec![0.5, 0.5], vec![0.3, 0.7]])?;
//! assert!((reweighted - 0.5).abs() < 1e-9);
//! # Ok::<(), schlandals::Error>(())
//! ```

use crate::caching::CachingScheme;
use crate::components::ComponentExtractor;
use crate::diagnostics::{self, data_log};
use crate::error::{Error, Result};
use crate::modelling::problem::Problem;
use crate::propagator::Propagator;
use crate::search_state::SearchState;
use crate::solver::{GenericSolver, SolverParameters, generic_solver};
use std::sync::Arc;

pub use crate::ac::ArithmeticCircuit;
pub use crate::common::{Branching, Caching};

/// The settings of a compilation. Built from the default (no time limit, the
/// [`Branching::MinInDegree`] heuristic and [`Caching::Hybrid`] keys) with the `with_*` methods:
/// `CompilationConfig::default().with_time_limit(60)`.
#[derive(Debug, Clone)]
pub struct CompilationConfig {
    branching: Branching,
    caching: Caching,
    time_limit: u64,
}

impl Default for CompilationConfig {
    fn default() -> Self {
        Self {
            branching: Branching::MinInDegree,
            caching: Caching::Hybrid,
            time_limit: u64::MAX,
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

    /// Stops the compilation after `seconds` seconds: [`compile`] then fails.
    pub fn with_time_limit(mut self, seconds: u64) -> Self {
        self.time_limit = seconds;
        self
    }
}

/// The circuits of a compiled problem.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Compilation {
    /// The circuit of all the models of the problem
    Exact(ArithmeticCircuit),
}

/// Compiles `problem` with the settings of `config`.
///
/// # Errors
///
/// [`Error::TimeLimit`] if the time limit of `config` is reached before the circuit is complete.
pub fn compile(problem: &Arc<Problem>, config: &CompilationConfig) -> Result<Compilation> {
    Ok(Compilation::Exact(compile_circuit(problem, config)?))
}

/// The exact circuit of `problem`, and the `compilation` event
pub(crate) fn compile_circuit(
    problem: &Arc<Problem>,
    config: &CompilationConfig,
) -> Result<ArithmeticCircuit> {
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
    // The memory limit is not applied when compiling, and the compilation is exact
    let parameters = SolverParameters::new(u64::MAX, 0.0, config.time_limit, false, false);
    let (mut circuit, complete) = match compiler {
        GenericSolver::Compiler(mut solver) => solver.compile(&parameters),
        GenericSolver::LogCompiler(mut solver) => solver.compile(&parameters),
        GenericSolver::Search(_) | GenericSolver::LogSearch(_) => {
            unreachable!("a search was built for a compilation")
        }
    };
    data_log!(
        "compilation",
        nodes = circuit.number_nodes(),
        complete = complete,
        elapsed_s = parameters.elapsed().as_secs_f64(),
    );
    if !complete {
        return Err(Error::time_limit(format!(
            "the compilation was stopped after {} s, before the circuit was complete",
            config.time_limit
        )));
    }
    circuit.set_weights(problem.weights());
    Ok(circuit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;
    use crate::modelling::problem::examples::{two_paths, two_paths_with};
    use crate::search::{self, SearchConfig};

    fn circuit_of(problem: &Arc<Problem>) -> ArithmeticCircuit {
        match compile(problem, &CompilationConfig::default()).unwrap() {
            Compilation::Exact(circuit) => circuit,
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn the_settings_are_kept_by_the_builder() {
        let config = CompilationConfig::default()
            .with_branching(Branching::MinDomain)
            .with_caching(Caching::OmitImplicit)
            .with_time_limit(7);
        assert!(matches!(config.branching, Branching::MinDomain));
        assert!(matches!(config.caching, Caching::OmitImplicit));
        assert_eq!(7, config.time_limit);
    }

    #[test]
    fn the_circuit_gives_the_probability_for_any_weights() {
        // See the same test of the search: P = 1 - P(1) P(3) = 1 - 0.6 * 0.7 = 0.58. The leaves
        // are indexed by distribution and value in the order of the input: with P(1) = 0.3 and
        // P(3) = 0.2, P = 1 - 0.3 * 0.2 = 0.94.
        let circuit = circuit_of(&Arc::new(two_paths()));
        assert_eq!(&[vec![0.6, 0.4], vec![0.7, 0.3]], circuit.weights());
        assert!(close(0.58, circuit.value()));
        let reweighted = circuit.evaluate(&[vec![0.3, 0.7], vec![0.2, 0.8]]).unwrap();
        assert!(close(0.94, reweighted));
    }

    #[test]
    fn the_gradient_is_the_derivative_of_the_value() {
        // Central differences: df/dw ~ (f(w + h) - f(w - h)) / 2h, with an error in h^2.
        let circuit = circuit_of(&Arc::new(two_paths()));
        let weights = vec![vec![0.6, 0.4], vec![0.7, 0.3]];
        let (value, gradient) = circuit.gradient(&weights).unwrap();
        assert!(close(0.58, value));
        let h = 1e-6;
        for d in 0..2 {
            for v in 0..2 {
                let mut above = weights.clone();
                above[d][v] += h;
                let mut below = weights.clone();
                below[d][v] -= h;
                let numeric = (circuit.evaluate(&above).unwrap()
                    - circuit.evaluate(&below).unwrap())
                    / (2.0 * h);
                assert!(
                    (numeric - gradient[d][v]).abs() < 1e-6,
                    "{d} {v}: {numeric} {}",
                    gradient[d][v]
                );
            }
        }
    }

    #[test]
    fn the_marginals_are_the_probabilities_given_the_formula() {
        // P(value v of d | formula) = P(formula and v) / P(formula), with P(formula and v) the
        // probability of the problem with the fact v, computed by the search
        let problem = Arc::new(two_paths());
        let marginals = circuit_of(&problem).marginals(&problem.weights()).unwrap();
        let probability = |problem: Problem| {
            search::solve(&Arc::new(problem), &SearchConfig::default())
                .unwrap()
                .estimate()
        };
        let all = probability(two_paths());
        for (variable, (d, v)) in [(1, (0, 0)), (2, (0, 1)), (3, (1, 0)), (4, (1, 1))] {
            let with = probability(two_paths_with(&[vec![variable]]));
            assert!(
                close(with / all, marginals[d][v]),
                "{variable}: {} {}",
                with / all,
                marginals[d][v]
            );
        }
    }

    /// A = {1: 0.4, 2: 0.3, 3: 0.3} times `a`, B = {4: 0.5, 5: 0.5} times `b`, C = {6: 0.3, 7: 0.7},
    /// and the clauses not 1, 8 <- 4, 6 and not 8. Preprocessing sets 1 to false and leaves A in
    /// no clause with two values. The formula holds iff A is not 1 and not both 4 and 6, so its
    /// weighted count is a * 0.6 * b * (1 - 0.5 * 0.3) = 0.51 a b (the weights are used as they
    /// are given, without normalising them).
    fn preprocessed_distribution(a: f64, b: f64) -> Arc<Problem> {
        let mut builder = ProblemBuilder::new();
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
            let value = circuit_of(&preprocessed_distribution(a, b)).value();
            assert!(close(0.51 * a * b, value), "{a} {b}: {value}");
        }
        // Compiled with normalised weights, the circuit still counts the weights it is given
        let circuit = circuit_of(&preprocessed_distribution(1.0, 1.0));
        let value = circuit
            .evaluate(&[vec![0.8, 0.6, 0.6], vec![1.5, 1.5], vec![0.3, 0.7]])
            .unwrap();
        assert!(close(0.51 * 2.0 * 3.0, value), "{value}");
    }

    #[test]
    fn an_unsatisfiable_problem_compiles_to_an_empty_circuit() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.5, 0.5]).unwrap();
        builder.add_clause(vec![3]).unwrap();
        builder.add_clause(vec![-3]).unwrap();
        let circuit = circuit_of(&Arc::new(builder.build()));
        assert_eq!(0.0, circuit.value());
        assert_eq!(0, circuit.number_nodes());
    }

    #[test]
    fn values_of_weight_1_stay_in_the_circuit() {
        // A = {1: 1, 2: 0}, B = {3: 0.4, 4: 0.6}, 5 <- 1, 3 and not 5. Preprocessing sets 2, of
        // weight 0, to false, and so 1 to true, of weight 1: the probability is 1 * (1 - 0.4) =
        // 0.6, and the circuit is that of A = 1. Evaluated with 0.3 for value 1, it gives
        // 0.3 * 0.6 = 0.18, if the leaf of value 1 is in it; the circuit gave 0.6 when a leaf of
        // weight 1 was left out.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![1.0, 0.0]).unwrap();
        builder.add_distribution(vec![0.4, 0.6]).unwrap();
        builder.add_clause(vec![5, -1, -3]).unwrap();
        builder.add_clause(vec![-5]).unwrap();
        let circuit = circuit_of(&Arc::new(builder.build()));
        assert!(close(0.6, circuit.value()));
        let reweighted = circuit.evaluate(&[vec![0.3, 0.0], vec![0.4, 0.6]]).unwrap();
        assert!(close(0.18, reweighted), "{reweighted}");
    }

    #[test]
    fn a_distribution_in_no_clause_stays_in_the_circuit() {
        // A = {1: 0.6, 2: 0.4, 3: 0}, B = {4: 0.5, 5: 0.5}, 6 <- 4 and not 6: A is in no clause,
        // and preprocessing removes its value 3, of weight 0, leaving it the mass 1. With the
        // weights of A changed to {0.5, 0.3, 0.2}, the circuit, compiled without value 3, gives
        // 0.5 * (0.5 + 0.3) = 0.4 if it kept the sum of the values of A, and 0.5 otherwise; and
        // with the weights of A doubled, 0.5 * 2 = 1.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.6, 0.4, 0.0]).unwrap();
        builder.add_distribution(vec![0.5, 0.5]).unwrap();
        builder.add_clause(vec![6, -4]).unwrap();
        builder.add_clause(vec![-6]).unwrap();
        let circuit = circuit_of(&Arc::new(builder.build()));
        let value = circuit
            .evaluate(&[vec![0.5, 0.3, 0.2], vec![0.5, 0.5]])
            .unwrap();
        assert!(close(0.4, value), "{value}");
        let value = circuit
            .evaluate(&[vec![1.2, 0.8, 0.0], vec![0.5, 0.5]])
            .unwrap();
        assert!(close(1.0, value), "{value}");
    }

    #[test]
    fn a_compilation_stopped_by_the_time_limit_is_an_error() {
        let problem = Arc::new(two_paths());
        let config = CompilationConfig::default().with_time_limit(0);
        assert!(matches!(
            compile(&problem, &config),
            Err(Error::TimeLimit(_))
        ));
    }
}
