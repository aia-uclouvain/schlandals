//! Solving a problem: bounds on the probability that its formula is satisfiable.
//!
//! # Meaning
//!
//! [`solve`] explores the problem with the configuration of a [`SearchConfig`] and returns a
//! [`Solution`]: a lower and an upper bound on the probability, and their geometric mean as an
//! estimate. Without an epsilon and without a time limit the bounds are equal, up to floating
//! point, and are the probability. With an epsilon the search stops as soon as
//! `upper <= lower * (1 + epsilon)^2`, so the estimate is within a factor `1 + epsilon` of the
//! probability. A time limit may stop it earlier, with looser bounds.
//!
//! Statistics of the run are written to the data log when one is enabled
//! ([`crate::diagnostics`]); the search never prints.
//!
//! # Design notes
//!
//! - **A configuration and a function, as in aicad.** [`SearchConfig`] is built from the default
//!   with the `with_*` methods and passed to [`solve`]; the solver itself is not public, so its
//!   internals can change without breaking callers.
//! - **Compilation is a setting.** With [`SearchConfig::with_compilation`] the search also builds
//!   an arithmetic circuit and the solution is the circuit's value; the circuit itself is not
//!   returned yet.
//!
//! # Example
//!
//! ```
//! use schlandals::modelling::ProblemBuilder;
//! use schlandals::search::{self, SearchConfig};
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
//! let solution = search::solve(&problem, &SearchConfig::default())?;
//! assert!((solution.estimate() - 0.38).abs() < 1e-9);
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

pub use crate::common::{Branching, Caching};

/// The settings of a search. Built from the default (exact search, no limit, the
/// [`Branching::MinInDegree`] heuristic and [`Caching::Hybrid`] keys) with the `with_*` methods:
/// `SearchConfig::default().with_epsilon(0.1).with_time_limit(60)`.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    branching: Branching,
    caching: Caching,
    epsilon: f64,
    time_limit: u64,
    memory_limit: u64,
    lds: bool,
    approximate_subproblems: bool,
    compilation: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            branching: Branching::MinInDegree,
            caching: Caching::Hybrid,
            epsilon: 0.0,
            time_limit: u64::MAX,
            memory_limit: u64::MAX,
            lds: false,
            approximate_subproblems: false,
            compilation: false,
        }
    }
}

impl SearchConfig {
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

    /// Stops as soon as the estimate is within a factor `1 + epsilon` of the probability. 0, the
    /// default, searches until the bounds meet.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Stops the search after `seconds` seconds.
    pub fn with_time_limit(mut self, seconds: u64) -> Self {
        self.time_limit = seconds;
        self
    }

    /// Empties the cache when the memory used goes above `megabytes`. Not applied when compiling.
    pub fn with_memory_limit(mut self, megabytes: u64) -> Self {
        self.memory_limit = megabytes;
        self
    }

    /// Explores with limited discrepancy search: iterations that allow more and more choices
    /// against the heuristic, each one tightening the bounds.
    pub fn with_lds(mut self, lds: bool) -> Self {
        self.lds = lds;
        self
    }

    /// Stops exploring a sub-problem as soon as its own bounds are within the epsilon.
    pub fn with_approximate_subproblems(mut self, approximate: bool) -> Self {
        self.approximate_subproblems = approximate;
        self
    }

    /// Also builds an arithmetic circuit during the search, and returns its value.
    pub fn with_compilation(mut self, compilation: bool) -> Self {
        self.compilation = compilation;
        self
    }
}

/// Bounds on the probability of a problem, found by [`solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solution {
    lower_bound: f64,
    upper_bound: f64,
}

impl Solution {
    /// A lower bound on the probability
    pub fn lower_bound(&self) -> f64 {
        self.lower_bound
    }

    /// An upper bound on the probability
    pub fn upper_bound(&self) -> f64 {
        self.upper_bound
    }

    /// The geometric mean of the bounds
    pub fn estimate(&self) -> f64 {
        (self.lower_bound * self.upper_bound).sqrt()
    }

    /// The smallest epsilon such that the estimate is within a factor `1 + epsilon` of any value
    /// between the bounds: `sqrt(upper / lower) - 1`, infinite when the lower bound is 0.
    pub fn epsilon(&self) -> f64 {
        if self.lower_bound > 0.0 {
            (self.upper_bound / self.lower_bound).sqrt() - 1.0
        } else {
            f64::INFINITY
        }
    }
}

/// Searches `problem` with the settings of `config` and returns bounds on its probability.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if the epsilon of `config` is negative or not finite.
pub fn solve(problem: &Arc<Problem>, config: &SearchConfig) -> Result<Solution> {
    if !(config.epsilon.is_finite() && config.epsilon >= 0.0) {
        return Err(Error::invalid_argument(format!(
            "epsilon: must be a finite number at least 0, got {}",
            config.epsilon
        )));
    }
    let mut state = SearchState::new(problem);
    let propagator = Propagator::new(&mut state);
    let component_extractor =
        ComponentExtractor::new(problem, CachingScheme::new(config.caching), &mut state);
    let solver = generic_solver(
        problem.clone(),
        state,
        component_extractor,
        propagator,
        config.branching,
        config.compilation,
        diagnostics::is_enabled(),
    );
    let parameters = SolverParameters::new(
        config.memory_limit,
        config.epsilon,
        config.time_limit,
        config.lds,
        config.approximate_subproblems,
    );
    let solution = match solver {
        GenericSolver::Search(mut solver) => solver.search(&parameters),
        GenericSolver::LogSearch(mut solver) => solver.search(&parameters),
        GenericSolver::Compiler(mut solver) => compile(solver.compile(&parameters), &parameters),
        GenericSolver::LogCompiler(mut solver) => compile(solver.compile(&parameters), &parameters),
    };
    let (lower_bound, upper_bound) = solution.bounds();
    Ok(Solution {
        lower_bound,
        upper_bound,
    })
}

/// Evaluates a compiled circuit and records the `compilation` event
fn compile(
    mut circuit: crate::ac::ac::Dac,
    parameters: &SolverParameters,
) -> crate::common::Solution {
    circuit.evaluate();
    data_log!(
        "compilation",
        nodes = circuit.number_nodes(),
        elapsed_s = parameters.elapsed().as_secs_f64(),
    );
    circuit.solution()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::two_paths;

    fn solution(lower_bound: f64, upper_bound: f64) -> Solution {
        Solution {
            lower_bound,
            upper_bound,
        }
    }

    #[test]
    fn the_estimate_is_the_geometric_mean_of_the_bounds() {
        let s = solution(0.25, 1.0);
        assert!((s.estimate() - 0.5).abs() < 1e-12);
        assert!((s.epsilon() - 1.0).abs() < 1e-12);
        assert_eq!(f64::INFINITY, solution(0.0, 0.5).epsilon());
    }

    #[test]
    fn the_settings_are_kept_by_the_builder() {
        let config = SearchConfig::default()
            .with_branching(Branching::MinOutDegree)
            .with_caching(Caching::OmitBinary)
            .with_epsilon(0.5)
            .with_time_limit(10)
            .with_memory_limit(100)
            .with_lds(true)
            .with_approximate_subproblems(true)
            .with_compilation(true);
        assert!(matches!(config.branching, Branching::MinOutDegree));
        assert!(matches!(config.caching, Caching::OmitBinary));
        assert_eq!(
            (0.5, 10, 100),
            (config.epsilon, config.time_limit, config.memory_limit)
        );
        assert!(config.lds && config.approximate_subproblems && config.compilation);
    }

    #[test]
    fn an_invalid_epsilon_is_refused() {
        let problem = Arc::new(two_paths());
        for epsilon in [-0.1, f64::NAN, f64::INFINITY] {
            let config = SearchConfig::default().with_epsilon(epsilon);
            assert!(matches!(
                solve(&problem, &config),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn search_and_compilation_give_the_probability() {
        // two_paths: the formula holds iff 6 <- 5, 3 does not fire, that is iff not (5 and 3).
        // 5 holds iff 1, or 2 and 4. With 3, the value 4 of the same distribution is false, so
        // 5 and 3 holds iff 1 and 3: P = 1 - P(1) * P(3) = 1 - 0.6 * 0.7 = 0.58.
        let problem = Arc::new(two_paths());
        for compilation in [false, true] {
            let config = SearchConfig::default().with_compilation(compilation);
            let s = solve(&problem, &config).unwrap();
            assert!((s.lower_bound() - 0.58).abs() < 1e-9, "{s:?}");
            assert!((s.upper_bound() - 0.58).abs() < 1e-9, "{s:?}");
        }
    }

    #[test]
    fn a_problem_can_be_solved_twice() {
        let problem = Arc::new(two_paths());
        let config = SearchConfig::default();
        assert_eq!(
            solve(&problem, &config).unwrap(),
            solve(&problem, &config).unwrap()
        );
    }
}
