//! The settings (`Branching`, `Caching`, `SearchConfig`, `CompilationConfig`) and the search
//! (`solve`, `Solution`)

use super::problem::Problem;
use super::{FromLn, SemiringName, labels, to_py};
use crate::common;
use crate::compilation;
use crate::search;
use crate::semiring::{LogProbability, MaxLogProbability, OrderedSemiring};
use pyo3::prelude::*;

/// The heuristic that chooses the distribution to branch on
#[pyclass(module = "schlandals", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Branching {
    /// A clause with the fewest active parents in the implication graph, then the most active
    /// children, then the first in the problem
    #[pyo3(name = "MIN_IN_DEGREE")]
    MinInDegree,
    /// A clause with the fewest active children, then the most active parents, then the first
    #[pyo3(name = "MIN_OUT_DEGREE")]
    MinOutDegree,
    /// The distribution of smallest rank in an order of the existential variables with a small
    /// frontier, found by beam search from the roots (on a graph, a sweep from the source)
    #[pyo3(name = "BEAM_FRONTIER")]
    BeamFrontier,
}

impl From<Branching> for common::Branching {
    fn from(branching: Branching) -> Self {
        match branching {
            Branching::MinInDegree => common::Branching::MinInDegree,
            Branching::MinOutDegree => common::Branching::MinOutDegree,
            Branching::BeamFrontier => common::Branching::BeamFrontier,
        }
    }
}

/// How the sub-problems are identified in the cache
#[pyclass(module = "schlandals", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Caching {
    /// The variables and the clauses of the sub-problem
    #[pyo3(name = "HYBRID")]
    Hybrid,
    /// As `HYBRID`, without the binary clauses
    #[pyo3(name = "OMIT_BINARY")]
    OmitBinary,
    /// As `HYBRID`, without some clauses that the variables imply
    #[pyo3(name = "OMIT_IMPLICIT")]
    OmitImplicit,
}

impl From<Caching> for common::Caching {
    fn from(caching: Caching) -> Self {
        match caching {
            Caching::Hybrid => common::Caching::Hybrid,
            Caching::OmitBinary => common::Caching::OmitBinary,
            Caching::OmitImplicit => common::Caching::OmitImplicit,
        }
    }
}

/// The settings of a search (see `schlandals::search::SearchConfig`): the heuristic, the
/// caching, the epsilon of the approximation (0 for the exact count), a time limit in seconds
/// and a memory limit of the cache in megabytes (`None` for none), limited discrepancy search, the
/// approximation of the sub-problems and clause learning
#[pyclass(module = "schlandals", frozen, get_all, from_py_object)]
#[derive(Clone)]
pub(super) struct SearchConfig {
    branching: Branching,
    caching: Caching,
    epsilon: f64,
    time_limit: Option<u64>,
    memory_limit: Option<u64>,
    lds: bool,
    approximate_subproblems: bool,
    clause_learning: bool,
}

#[pymethods]
impl SearchConfig {
    #[new]
    #[pyo3(signature = (*, branching=Branching::MinInDegree, caching=Caching::Hybrid,
        epsilon=0.0, time_limit=None, memory_limit=None, lds=false,
        approximate_subproblems=false, clause_learning=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        branching: Branching,
        caching: Caching,
        epsilon: f64,
        time_limit: Option<u64>,
        memory_limit: Option<u64>,
        lds: bool,
        approximate_subproblems: bool,
        clause_learning: bool,
    ) -> Self {
        Self {
            branching,
            caching,
            epsilon,
            time_limit,
            memory_limit,
            lds,
            approximate_subproblems,
            clause_learning,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchConfig(branching=Branching.{}, caching=Caching.{}, epsilon={}, \
             time_limit={}, memory_limit={}, lds={}, approximate_subproblems={}, \
             clause_learning={})",
            self.branching.name(),
            self.caching.name(),
            self.epsilon,
            py_option(self.time_limit),
            py_option(self.memory_limit),
            py_bool(self.lds),
            py_bool(self.approximate_subproblems),
            py_bool(self.clause_learning)
        )
    }
}

/// `value` as Python writes it
fn py_option(value: Option<u64>) -> String {
    value.map_or("None".to_string(), |v| v.to_string())
}

/// `value` as Python writes it
fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

impl Branching {
    fn name(self) -> &'static str {
        match self {
            Branching::MinInDegree => "MIN_IN_DEGREE",
            Branching::MinOutDegree => "MIN_OUT_DEGREE",
            Branching::BeamFrontier => "BEAM_FRONTIER",
        }
    }
}

impl Caching {
    fn name(self) -> &'static str {
        match self {
            Caching::Hybrid => "HYBRID",
            Caching::OmitBinary => "OMIT_BINARY",
            Caching::OmitImplicit => "OMIT_IMPLICIT",
        }
    }
}

impl From<&SearchConfig> for search::SearchConfig {
    fn from(c: &SearchConfig) -> Self {
        let mut config = search::SearchConfig::default()
            .with_branching(c.branching.into())
            .with_caching(c.caching.into())
            .with_epsilon(c.epsilon)
            .with_lds(c.lds)
            .with_approximate_subproblems(c.approximate_subproblems)
            .with_clause_learning(c.clause_learning);
        if let Some(seconds) = c.time_limit {
            config = config.with_time_limit(seconds);
        }
        if let Some(megabytes) = c.memory_limit {
            config = config.with_memory_limit(megabytes);
        }
        config
    }
}

/// The settings of a compilation (see `schlandals::compilation::CompilationConfig`): as those of
/// a search, without the memory limit
#[pyclass(module = "schlandals", frozen, get_all, from_py_object)]
#[derive(Clone)]
pub(super) struct CompilationConfig {
    branching: Branching,
    caching: Caching,
    epsilon: f64,
    time_limit: Option<u64>,
    lds: bool,
    approximate_subproblems: bool,
    clause_learning: bool,
}

#[pymethods]
impl CompilationConfig {
    #[new]
    #[pyo3(signature = (*, branching=Branching::MinInDegree, caching=Caching::Hybrid,
        epsilon=0.0, time_limit=None, lds=false, approximate_subproblems=false,
        clause_learning=false))]
    fn new(
        branching: Branching,
        caching: Caching,
        epsilon: f64,
        time_limit: Option<u64>,
        lds: bool,
        approximate_subproblems: bool,
        clause_learning: bool,
    ) -> Self {
        Self {
            branching,
            caching,
            epsilon,
            time_limit,
            lds,
            approximate_subproblems,
            clause_learning,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CompilationConfig(branching=Branching.{}, caching=Caching.{}, epsilon={}, \
             time_limit={}, lds={}, approximate_subproblems={}, clause_learning={})",
            self.branching.name(),
            self.caching.name(),
            self.epsilon,
            py_option(self.time_limit),
            py_bool(self.lds),
            py_bool(self.approximate_subproblems),
            py_bool(self.clause_learning)
        )
    }
}

impl From<&CompilationConfig> for compilation::CompilationConfig {
    fn from(c: &CompilationConfig) -> Self {
        let mut config = compilation::CompilationConfig::default()
            .with_branching(c.branching.into())
            .with_caching(c.caching.into())
            .with_epsilon(c.epsilon)
            .with_lds(c.lds)
            .with_approximate_subproblems(c.approximate_subproblems)
            .with_clause_learning(c.clause_learning);
        if let Some(seconds) = c.time_limit {
            config = config.with_time_limit(seconds);
        }
        config
    }
}

/// The bounds on the count of a problem found by a search: the lower one rounded down and the
/// upper one rounded up, as counts (`lower`, `upper`) and as their logarithms (`log_lower`,
/// `log_upper`). The estimate is their geometric mean, within a factor `1 + epsilon` of the
/// count.
#[pyclass(module = "schlandals", frozen)]
pub(super) struct Solution {
    log_lower: f64,
    log_upper: f64,
}

impl Solution {
    fn of<S: FromLn + OrderedSemiring>(solution: &search::Solution<S>) -> Self {
        Self {
            log_lower: solution.lower().ln(),
            log_upper: solution.upper().ln(),
        }
    }
}

#[pymethods]
impl Solution {
    /// The lower bound, rounded down
    #[getter]
    fn lower(&self) -> f64 {
        LogProbability::from_ln(self.log_lower).to_linear_down()
    }

    /// The upper bound, rounded up
    #[getter]
    fn upper(&self) -> f64 {
        LogProbability::from_ln(self.log_upper).to_linear_up()
    }

    /// The logarithm of the lower bound
    #[getter]
    fn log_lower(&self) -> f64 {
        self.log_lower
    }

    /// The logarithm of the upper bound
    #[getter]
    fn log_upper(&self) -> f64 {
        self.log_upper
    }

    /// The logarithm of the estimate: the mean of the logarithms of the bounds, minus infinity if
    /// the lower bound is 0
    #[getter]
    fn log_estimate(&self) -> f64 {
        if self.log_lower == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else {
            (self.log_lower + self.log_upper) / 2.0
        }
    }

    /// The estimate: the geometric mean of the bounds
    #[getter]
    fn estimate(&self) -> f64 {
        self.log_estimate().exp()
    }

    /// The epsilon the bounds guarantee: the estimate is within a factor `1 + epsilon` of the
    /// count (infinite if the lower bound is 0)
    #[getter]
    fn epsilon(&self) -> f64 {
        if self.log_lower == f64::NEG_INFINITY {
            f64::INFINITY
        } else {
            ((self.log_upper - self.log_lower) / 2.0).exp_m1()
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Solution(lower={}, upper={}, estimate={})",
            self.lower(),
            self.upper(),
            self.estimate()
        )
    }
}

/// Bounds on the count of `problem` (see `schlandals::search::solve`), its values weighted by
/// `weights` or by `log_weights` (one list per distribution, exactly one of the two), in the
/// semiring `"probability"` (the probability of the problem) or `"max"` (the weight of its most
/// probable model). Releases the global interpreter lock while it searches.
#[pyfunction]
#[pyo3(signature = (problem, weights=None, *, log_weights=None, config=None, semiring="probability"))]
fn solve(
    py: Python<'_>,
    problem: &Problem,
    weights: Option<Vec<Vec<f64>>>,
    log_weights: Option<Vec<Vec<f64>>>,
    config: Option<SearchConfig>,
    semiring: &str,
) -> PyResult<Solution> {
    let config: search::SearchConfig = config.as_ref().map(Into::into).unwrap_or_default();
    let problem = problem.0.clone();
    match SemiringName::parse(semiring)? {
        SemiringName::Probability => {
            let labels = labels::<LogProbability>(&problem, weights, log_weights)?;
            let solution = py
                .detach(|| search::solve(&problem, &labels, &config))
                .map_err(to_py)?;
            Ok(Solution::of(&solution))
        }
        SemiringName::Max => {
            let labels = labels::<MaxLogProbability>(&problem, weights, log_weights)?;
            let solution = py
                .detach(|| search::solve(&problem, &labels, &config))
                .map_err(to_py)?;
            Ok(Solution::of(&solution))
        }
    }
}

/// The measures of the primal graph of `problem` after preprocessing (see
/// `schlandals::structure`), as a dict from their names to their values, `None` if preprocessing
/// finds the problem unsatisfiable. The weights (one list per distribution, `weights` or
/// `log_weights`, exactly one of the two) are those of `solve`: preprocessing uses them only to
/// check the problem. Releases the global interpreter lock while it measures.
#[pyfunction]
#[pyo3(signature = (problem, weights=None, *, log_weights=None))]
fn structure(
    py: Python<'_>,
    problem: &Problem,
    weights: Option<Vec<Vec<f64>>>,
    log_weights: Option<Vec<Vec<f64>>>,
) -> PyResult<Option<std::collections::BTreeMap<&'static str, usize>>> {
    let problem = problem.0.clone();
    let labels = labels::<LogProbability>(&problem, weights, log_weights)?;
    let measured = py
        .detach(|| crate::structure::structure(&problem, &labels))
        .map_err(to_py)?;
    Ok(measured.map(|s| {
        std::collections::BTreeMap::from([
            ("distributions", s.distributions),
            ("existential_variables", s.existential_variables),
            ("clauses", s.clauses),
            ("sweep_width", s.sweep_width),
        ])
    }))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Branching>()?;
    m.add_class::<Caching>()?;
    m.add_class::<SearchConfig>()?;
    m.add_class::<CompilationConfig>()?;
    m.add_class::<Solution>()?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(structure, m)?)?;
    Ok(())
}
