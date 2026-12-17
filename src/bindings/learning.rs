//! `Queries`: queries compiled once and evaluated, with their derivatives, for the weights a
//! neural network gives (see `schlandals::learning`). The PyTorch layer of
//! `python/schlandals/torch.py` is built on it.

use super::circuit::Compilation;
use super::problem::Problem;
use super::search::CompilationConfig;
use super::{InvalidArgumentError, labels, to_py};
use crate::compilation;
use crate::learning;
use crate::modelling::Labels;
use crate::semiring::LogProbability;
use pyo3::prelude::*;
use std::sync::Arc;

/// The log-values of the evaluated queries (lower, upper), and the shares of the lower and of the
/// upper circuit of each: `shares[i][d][v]` is the derivative of the log-value in the log-weight
/// of the value `v` of the distribution `d`
type Forward = (Vec<(f64, f64)>, Vec<Vec<Vec<f64>>>, Vec<Vec<Vec<f64>>>);

/// Queries compiled once, evaluated for log-weights given per query: the logarithm of the count
/// of each query, as a lower and an upper bound (equal for an exactly compiled query), and its
/// derivatives in the log-weights (see `schlandals::learning`)
#[pyclass(module = "schlandals", frozen)]
pub(super) struct Queries(learning::Queries);

#[pymethods]
impl Queries {
    /// Compiles each problem of `problems`, its values weighted by its entry of `weights` or of
    /// `log_weights` (exactly one of the two, one entry per problem), with the settings of
    /// `config`, on the worker pool. The weights decide the structure of the circuits: a value of
    /// weight 0 is not in them, whatever the weights given to `forward`. Releases the global
    /// interpreter lock while it compiles.
    #[new]
    #[pyo3(signature = (problems, weights=None, *, log_weights=None, config=None))]
    fn new(
        py: Python<'_>,
        problems: Vec<PyRef<'_, Problem>>,
        weights: Option<Vec<Vec<Vec<f64>>>>,
        log_weights: Option<Vec<Vec<Vec<f64>>>>,
        config: Option<CompilationConfig>,
    ) -> PyResult<Self> {
        let config: compilation::CompilationConfig =
            config.as_ref().map(Into::into).unwrap_or_default();
        let problems = problems.iter().map(|p| p.0.clone()).collect::<Vec<_>>();
        let count = |given: usize| -> PyResult<()> {
            if given == problems.len() {
                Ok(())
            } else {
                Err(InvalidArgumentError::new_err(format!(
                    "weights: one entry per problem is needed, got {given} for {} problems",
                    problems.len()
                )))
            }
        };
        let labels: Vec<Labels<LogProbability>> = match (weights, log_weights) {
            (Some(weights), None) => {
                count(weights.len())?;
                problems
                    .iter()
                    .zip(weights)
                    .map(|(p, w)| labels(p, Some(w), None))
                    .collect::<PyResult<_>>()?
            }
            (None, Some(log_weights)) => {
                count(log_weights.len())?;
                problems
                    .iter()
                    .zip(log_weights)
                    .map(|(p, w)| labels(p, None, Some(w)))
                    .collect::<PyResult<_>>()?
            }
            _ => {
                return Err(InvalidArgumentError::new_err(
                    "weights, log_weights: give exactly one of them",
                ));
            }
        };
        let queries = py
            .detach(|| learning::Queries::compile(&problems, &labels, &config))
            .map_err(to_py)?;
        Ok(Self(queries))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The circuits of the query `query`
    fn compilation(&self, query: usize) -> PyResult<Compilation> {
        if query >= self.0.len() {
            return Err(InvalidArgumentError::new_err(format!(
                "query: index {query} is not that of one of the {} queries",
                self.0.len()
            )));
        }
        Ok(Compilation(Arc::new(self.0.compilation(query).clone())))
    }

    /// The evaluation of queries for their log-weights, on the worker pool: of every query, with
    /// `log_weights[q]` for the query `q`, or, with `queries`, of the queries of these indexes
    /// (in their order, with repetitions), with `log_weights[i]` for the query `queries[i]`. An
    /// entry gives the log-weights of each value of each distribution of its query, minus
    /// infinity for a weight of 0.
    ///
    /// Returns the log-values, a pair (lower, upper) per evaluated query, and the shares of the
    /// lower and of the upper circuits: `shares[i][d][v]` is the derivative of the log-value of
    /// the `i`-th evaluated query in the log-weight of the value `v` of its distribution `d`.
    /// Releases the global interpreter lock while it evaluates.
    #[pyo3(signature = (log_weights, queries=None))]
    fn forward(
        &self,
        py: Python<'_>,
        log_weights: Vec<Vec<Vec<f64>>>,
        queries: Option<Vec<usize>>,
    ) -> PyResult<Forward> {
        let evaluations = py
            .detach(|| match &queries {
                Some(queries) => self.0.forward_queries(queries, &log_weights),
                None => self.0.forward(&log_weights),
            })
            .map_err(to_py)?;
        let mut values = Vec::with_capacity(evaluations.len());
        let mut lower = Vec::with_capacity(evaluations.len());
        let mut upper = Vec::with_capacity(evaluations.len());
        for evaluation in evaluations {
            values.push((evaluation.lower.log_value, evaluation.upper.log_value));
            lower.push(evaluation.lower.shares);
            upper.push(evaluation.upper.shares);
        }
        Ok((values, lower, upper))
    }

    fn __repr__(&self) -> String {
        format!("Queries({})", self.0.len())
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Queries>()?;
    Ok(())
}
