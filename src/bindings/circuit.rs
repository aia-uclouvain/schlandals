//! The compilation (`compile`, `Compilation`) and the arithmetic circuits (`Circuit`)

use super::problem::Problem;
use super::search::CompilationConfig;
use super::{FromLn, IncompleteError, SemiringName, as_float, labels, to_py};
use crate::ac::ArithmeticCircuit;
use crate::compilation;
use crate::semiring::{LogProbability, MaxLogProbability, Rounding};
use pyo3::prelude::*;
use std::sync::Arc;

/// Which circuit of a compilation a `Circuit` is
#[derive(Clone, Copy)]
enum Part {
    Lower,
    Upper,
}

/// The circuits of a compiled problem: the exact one, or, when the compilation stopped before
/// the end, the circuits of a lower and of an upper bound (see `schlandals::compilation`)
#[pyclass(module = "schlandals", frozen)]
pub(super) struct Compilation(pub(super) Arc<compilation::Compilation>);

#[pymethods]
impl Compilation {
    /// Whether the compilation is exact: its two circuits are then the same
    #[getter]
    fn is_exact(&self) -> bool {
        matches!(*self.0, compilation::Compilation::Exact(_))
    }

    /// The exact circuit; raises `IncompleteError` if the compilation gave bounds
    #[getter]
    fn exact(&self) -> PyResult<Circuit> {
        if self.is_exact() {
            Ok(self.circuit(Part::Lower))
        } else {
            Err(IncompleteError::new_err(
                "the compilation stopped before the end: it has a lower and an upper circuit, \
                 not an exact one",
            ))
        }
    }

    /// The circuit of the lower bound (the exact one for an exact compilation)
    #[getter]
    fn lower(&self) -> Circuit {
        self.circuit(Part::Lower)
    }

    /// The circuit of the upper bound (the exact one for an exact compilation)
    #[getter]
    fn upper(&self) -> Circuit {
        self.circuit(Part::Upper)
    }

    /// A most probable model for the weights `weights` or `log_weights`, decoded from the lower
    /// circuit: the value of each distribution (numbered from 0), or `None` if no model has a
    /// weight above 0 (see `schlandals::compilation::Compilation::best_model`)
    #[pyo3(signature = (weights=None, *, log_weights=None))]
    fn best_model(
        &self,
        weights: Option<Vec<Vec<f64>>>,
        log_weights: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Option<Vec<usize>>> {
        self.lower().best_model(weights, log_weights)
    }

    fn __repr__(&self) -> String {
        match &*self.0 {
            compilation::Compilation::Exact(c) => {
                format!("Compilation(exact, nodes={})", c.number_nodes())
            }
            compilation::Compilation::Bounds { lower, upper } => format!(
                "Compilation(bounds, lower nodes={}, upper nodes={})",
                lower.number_nodes(),
                upper.number_nodes()
            ),
        }
    }
}

impl Compilation {
    fn circuit(&self, part: Part) -> Circuit {
        Circuit {
            compilation: self.0.clone(),
            part,
        }
    }
}

/// An arithmetic circuit of a compilation, evaluated for any weights of the values of its
/// problem (see `schlandals::ac`)
#[pyclass(module = "schlandals", frozen)]
pub(super) struct Circuit {
    compilation: Arc<compilation::Compilation>,
    part: Part,
}

impl Circuit {
    fn get(&self) -> &ArithmeticCircuit {
        match self.part {
            Part::Lower => self.compilation.lower(),
            Part::Upper => self.compilation.upper(),
        }
    }

    /// The labels of the circuit's problem for the given weights. The problem is not kept by the
    /// circuit: its shape is that of the labels it was compiled with.
    fn labels<S: FromLn>(
        &self,
        weights: Option<Vec<Vec<f64>>>,
        log_weights: Option<Vec<Vec<f64>>>,
    ) -> PyResult<crate::modelling::Labels<S>> {
        let shape = self.get().labels().shape();
        let mut builder = crate::modelling::ProblemBuilder::new();
        for size in shape {
            builder.add_distribution(size).map_err(to_py)?;
        }
        labels(&builder.build(), weights, log_weights)
    }
}

#[pymethods]
impl Circuit {
    /// The number of nodes
    #[getter]
    fn number_nodes(&self) -> usize {
        self.get().number_nodes()
    }

    /// The count of the circuit for the weights it was compiled with, as a probability (its
    /// logarithm if `log`)
    #[pyo3(signature = (*, log=false))]
    fn value(&self, log: bool) -> f64 {
        as_float(self.get().value(), log)
    }

    /// The count of the circuit for the weights `weights` or `log_weights`, in the semiring
    /// `"probability"` or `"max"`, rounded to nearest: a float, its logarithm if `log`
    #[pyo3(signature = (weights=None, *, log_weights=None, semiring="probability", log=false))]
    fn evaluate(
        &self,
        weights: Option<Vec<Vec<f64>>>,
        log_weights: Option<Vec<Vec<f64>>>,
        semiring: &str,
        log: bool,
    ) -> PyResult<f64> {
        match SemiringName::parse(semiring)? {
            SemiringName::Probability => {
                let labels = self.labels::<LogProbability>(weights, log_weights)?;
                let count = self.get().evaluate(&labels).map_err(to_py)?;
                Ok(as_float(&count, log))
            }
            SemiringName::Max => {
                let labels = self.labels::<MaxLogProbability>(weights, log_weights)?;
                let count = self.get().evaluate(&labels).map_err(to_py)?;
                Ok(as_float(&count, log))
            }
        }
    }

    /// The probability of the circuit for the weights `weights` or `log_weights`, rounded down
    /// for the circuit of a lower bound and up for that of an upper bound: a bound on the
    /// probability of the problem, despite the rounding (its logarithm if `log`)
    #[pyo3(signature = (weights=None, *, log_weights=None, log=false))]
    fn evaluate_bound(
        &self,
        weights: Option<Vec<Vec<f64>>>,
        log_weights: Option<Vec<Vec<f64>>>,
        log: bool,
    ) -> PyResult<f64> {
        let labels = self.labels::<LogProbability>(weights, log_weights)?;
        let count = self.get().evaluate_bound(&labels).map_err(to_py)?;
        Ok(if log {
            count.ln()
        } else {
            match self.get().rounding() {
                Rounding::Down => count.to_linear_down(),
                Rounding::Up => count.to_linear_up(),
                Rounding::Nearest => count.to_linear(),
            }
        })
    }

    /// The count of the circuit for the weights `weights` or `log_weights`, and the outside value
    /// of each value of each distribution (0 for the values not in the circuit), in the semiring
    /// `"probability"` or `"max"`, rounded to nearest. For probabilities, the outside value of a
    /// value is the derivative of the count in its weight; for `"max"`, the weight of the best
    /// model that chooses it, divided by its weight. Floats, their logarithms if `log`.
    #[pyo3(signature = (weights=None, *, log_weights=None, semiring="probability", log=false))]
    fn outside(
        &self,
        weights: Option<Vec<Vec<f64>>>,
        log_weights: Option<Vec<Vec<f64>>>,
        semiring: &str,
        log: bool,
    ) -> PyResult<(f64, Vec<Vec<f64>>)> {
        fn floats<S: FromLn>(
            (count, outside): (S, Vec<Vec<S>>),
            log: bool,
        ) -> (f64, Vec<Vec<f64>>) {
            let outside = outside
                .iter()
                .map(|d| d.iter().map(|o| as_float(o, log)).collect())
                .collect();
            (as_float(&count, log), outside)
        }
        match SemiringName::parse(semiring)? {
            SemiringName::Probability => {
                let labels = self.labels::<LogProbability>(weights, log_weights)?;
                Ok(floats(self.get().outside(&labels).map_err(to_py)?, log))
            }
            SemiringName::Max => {
                let labels = self.labels::<MaxLogProbability>(weights, log_weights)?;
                Ok(floats(self.get().outside(&labels).map_err(to_py)?, log))
            }
        }
    }

    /// A model of the circuit of the largest weight for `weights` or `log_weights`: the value of
    /// each distribution (numbered from 0), or `None` if every model has weight 0 (see
    /// `schlandals::ac::ArithmeticCircuit::best_model`)
    #[pyo3(signature = (weights=None, *, log_weights=None))]
    fn best_model(
        &self,
        weights: Option<Vec<Vec<f64>>>,
        log_weights: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let labels = self.labels::<MaxLogProbability>(weights, log_weights)?;
        self.get().best_model(&labels).map_err(to_py)
    }

    /// The circuit in the DOT language of Graphviz
    fn to_dot(&self) -> String {
        self.get().to_dot()
    }

    fn __repr__(&self) -> String {
        format!("Circuit(nodes={})", self.get().number_nodes())
    }
}

/// Compiles `problem` into arithmetic circuits (see `schlandals::compilation::compile`), its
/// values weighted by `weights` or by `log_weights` (one list per distribution, exactly one of
/// the two). The weights decide the structure of the circuits (the values of weight 0 are not in
/// them), and the circuits are then evaluated for any weights. Releases the global interpreter
/// lock while it compiles.
#[pyfunction]
#[pyo3(signature = (problem, weights=None, *, log_weights=None, config=None))]
fn compile(
    py: Python<'_>,
    problem: &Problem,
    weights: Option<Vec<Vec<f64>>>,
    log_weights: Option<Vec<Vec<f64>>>,
    config: Option<CompilationConfig>,
) -> PyResult<Compilation> {
    let config: compilation::CompilationConfig =
        config.as_ref().map(Into::into).unwrap_or_default();
    let problem = problem.0.clone();
    let labels = labels::<LogProbability>(&problem, weights, log_weights)?;
    let compiled = py
        .detach(|| compilation::compile(&problem, &labels, &config))
        .map_err(to_py)?;
    Ok(Compilation(Arc::new(compiled)))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Compilation>()?;
    m.add_class::<Circuit>()?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    Ok(())
}
