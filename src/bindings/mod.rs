//! The Python bindings: the extension module `schlandals._schlandals`, which the Python package
//! of `python/` re-exports. Built by maturin with the feature `python` (see `pyproject.toml`).
//!
//! The bindings only convert: every Python class wraps the Rust type of the same name and every
//! function calls the Rust one, with the same names in snake case and the same defaults. The
//! differences come from Python:
//!
//! - the semiring of a computation is chosen by name (`"probability"` or `"max"`), since Python
//!   cannot name a Rust type;
//! - weights are given either as `weights` (probabilities) or as `log_weights` (their
//!   logarithms), as lists of lists, one per distribution;
//! - counts are returned as floats, as probabilities or, with `log=True`, as their logarithms;
//! - the errors of the crate ([`crate::Error`]) are Python exceptions: `InvalidProblemError` and
//!   `InvalidArgumentError` (subclasses of `ValueError`), `IncompleteError` (a subclass of
//!   `RuntimeError`) and `OSError`;
//! - searches and compilations release the global interpreter lock, so that Python threads can
//!   run them in parallel.

mod circuit;
mod learning;
mod problem;
mod search;

use crate::error::Error;
use crate::modelling::{Labels, Problem};
use crate::semiring::{FromWeight, LogProbability, MaxLogProbability};
use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

create_exception!(
    _schlandals,
    InvalidProblemError,
    PyValueError,
    "The problem cannot be handled by the solver: an empty distribution, a clause that is not a \
     Horn clause, a negative weight, ... The message names what is wrong."
);
create_exception!(
    _schlandals,
    InvalidArgumentError,
    PyValueError,
    "An argument is not one the function accepts. The message names the argument and says what \
     is wrong with it."
);
create_exception!(
    _schlandals,
    IncompleteError,
    PyRuntimeError,
    "A computation stopped before giving the result it was asked for, as an exact circuit of a \
     compilation stopped by its time limit."
);

/// The Python exception of an error of the crate
fn to_py(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::InvalidProblem(_) => InvalidProblemError::new_err(message),
        Error::InvalidArgument(_) => InvalidArgumentError::new_err(message),
        Error::Incomplete(_) => IncompleteError::new_err(message),
        Error::Io { .. } => PyOSError::new_err(message),
    }
}

/// The semirings a computation can be done in, by their Python names
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemiringName {
    Probability,
    Max,
}

impl SemiringName {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "probability" => Ok(Self::Probability),
            "max" => Ok(Self::Max),
            _ => Err(InvalidArgumentError::new_err(format!(
                "semiring: must be \"probability\" or \"max\", got \"{name}\""
            ))),
        }
    }
}

/// A semiring whose labels can be given by their logarithms
trait FromLn: FromWeight {
    fn from_ln(ln: f64) -> Self;
    fn ln(&self) -> f64;
}

impl FromLn for LogProbability {
    fn from_ln(ln: f64) -> Self {
        LogProbability::from_ln(ln)
    }

    fn ln(&self) -> f64 {
        LogProbability::ln(*self)
    }
}

impl FromLn for MaxLogProbability {
    fn from_ln(ln: f64) -> Self {
        MaxLogProbability::from_ln(ln)
    }

    fn ln(&self) -> f64 {
        MaxLogProbability::ln(*self)
    }
}

/// The labels of `problem` in the semiring `S`: from `weights`, or from `log_weights`, exactly
/// one of them given
fn labels<S: FromLn>(
    problem: &Problem,
    weights: Option<Vec<Vec<f64>>>,
    log_weights: Option<Vec<Vec<f64>>>,
) -> PyResult<Labels<S>> {
    match (weights, log_weights) {
        (Some(weights), None) => Labels::from_weights(problem, &weights).map_err(to_py),
        (None, Some(log_weights)) => {
            if let Some((d, ln)) = log_weights.iter().enumerate().find_map(|(d, l)| {
                l.iter()
                    .find(|x| x.is_nan() || **x == f64::INFINITY)
                    .map(|x| (d, *x))
            }) {
                return Err(InvalidArgumentError::new_err(format!(
                    "log_weights: distribution {d} has a logarithm that is not a number or not finite \
                     above ({ln})"
                )));
            }
            let labels = log_weights
                .into_iter()
                .map(|d| d.into_iter().map(S::from_ln).collect())
                .collect();
            Labels::new(problem, labels).map_err(to_py)
        }
        _ => Err(InvalidArgumentError::new_err(
            "weights, log_weights: give exactly one of them",
        )),
    }
}

/// A count of the semiring as a float: its logarithm if `log`, else the value
fn as_float<S: FromLn>(count: &S, log: bool) -> f64 {
    if log { count.ln() } else { count.ln().exp() }
}

/// Sets the number of threads of the worker pool that compiles and evaluates the queries of the
/// learning (see `schlandals::parallel`)
#[pyfunction]
fn set_num_threads(n: usize) {
    crate::parallel::set_num_threads(n);
}

/// The number of threads of the worker pool
#[pyfunction]
fn num_threads() -> usize {
    crate::parallel::num_threads()
}

/// Records the statistics of the following runs to `path`, as JSON lines (see
/// `schlandals::diagnostics`); with `None`, stops recording
#[pyfunction]
#[pyo3(signature = (path))]
fn set_data_log(path: Option<std::path::PathBuf>) -> PyResult<()> {
    match path {
        Some(path) => {
            crate::diagnostics::disable();
            crate::diagnostics::enable(&path).map_err(to_py)
        }
        None => {
            crate::diagnostics::disable();
            Ok(())
        }
    }
}

/// The extension module
#[pymodule]
fn _schlandals(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("InvalidProblemError", py.get_type::<InvalidProblemError>())?;
    m.add(
        "InvalidArgumentError",
        py.get_type::<InvalidArgumentError>(),
    )?;
    m.add("IncompleteError", py.get_type::<IncompleteError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_data_log, m)?)?;
    problem::register(m)?;
    search::register(m)?;
    circuit::register(m)?;
    learning::register(m)?;
    Ok(())
}
