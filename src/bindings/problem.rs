//! `Problem` and `ProblemBuilder`

use super::to_py;
use crate::modelling;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use std::sync::Arc;

/// A problem: distributions, and Horn clauses over their values and existential variables.
/// Built with a `ProblemBuilder`, or read from a file (`schlandals.read`); it does not change
/// afterwards.
#[pyclass(module = "schlandals", frozen)]
pub(super) struct Problem(pub(super) Arc<modelling::Problem>);

#[pymethods]
impl Problem {
    /// The number of clauses
    #[getter]
    fn number_clauses(&self) -> usize {
        self.0.number_clauses()
    }

    /// The number of variables, values of the distributions included
    #[getter]
    fn number_variables(&self) -> usize {
        self.0.number_variables()
    }

    /// The number of distributions
    #[getter]
    fn number_distributions(&self) -> usize {
        self.0.number_distributions()
    }

    /// The number of values of each distribution, in the order of the input
    #[getter]
    fn domain_sizes(&self) -> Vec<usize> {
        self.0.domain_sizes()
    }

    fn __repr__(&self) -> String {
        format!(
            "Problem(distributions={}, variables={}, clauses={})",
            self.0.number_distributions(),
            self.0.number_variables(),
            self.0.number_clauses()
        )
    }
}

/// Collects the distributions and clauses of a problem, checking each one, and builds it.
///
/// Variables are declared before the clauses name them, and numbered from 1 in the order of
/// their declaration: `add_distribution` declares the values of a distribution and
/// `add_existential_variable` (or `add_existential_variables`) existential ones, in any order,
/// each returning the variables it declares. A clause is a list of non-zero declared variables,
/// negated for a negative literal, with at most one positive literal (a Horn clause).
/// `build` can be called several times, for instance to build problems that share all but their
/// last clauses.
#[pyclass(module = "schlandals")]
pub(super) struct ProblemBuilder(modelling::ProblemBuilder);

#[pymethods]
impl ProblemBuilder {
    /// A builder without distribution or clause; `seed` seeds the hash values of the variables
    /// and clauses
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(seed: Option<u64>) -> Self {
        let builder = modelling::ProblemBuilder::new();
        Self(match seed {
            Some(seed) => builder.with_seed(seed),
            None => builder,
        })
    }

    /// Declares a distribution of `values` values and returns their variables, the next ones, as
    /// a `range`. Raises `InvalidProblemError` if it has no value.
    fn add_distribution<'py>(
        &mut self,
        py: Python<'py>,
        values: usize,
    ) -> PyResult<Bound<'py, PyRange>> {
        let variables = self.0.add_distribution(values).map_err(to_py)?;
        PyRange::new(py, variables.start, variables.end)
    }

    /// Declares an existential variable and returns it, the next variable
    fn add_existential_variable(&mut self) -> isize {
        self.0.add_existential_variable()
    }

    /// Declares `number` existential variables and returns them, the next variables, as a
    /// `range`
    fn add_existential_variables<'py>(
        &mut self,
        py: Python<'py>,
        number: usize,
    ) -> PyResult<Bound<'py, PyRange>> {
        let variables = self.0.add_existential_variables(number);
        PyRange::new(py, variables.start, variables.end)
    }

    /// Adds a clause, a list of signed declared variables. Raises `InvalidProblemError` if it is
    /// empty, contains 0, names a variable that is not declared, or is not a Horn clause.
    fn add_clause(&mut self, literals: Vec<isize>) -> PyResult<()> {
        self.0.add_clause(literals).map_err(to_py)
    }

    /// The problem of the distributions and clauses added so far
    fn build(&self) -> Problem {
        Problem(Arc::new(self.0.clone().build()))
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Problem>()?;
    m.add_class::<ProblemBuilder>()?;
    Ok(())
}
