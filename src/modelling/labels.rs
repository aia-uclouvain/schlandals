//! The labels of the values of a problem, in a semiring.

use crate::error::{Error, Result};
use crate::modelling::problem::Problem;
use crate::semiring::{FromWeight, Rounding, Semiring};

/// The label of each value of each distribution of a [`Problem`], in the semiring `S` (see
/// [`crate::semiring`]): entry `d` holds the labels of the values of distribution `d`, in the
/// order of the input.
///
/// The labels decide what the solver does with each value: a value labelled $\bar 0$ is
/// impossible, and is set to false before the search; and the search tries the values of a
/// distribution from the largest label to the smallest.
///
/// Each label is kept rounded to nearest, down and up, as [`FromWeight`] gives it, so that a
/// floating-point semiring keeps its bounds (see [`crate::semiring::OrderedSemiring`]). The
/// labels given directly by [`Labels::new`] are exact, all three the same.
///
/// ```
/// use schlandals::modelling::{Labels, ProblemBuilder};
/// use schlandals::semiring::LogProbability;
///
/// let mut builder = ProblemBuilder::new();
/// builder.add_distribution(2)?;
/// builder.add_clause(vec![-1])?;
/// let problem = builder.build();
/// let labels = Labels::<LogProbability>::from_weights(&problem, &[vec![0.25, 0.75]])?;
/// assert_eq!(vec![2], labels.shape());
/// assert_eq!(0.75, labels.get(0, 1).to_linear());
/// # Ok::<(), schlandals::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Labels<S> {
    nearest: Vec<Vec<S>>,
    down: Vec<Vec<S>>,
    up: Vec<Vec<S>>,
}

impl<S: Semiring> Labels<S> {
    /// The labels `labels` of the values of `problem`, taken as exact.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `labels` does not give one label per value of each
    /// distribution of `problem`.
    pub fn new(problem: &Problem, labels: Vec<Vec<S>>) -> Result<Self> {
        let labels = Self {
            nearest: labels.clone(),
            down: labels.clone(),
            up: labels,
        };
        labels.check(problem)?;
        Ok(labels)
    }

    /// Labels of no distribution
    pub(crate) fn empty() -> Self {
        Self {
            nearest: vec![],
            down: vec![],
            up: vec![],
        }
    }

    /// The number of values of each distribution, in the order of the input
    pub fn shape(&self) -> Vec<usize> {
        self.nearest.iter().map(Vec::len).collect()
    }

    /// The label of the value `value` of the distribution `distribution`, both numbered as in the
    /// input, rounded to nearest
    ///
    /// # Panics
    ///
    /// If there is no such value.
    pub fn get(&self, distribution: usize, value: usize) -> &S {
        &self.nearest[distribution][value]
    }

    /// The label of the value `value` of the distribution `distribution`, rounded with
    /// `rounding`
    pub(crate) fn rounded(&self, distribution: usize, value: usize, rounding: Rounding) -> &S {
        let labels = match rounding {
            Rounding::Nearest => &self.nearest,
            Rounding::Down => &self.down,
            Rounding::Up => &self.up,
        };
        &labels[distribution][value]
    }

    /// The labels `f` makes of these, in each rounding
    pub(crate) fn map<T>(&self, f: impl Fn(&S) -> T) -> Labels<T> {
        let map = |labels: &Vec<Vec<S>>| -> Vec<Vec<T>> {
            labels.iter().map(|d| d.iter().map(&f).collect()).collect()
        };
        Labels {
            nearest: map(&self.nearest),
            down: map(&self.down),
            up: map(&self.up),
        }
    }

    /// Refuses labels that do not have the shape of the distributions of `problem`
    pub(crate) fn check(&self, problem: &Problem) -> Result<()> {
        let expected = problem.domain_sizes();
        if self.shape() != expected {
            return Err(Error::invalid_argument(format!(
                "labels: the problem has distributions of {expected:?} values, {:?} were given",
                self.shape()
            )));
        }
        Ok(())
    }
}

impl<S: FromWeight> Labels<S> {
    /// The labels of the weights `weights` of the values of `problem` (`weights[d][v]` for the
    /// value `v` of the distribution `d`, in the order of the input), made by
    /// [`FromWeight::from_weight`] rounded to nearest, down and up.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `weights` does not give one weight per value of each
    /// distribution of `problem`, or if a weight has no label in `S` (a negative weight for
    /// [`LogProbability`](crate::semiring::LogProbability)); the message names its distribution
    /// and value.
    pub fn from_weights(problem: &Problem, weights: &[Vec<f64>]) -> Result<Self> {
        let convert = |rounding: Rounding| -> Result<Vec<Vec<S>>> {
            weights
                .iter()
                .enumerate()
                .map(|(d, values)| {
                    values
                        .iter()
                        .enumerate()
                        .map(|(v, w)| {
                            S::from_weight(*w, rounding).map_err(|e| {
                                Error::invalid_argument(format!(
                                    "labels: distribution {d}, value {v}: {}",
                                    match e {
                                        Error::InvalidArgument(message) => message,
                                        other => other.to_string(),
                                    }
                                ))
                            })
                        })
                        .collect()
                })
                .collect()
        };
        let labels = Self {
            nearest: convert(Rounding::Nearest)?,
            down: convert(Rounding::Down)?,
            up: convert(Rounding::Up)?,
        };
        labels.check(problem)?;
        Ok(labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::ProblemBuilder;
    use crate::semiring::{Boolean, LogProbability};

    /// A problem with distributions of 2 and 1 values
    fn problem() -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_distribution(1).unwrap();
        builder.add_clause(vec![-1, -3]).unwrap();
        builder.build()
    }

    fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
        match result.unwrap_err() {
            Error::InvalidArgument(message) => message,
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn labels_of_another_shape_are_refused() {
        let problem = problem();
        assert_eq!(
            "labels: the problem has distributions of [2, 1] values, [2] were given",
            message(Labels::new(&problem, vec![vec![Boolean(true); 2]]))
        );
        assert_eq!(
            "labels: the problem has distributions of [2, 1] values, [1, 1] were given",
            message(Labels::<LogProbability>::from_weights(
                &problem,
                &[vec![1.0], vec![1.0]]
            ))
        );
    }

    #[test]
    fn a_weight_without_label_is_refused_with_its_place() {
        assert_eq!(
            "labels: distribution 1, value 0: weight: a probability weight must be finite and at \
             least 0, got -1",
            message(Labels::<LogProbability>::from_weights(
                &problem(),
                &[vec![0.5, 0.5], vec![-1.0]]
            ))
        );
    }

    #[test]
    fn weights_are_converted_in_each_direction() {
        let labels =
            Labels::<LogProbability>::from_weights(&problem(), &[vec![0.1, 0.0], vec![3.0]])
                .unwrap();
        assert_eq!(vec![2, 1], labels.shape());
        for (d, v, w) in [(0, 0, 0.1), (0, 1, 0.0), (1, 0, 3.0)] {
            assert_eq!(LogProbability::from_linear(w), *labels.get(d, v));
            let down = labels.rounded(d, v, Rounding::Down);
            let up = labels.rounded(d, v, Rounding::Up);
            assert_eq!(LogProbability::from_linear_down(w), *down);
            assert_eq!(LogProbability::from_linear_up(w), *up);
            assert!(down.ln() <= labels.get(d, v).ln() && labels.get(d, v).ln() <= up.ln());
        }
        assert!(labels.get(0, 1).is_zero());
    }

    #[test]
    fn labels_given_directly_are_exact() {
        let given = vec![vec![Boolean(true), Boolean(false)], vec![Boolean(true)]];
        let labels = Labels::new(&problem(), given.clone()).unwrap();
        for (d, values) in given.iter().enumerate() {
            for (v, label) in values.iter().enumerate() {
                assert_eq!(label, labels.get(d, v));
                assert_eq!(label, labels.rounded(d, v, Rounding::Down));
                assert_eq!(label, labels.rounded(d, v, Rounding::Up));
            }
        }
    }
}
