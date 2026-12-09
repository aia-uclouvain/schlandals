use crate::numeric::LogValue;
use malachite::base::num::conversion::traits::RoundingFrom;
use malachite::base::rounding_modes::RoundingMode::Nearest;
use malachite::rational::Rational;

pub(crate) fn rational<N>(value: N) -> Rational
where
    Rational: TryFrom<N>,
{
    match Rational::try_from(value) {
        Ok(v) => v,
        Err(_) => panic!("Can not create rational"),
    }
}

pub(crate) fn rational_to_f64(r: &Rational) -> f64 {
    f64::rounding_from(r, Nearest).0
}

/// The heuristic that chooses the distribution to branch on.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Branching {
    /// The first unfixed distribution of the clause with the smallest in-degree in the
    /// implication graph
    MinInDegree,
    /// The first unfixed distribution of the clause with the smallest out-degree in the
    /// implication graph
    MinOutDegree,
    /// The distribution with the fewest values left
    MinDomain,
    /// The distribution whose value in the most clauses is in the fewest: it minimises, over the
    /// distributions, the largest number of clauses that one of its values left is in
    MinMaxOccurrences,
}

/// How the sub-problems are identified in the cache.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Caching {
    /// The variables and the clauses of the sub-problem
    Hybrid,
    /// As `Hybrid`, without the binary clauses
    OmitBinary,
    /// As `Hybrid`, without some clauses that the variables imply
    OmitImplicit,
}

/// The loss minimised by the learning.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Loss {
    /// Mean absolute error
    MAE,
    /// Mean squared error
    MSE,
}

/// Bounds on the count of a problem found by the solver, the lower one rounded down and the
/// upper one rounded up
#[derive(Clone)]
pub(crate) struct Solution {
    lower_bound: LogValue,
    upper_bound: LogValue,
}

impl Solution {
    pub(crate) fn new(lower_bound: LogValue, upper_bound: LogValue) -> Self {
        Self {
            lower_bound,
            upper_bound,
        }
    }

    /// Whether the bounds are within a factor $(1 + \varepsilon)^2$ (see
    /// [`LogValue::is_within`]; never for $\varepsilon = 0$ unless both are 0)
    pub(crate) fn has_converged(&self, epsilon: f64) -> bool {
        self.upper_bound.is_within(self.lower_bound, epsilon)
    }

    /// The bounds, in log space
    pub(crate) fn log_bounds(&self) -> (LogValue, LogValue) {
        (self.lower_bound, self.upper_bound)
    }

    /// The bounds, the lower one rounded down and the upper one up
    pub(crate) fn bounds(&self) -> (f64, f64) {
        (
            self.lower_bound.to_linear_down(),
            self.upper_bound.to_linear_up(),
        )
    }

    /// $\sqrt{u / \ell} - 1$, infinite when $\ell = 0$
    pub(crate) fn epsilon(&self) -> f64 {
        if self.lower_bound.is_zero() {
            f64::INFINITY
        } else {
            ((self.upper_bound.ln() - self.lower_bound.ln()) / 2.0).exp_m1()
        }
    }
}
