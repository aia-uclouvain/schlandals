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

pub(crate) type Bounds = (Rational, Rational);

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

/// This structure represent a (possibly partial) solution found by the solver.
/// It is represented by a lower- and upper-bound on the true probability.
#[derive(Clone)]
pub(crate) struct Solution {
    /// Lower bound on the true probability
    lower_bound: Rational,
    /// Upper bound on the true probability
    upper_bound: Rational,
}

impl Solution {
    pub(crate) fn new(lower_bound: Rational, upper_bound: Rational) -> Self {
        Self {
            lower_bound,
            upper_bound,
        }
    }

    pub(crate) fn has_converged(&self, epsilon: f64) -> bool {
        let conv_factor = rational((1.0 + epsilon + 0.0000001).powf(2.0));
        self.upper_bound <= self.lower_bound.clone() * conv_factor
    }

    pub(crate) fn bounds(&self) -> (f64, f64) {
        (
            rational_to_f64(&self.lower_bound),
            rational_to_f64(&self.upper_bound),
        )
    }

    pub(crate) fn epsilon(&self) -> f64 {
        let (lb, ub) = self.bounds();
        if lb != 0.0 {
            (ub / lb).sqrt() - 1.0
        } else {
            f64::MAX
        }
    }
}
