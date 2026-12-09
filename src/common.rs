use crate::semiring::LogProbability;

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

/// Bounds on the count of a problem found by the solver, the lower one rounded down and the
/// upper one rounded up
#[derive(Clone)]
pub(crate) struct Solution {
    lower_bound: LogProbability,
    upper_bound: LogProbability,
}

impl Solution {
    pub(crate) fn new(lower_bound: LogProbability, upper_bound: LogProbability) -> Self {
        Self {
            lower_bound,
            upper_bound,
        }
    }

    /// Whether the bounds are within a factor $(1 + \varepsilon)^2$ (see
    /// [`LogProbability::is_within`]; never for $\varepsilon = 0$ unless both are 0)
    pub(crate) fn has_converged(&self, epsilon: f64) -> bool {
        self.upper_bound.is_within(self.lower_bound, epsilon)
    }

    /// The bounds, in log space
    pub(crate) fn log_bounds(&self) -> (LogProbability, LogProbability) {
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
