use crate::semiring::OrderedSemiring;

/// The heuristic that chooses the distribution to branch on.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Branching {
    /// The first unfixed distribution of an active clause with the fewest active parents in the
    /// implication graph (a clause whose head is in its body); among those, one with the most
    /// active children, then the one first in the problem. The search starts at the roots of the
    /// graph and descends it.
    MinInDegree,
    /// The first unfixed distribution of an active clause with the fewest active children in the
    /// implication graph; among those, one with the most active parents, then the one first in
    /// the problem. The search starts at the queries and climbs the graph.
    MinOutDegree,
    /// The unfixed distribution of an active clause with the smallest rank in a static order:
    /// the order of the existential variables, with a small frontier, that a beam search finds
    /// from the roots of the implication graph (computed once, after preprocessing), a
    /// distribution taking the position at which the last existential variable of one of its
    /// clauses is reached. On a graph, the search sweeps the nodes from the source.
    BeamFrontier,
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
pub(crate) struct Solution<S> {
    lower_bound: S,
    upper_bound: S,
}

impl<S: OrderedSemiring> Solution<S> {
    pub(crate) fn new(lower_bound: S, upper_bound: S) -> Self {
        Self {
            lower_bound,
            upper_bound,
        }
    }

    /// Whether the bounds are close enough for `epsilon` (see [`OrderedSemiring::is_within`])
    pub(crate) fn has_converged(&self, epsilon: f64) -> bool {
        self.upper_bound.is_within(&self.lower_bound, epsilon)
    }

    /// The bounds as the data log records them (see [`OrderedSemiring::diagnostic_value`])
    pub(crate) fn diagnostic_bounds(&self) -> (Option<f64>, Option<f64>) {
        (
            self.lower_bound.diagnostic_value(),
            self.upper_bound.diagnostic_value(),
        )
    }

    /// The bounds, taken out of the solution
    pub(crate) fn into_bounds(self) -> (S, S) {
        (self.lower_bound, self.upper_bound)
    }
}
