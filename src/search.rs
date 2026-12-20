//! Solving a problem: bounds on the probability that its formula is satisfiable.
//!
//! # Meaning
//!
//! [`solve`] explores the problem with the configuration of a [`SearchConfig`] and returns a
//! [`Solution`]: a lower and an upper bound on the probability, and their geometric mean as an
//! estimate. Without an epsilon and without a time limit the bounds differ only by the rounding
//! (see [Rounding](#rounding)) and contain the probability. With an epsilon $\varepsilon$ the search stops as soon as
//! the bounds $\ell \le p \le u$ satisfy $u \le \ell (1 + \varepsilon)^2$. The estimate
//! $\sqrt{\ell u}$ is then within a factor $1 + \varepsilon$ of the probability $p$: from
//! $\ell \le p$ and $u \le \ell (1 + \varepsilon)^2$,
//! $\sqrt{\ell u} \le \ell (1 + \varepsilon) \le p (1 + \varepsilon)$, and symmetrically
//! $\sqrt{\ell u} \ge u / (1 + \varepsilon) \ge p / (1 + \varepsilon)$. A time limit may stop
//! it earlier, with looser bounds.
//!
//! The search counts in the semiring of its labels ([`crate::semiring`]): the probability for
//! [`LogProbability`], and, for any other [`OrderedSemiring`], the algebraic model count, between
//! the bounds of a [`Solution`] of that semiring. The epsilon is then the one of
//! [`OrderedSemiring::is_within`]: for [`MaxLogProbability`](crate::semiring::MaxLogProbability),
//! the same factor on the weight of the most probable model; for
//! [`Boolean`](crate::semiring::Boolean), none (the bounds are equal when the search stops).
//!
//! Statistics of the run are written to the data log when one is enabled
//! ([`crate::diagnostics`]); the search never prints.
//!
//! # Rounding
//!
//! The counts are sums of products of non-negative weights, which the search keeps as their
//! natural logarithms, in `f64`: the products of many small probabilities do not underflow, and
//! [`Solution::log_lower_bound`] and [`Solution::log_upper_bound`] give them when the bounds
//! themselves are below the smallest `f64`. Every operation on the lower bound is rounded down,
//! and every operation on the upper bound up, so that $\ell \le p \le u$ holds despite the
//! rounding: the lower bound is never above the upper one. Products are rounded this way by
//! stepping to the next `f64`; sums use `exp` and `ln_1p`, and are widened by their error bound,
//! assuming that these functions are within 2 ulps of the exact result (glibc documents at most
//! 1). There is no subtraction: the upper bound is computed as a sum of products too (see
//! [`crate::compilation`]), so no small bound loses its precision to a difference of masses. The
//! test of the epsilon is rounded the safe way: the search never stops with bounds wider than
//! $(1 + \varepsilon)^2$.
//!
//! # Stopping on the global bounds
//!
//! With an epsilon, the search tests the bounds of the whole problem after each value it finishes
//! exploring, in any sub-problem, and stops everywhere as soon as they satisfy
//! $u \le (1 + \varepsilon)^2 \ell$ (as the time limit does). The bounds of a sub-problem are
//! sums of products of the bounds of its sub-components (see [`crate::compilation`] for the
//! derivation); the search computes those of the root from the sub-problems it is exploring.
//!
//! **The open sub-problems.** In the depth-first search, the sub-problems being explored form a
//! path $C_0 \supset C_1 \supset \dots \supset C_d$ from the root $C_0$. Each $C_j$, $j < d$, is
//! exploring a value $v_j$, of propagated mass $p_{v_j}$, which left sub-components: $C_{j+1}$,
//! being explored, the ones explored before it, with bounds $[\ell_s, u_s]$, and the ones not
//! reached yet, bounded by $[0, M_s]$ (nothing is known of them, and all their assignments may be
//! models). Every other sub-problem is finished, or not visited yet.
//!
//! **One step.** The bounds of $C_j$ depend on those of $C_{j+1}$ as
//! $$\ell(C_j) = R^\ell_j + P^\ell_j \thinspace \ell(C_{j+1}), \qquad
//!   u(C_j) = R^u_j + P^u_j \thinspace u(C_{j+1}),$$
//! where $R_j$ is what $C_j$ has without the branch in progress (the values it finished and, in
//! the upper bound, the values not explored yet with any value of its other distributions), and
//! $P_j$ is the factor of the branching from $C_j$ to $C_{j+1}$: the propagated mass of the branch
//! times the bounds of the siblings of $C_{j+1}$,
//! $$P^\ell_j = p_{v_j} \prod_{s \text{ explored}} \ell_s \prod_{s \text{ not reached}} 0,
//!   \qquad P^u_j = p_{v_j} \prod_{s \text{ explored}} u_s \prod_{s \text{ not reached}} M_s.$$
//!
//! **Unrolled.** Substituting $\ell(C_{j+1})$ in $\ell(C_j)$ from the root down,
//! $$\ell(C_0) = R^\ell_0 + P^\ell_0 \big(R^\ell_1 + P^\ell_1 (R^\ell_2 + \dots)\big)
//!   = \sum_{j=0}^{d-1} G^\ell_j R^\ell_j + G^\ell_d \thinspace \ell(C_d),
//!   \qquad G^\ell_j = \prod_{i < j} P^\ell_i,$$
//! and the same for $u$. The path factor $G_j$ weighs what $C_j$ found by the branching from the
//! root to it. In the lower bound, a sibling not reached gives a factor 0: no model of the whole
//! problem is known through that path until it is explored. All the coefficients are
//! non-negative, so tighter bounds of any sub-problem give tighter bounds at the root. Preprocessing
//! multiplies both bounds by the same factor, which the test can ignore.
//!
//! The search keeps $R_j$ and $P_j$ for each sub-problem of the path, and the test is one pass up
//! the path, with the operations of the bounds (see the rounding below). When it passes, every sub-problem stops at its next value, and the bounds returned
//! at the root are those tested (or tighter). A sub-problem whose exploration is cut that way
//! keeps its earlier exploration in the cache, if it had one: the sub-problems finished before
//! used it.
//!
//! # Approximated sub-problems
//!
//! With [`SearchConfig::with_approximate_subproblems`], every sub-problem $C$ of the search stops
//! as soon as its own bounds satisfy $u_C \le (1 + \varepsilon_C)^2 \ell_C$, where
//! $\varepsilon_C$ is the epsilon it is solved with ($\varepsilon$ at the root). The guarantee
//! at the root follows by induction on the sub-problems: each one returns bounds within its
//! $\varepsilon_C$. A sub-problem either
//!
//! 1. stops on its own test, and its bounds are within $\varepsilon_C$ by construction; or
//! 2. explores all the values $v$ of the distribution it branches on. Each value whose
//!    propagation succeeds leaves $k$ sub-components with bounds $[\ell_i, u_i]$, and the bounds
//!    of $C$ are (see [`crate::compilation`] for the derivation, with no value left unexplored)
//!    $$\ell_C = \sum_v p_v \prod_{i=1}^{k} \ell_i, \qquad u_C = \sum_v p_v \prod_{i=1}^{k} u_i.$$
//!    By induction, $u_i \le (1 + \varepsilon_i)^2 \ell_i$, so for each value
//!    $$\prod_i u_i \le \prod_i (1 + \varepsilon_i)^2 \cdot \prod_i \ell_i.$$
//!    The sub-components are solved with $\varepsilon_i = (1 + \varepsilon_C)^{1/k} - 1$, so that
//!    $(1 + \varepsilon_i)^k = 1 + \varepsilon_C$ and the factor is $(1 + \varepsilon_C)^2$.
//!    Each term of $u_C$ is then at most $(1 + \varepsilon_C)^2$ times the term of $\ell_C$ for
//!    the same value, and summing over the values, with $p_v \ge 0$, keeps the inequality. A value
//!    with no sub-component has the same term $p_v$ in both bounds, and a value with a
//!    sub-component of lower bound 0 has, by induction, an upper bound of 0 for it, so its term
//!    is 0 in both.
//!
//! Preprocessing multiplies both bounds of the root by the same factor (see
//! [`crate::compilation`]), which keeps their ratio. A sub-problem found in the cache is reused
//! only if it was explored with an epsilon at most the one it is asked for now (or completely);
//! otherwise it is explored again, the sub-problems below it coming from the cache in turn.
//!
//! # Clause learning
//!
//! With [`SearchConfig::with_clause_learning`], each conflict of the propagation gives a clause,
//! the first unique implication point of the conflict, used to propagate in the rest of the
//! search. A learned clause $C$ is implied by the problem, $F \models C$, so $F \wedge C$ has the
//! same models and the same count. It is in no component and no key of the cache, so that the
//! sub-problems keep their keys (Sang, Bacchus, Beame, Kautz and Pitassi, "Combining component
//! caching and clause learning for effective model counting", SAT 2004).
//!
//! It can still change the count found for a component, step by step:
//!
//! 1. Under a partial assignment $\pi$, let $F|\_\pi = A \wedge B$, where $A$ and $B$ share no
//!    variable, and let $C|\_\pi$, the clause without its false literals, be on the variables of
//!    $A$ only. From $F \models C$, $A \wedge B \models C|\_\pi$.
//! 2. If $B$ has a model, every model of $A$ extends, with it, to a model of $A \wedge B$, which
//!    satisfies $C|\_\pi$; as $C|\_\pi$ reads only the variables of $A$, the model of $A$ satisfies
//!    it. So $A \models C|\_\pi$: propagating $C$ in $A$ removes no model, and the count of $A$ is
//!    right.
//! 3. If $B$ has no model, $A \wedge B$ implies any clause, and $C|\_\pi$ may remove models of $A$:
//!    the count found for $A$ is too small. It does not change the count of the branch, which is
//!    0, but the cache would give it to $A$ wherever $A$ comes again, with a sibling that has a
//!    model. This is the poisoning of the cache.
//!
//! A learned clause only removes assignments, so a count can only be too small, and a lower bound
//! above 0 is always that of models found. The search keeps an exploration in the cache only
//! when every branch around it, from the root down, ends with a lower bound above 0; otherwise,
//! at the end of the first branch whose lower bound is 0, the cache goes back to its entries
//! before the branch. Why the explorations kept are right:
//!
//! 1. An exploration of a component $X$ under $\pi$ is right if $F|\_\pi$ has a model (step 2,
//!    with any number of components).
//! 2. $F|\_\pi$ is the conjunction of the components open under $\pi$: $X$, its siblings, and the
//!    siblings of the components above it, at every level. They share no variable, so $F|\_\pi$
//!    has a model if each of them has one.
//! 3. The lower bound of a branch is the propagated mass times the lower bounds of its
//!    sub-components: above 0, each of them has a lower bound above 0, that is a model found.
//! 4. So, when every branch around $X$ has a lower bound above 0, every component open under
//!    $\pi$ has a model, and so does $F|\_\pi$.
//!
//! An exploration not yet kept is reused only by components inside the branches it waits on,
//! where the same siblings are open: if one has no model, the count it reaches is 0 whatever it
//! is. In a complete search, a lower bound of 0 at the end of a branch means that it has no
//! model, and the rule is the one of Sang et al.; with an epsilon, a time limit or limited
//! discrepancy search, it may also mean that no model was found yet, and the exploration is
//! dropped for safety.
//!
//! # Design notes
//!
//! - **A configuration and a function, as in aicad.** [`SearchConfig`] is built from the default
//!   with the `with_*` methods and passed to [`solve`]; the solver itself is not public, so its
//!   internals can change without breaking callers.
//! - **Compilation has its own entry point**, [`crate::compilation::compile`], with its own
//!   configuration; it returns circuits, whose values are bounds as those of a [`Solution`].
//!
//! # Example
//!
//! ```
//! use schlandals::modelling::{Labels, ProblemBuilder};
//! use schlandals::search::{self, SearchConfig};
//! use schlandals::semiring::LogProbability;
//! use std::sync::Arc;
//!
//! // x <- a0, b0 and x <- a1, b1, and x is false: the probability is 0.2 * 0.7 + 0.8 * 0.3.
//! let mut builder = ProblemBuilder::new();
//! let a: Vec<isize> = builder.add_distribution(2)?.collect();
//! let b: Vec<isize> = builder.add_distribution(2)?.collect();
//! let x = builder.add_existential_variable();
//! builder.add_clause(vec![x, -a[0], -b[0]])?;
//! builder.add_clause(vec![x, -a[1], -b[1]])?;
//! builder.add_clause(vec![-x])?;
//! let problem = Arc::new(builder.build());
//! let labels = Labels::<LogProbability>::from_weights(&problem, &[vec![0.2, 0.8], vec![0.3, 0.7]])?;
//!
//! let solution = search::solve(&problem, &labels, &SearchConfig::default())?;
//! assert!((solution.estimate() - 0.38).abs() < 1e-9);
//! # Ok::<(), schlandals::Error>(())
//! ```

use crate::diagnostics;
use crate::error::{Error, Result};
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::preprocess::Preprocessing;
use crate::semiring::{LogProbability, OrderedSemiring, Semiring};
use crate::solver::{GenericSolver, SolverParameters, generic_solver, preprocessed};
use std::sync::Arc;

pub use crate::common::{Branching, Caching};

/// The settings of a search. Built from the default (exact search, no limit, the
/// [`Branching::MinInDegree`] heuristic and [`Caching::Hybrid`] keys) with the `with_*` methods:
/// `SearchConfig::default().with_epsilon(0.1).with_time_limit(60)`.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    branching: Branching,
    caching: Caching,
    epsilon: f64,
    time_limit: u64,
    memory_limit: u64,
    lds: bool,
    approximate_subproblems: bool,
    clause_learning: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            branching: Branching::MinInDegree,
            caching: Caching::Hybrid,
            epsilon: 0.0,
            time_limit: u64::MAX,
            memory_limit: u64::MAX,
            lds: false,
            approximate_subproblems: false,
            clause_learning: false,
        }
    }
}

impl SearchConfig {
    /// Chooses the distribution to branch on with `branching`.
    pub fn with_branching(mut self, branching: Branching) -> Self {
        self.branching = branching;
        self
    }

    /// Identifies the sub-problems in the cache with `caching`.
    pub fn with_caching(mut self, caching: Caching) -> Self {
        self.caching = caching;
        self
    }

    /// Stops as soon as the estimate is within a factor $1 + \varepsilon$ of the probability,
    /// with $\varepsilon$ = `epsilon`: the search tests the bounds of the whole problem after each
    /// value it explores (see [Stopping on the global bounds](self#stopping-on-the-global-bounds));
    /// with LDS, between its iterations. 0, the default, searches until the bounds meet.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Stops the search after `seconds` seconds.
    pub fn with_time_limit(mut self, seconds: u64) -> Self {
        self.time_limit = seconds;
        self
    }

    /// Empties the cache when it takes more than `megabytes` of memory. The cache is what grows
    /// during the search; its memory is estimated from the size of its table and of its keys and
    /// entries, without the overhead of the allocator (a few percent). Not applied when
    /// compiling, whose circuits are read from the cache. Whatever the limit, a search whose
    /// cache cannot grow for lack of memory empties it too, rather than abort.
    pub fn with_memory_limit(mut self, megabytes: u64) -> Self {
        self.memory_limit = megabytes;
        self
    }

    /// Explores with limited discrepancy search: iterations that allow more and more choices
    /// against the heuristic, each one tightening the bounds.
    pub fn with_lds(mut self, lds: bool) -> Self {
        self.lds = lds;
        self
    }

    /// Stops exploring a sub-problem as soon as its own bounds are within its share of the
    /// epsilon (see [Approximated sub-problems](self#approximated-sub-problems)).
    pub fn with_approximate_subproblems(mut self, approximate: bool) -> Self {
        self.approximate_subproblems = approximate;
        self
    }

    /// Learns a clause at each conflict of the propagation, and uses the learned clauses to
    /// propagate (see [Clause learning](crate::search#clause-learning)). Off by default.
    pub fn with_clause_learning(mut self, learning: bool) -> Self {
        self.clause_learning = learning;
        self
    }
}

/// Bounds on the count of a problem in the semiring `S`, found by [`solve`]: on its probability
/// for [`LogProbability`], the default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solution<S = LogProbability> {
    lower_bound: S,
    upper_bound: S,
}

impl<S: OrderedSemiring> Solution<S> {
    /// The solution with these bounds
    pub(crate) fn new(lower_bound: S, upper_bound: S) -> Self {
        Self {
            lower_bound,
            upper_bound,
        }
    }

    /// The lower bound, rounded down
    pub fn lower(&self) -> &S {
        &self.lower_bound
    }

    /// The upper bound, rounded up
    pub fn upper(&self) -> &S {
        &self.upper_bound
    }

    /// Whether the bounds are within `epsilon` (see [`OrderedSemiring::is_within`])
    pub fn is_within(&self, epsilon: f64) -> bool {
        self.upper_bound.is_within(&self.lower_bound, epsilon)
    }
}

impl Solution<LogProbability> {
    /// A lower bound on the probability, rounded down: 0 if it is below the smallest `f64` (see
    /// [`Solution::log_lower_bound`])
    pub fn lower_bound(&self) -> f64 {
        self.lower_bound.to_linear_down()
    }

    /// An upper bound on the probability, rounded up
    pub fn upper_bound(&self) -> f64 {
        self.upper_bound.to_linear_up()
    }

    /// The natural logarithm of the lower bound, $-\infty$ for 0: it does not underflow
    pub fn log_lower_bound(&self) -> f64 {
        self.lower_bound.ln()
    }

    /// The natural logarithm of the upper bound
    pub fn log_upper_bound(&self) -> f64 {
        self.upper_bound.ln()
    }

    /// The geometric mean of the bounds, $\sqrt{\ell u}$
    pub fn estimate(&self) -> f64 {
        self.log_estimate().exp()
    }

    /// The natural logarithm of the estimate, $(\ln \ell + \ln u) / 2$
    pub fn log_estimate(&self) -> f64 {
        if self.lower_bound.is_zero() {
            f64::NEG_INFINITY
        } else {
            (self.lower_bound.ln() + self.upper_bound.ln()) / 2.0
        }
    }

    /// The smallest $\varepsilon$ such that the estimate is within a factor $1 + \varepsilon$ of
    /// any value between the bounds $\ell$ and $u$: $\sqrt{u / \ell} - 1$, infinite when
    /// $\ell = 0$.
    pub fn epsilon(&self) -> f64 {
        if self.lower_bound.is_zero() {
            f64::INFINITY
        } else {
            ((self.upper_bound.ln() - self.lower_bound.ln()) / 2.0).exp_m1()
        }
    }
}

/// Searches `problem`, its values labelled by `labels`, with the settings of `config` and
/// returns bounds on its count in the semiring of the labels: its probability for
/// [`LogProbability`].
///
/// # Errors
///
/// [`Error::InvalidArgument`] if the epsilon of `config` is negative or not finite, or if
/// `labels` are not those of the distributions of `problem`.
pub fn solve<S: OrderedSemiring>(
    problem: &Arc<Problem>,
    labels: &Labels<S>,
    config: &SearchConfig,
) -> Result<Solution<S>> {
    check_epsilon(config.epsilon)?;
    labels.check(problem)?;
    let parameters = SolverParameters::new(
        config.memory_limit,
        config.epsilon,
        config.time_limit,
        config.lds,
        config.approximate_subproblems,
    );
    let reduced = match preprocessed(problem, labels, &parameters) {
        Preprocessing::Unsatisfiable => return Ok(Solution::new(S::zero(), S::zero())),
        Preprocessing::Reduced(reduced) => reduced,
    };
    let solver = generic_solver(
        reduced,
        labels,
        config.caching,
        config.branching,
        false,
        diagnostics::is_enabled(),
        config.clause_learning,
    );
    let solution = match solver {
        GenericSolver::Search(mut solver) => solver.search(&parameters),
        GenericSolver::LogSearch(mut solver) => solver.search(&parameters),
        GenericSolver::Compiler(_) | GenericSolver::LogCompiler(_) => {
            unreachable!("a compiler was built for a search")
        }
    };
    let (lower_bound, upper_bound) = solution.into_bounds();
    Ok(Solution::new(lower_bound, upper_bound))
}

/// Refuses an epsilon that is negative or not finite
pub(crate) fn check_epsilon(epsilon: f64) -> Result<()> {
    if epsilon.is_finite() && epsilon >= 0.0 {
        Ok(())
    } else {
        Err(Error::invalid_argument(format!(
            "epsilon: must be a finite number at least 0, got {epsilon}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{
        Weighted, labels, two_paths, two_paths_weighted, weighted,
    };

    #[test]
    fn the_estimate_is_the_geometric_mean_of_the_bounds() {
        let w = LogProbability::from_linear;
        let s = Solution::new(w(0.25), w(1.0));
        assert!((s.estimate() - 0.5).abs() < 1e-12);
        assert!((s.epsilon() - 1.0).abs() < 1e-12);
        assert!((s.log_estimate() - 0.5f64.ln()).abs() < 1e-12);
        let zero = Solution::new(LogProbability::ZERO, w(0.5));
        assert_eq!(f64::INFINITY, zero.epsilon());
        assert_eq!(
            (0.0, f64::NEG_INFINITY),
            (zero.estimate(), zero.log_estimate())
        );
        // Far below the smallest f64, the bounds are 0 and the logarithms are kept
        let tiny = Solution::new(
            LogProbability::from_ln(-2000.0),
            LogProbability::from_ln(-1999.0),
        );
        assert_eq!(0.0, tiny.lower_bound());
        assert_eq!(
            (-2000.0, -1999.0),
            (tiny.log_lower_bound(), tiny.log_upper_bound())
        );
    }

    #[test]
    fn the_settings_are_kept_by_the_builder() {
        let config = SearchConfig::default()
            .with_branching(Branching::MinOutDegree)
            .with_caching(Caching::OmitBinary)
            .with_epsilon(0.5)
            .with_time_limit(10)
            .with_memory_limit(100)
            .with_lds(true)
            .with_approximate_subproblems(true);
        assert!(matches!(config.branching, Branching::MinOutDegree));
        assert!(matches!(config.caching, Caching::OmitBinary));
        assert_eq!(
            (0.5, 10, 100),
            (config.epsilon, config.time_limit, config.memory_limit)
        );
        assert!(config.lds && config.approximate_subproblems);
    }

    #[test]
    fn an_invalid_epsilon_is_refused() {
        let w = two_paths_weighted(&[]);
        for epsilon in [-0.1, f64::NAN, f64::INFINITY] {
            let config = SearchConfig::default().with_epsilon(epsilon);
            assert!(matches!(
                solve(&w.problem, &w.labels, &config),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn labels_of_another_problem_are_refused() {
        let w = two_paths_weighted(&[]);
        let other = weighted(&[vec![1.0], vec![1.0]], &[vec![-1]]);
        assert!(matches!(
            solve(&w.problem, &other.labels, &SearchConfig::default()),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn the_search_gives_the_probability() {
        // two_paths: the formula holds iff 6 <- 5, 3 does not fire, that is iff not (5 and 3).
        // 5 holds iff 1, or 2 and 4. With 3, the value 4 of the same distribution is false, so
        // 5 and 3 holds iff 1 and 3: P = 1 - P(1) * P(3) = 1 - 0.6 * 0.7 = 0.58.
        let w = two_paths_weighted(&[]);
        let s = solve(&w.problem, &w.labels, &SearchConfig::default()).unwrap();
        assert!((s.lower_bound() - 0.58).abs() < 1e-9, "{s:?}");
        assert!((s.upper_bound() - 0.58).abs() < 1e-9, "{s:?}");
    }

    #[test]
    fn the_same_problem_has_the_probability_of_other_labels() {
        // As above with P(1) = 0.3 and P(3) = 0.2, given in increasing order so that the search
        // tries the values in the other order: P = 1 - 0.3 * 0.2 = 0.94.
        let problem = Arc::new(two_paths());
        let labels = labels(&problem, &[vec![0.3, 0.7], vec![0.2, 0.8]]);
        let s = solve(&problem, &labels, &SearchConfig::default()).unwrap();
        assert!((s.estimate() - 0.94).abs() < 1e-9, "{s:?}");
    }

    #[test]
    fn a_problem_can_be_solved_twice() {
        let w = two_paths_weighted(&[]);
        let config = SearchConfig::default();
        assert_eq!(
            solve(&w.problem, &w.labels, &config).unwrap(),
            solve(&w.problem, &w.labels, &config).unwrap()
        );
    }

    /// A = {1: 0.4, 2: 0.3, 3: 0.3} times `a`, B = {4: 0.5, 5: 0.5} times `b`, C = {6: 0.3, 7: 0.7},
    /// and the clauses not 1, 8 <- 4, 6 and not 8. Preprocessing sets 1 to false and leaves A in
    /// no clause with two values. The formula holds iff A is not 1 and not both 4 and 6, so its
    /// weighted count is a * 0.6 * b * (1 - 0.5 * 0.3) = 0.51 a b (the weights are used as they
    /// are given, without normalising them).
    fn preprocessed_distribution(a: f64, b: f64) -> Weighted {
        weighted(
            &[
                vec![0.4 * a, 0.3 * a, 0.3 * a],
                vec![0.5 * b, 0.5 * b],
                vec![0.3, 0.7],
            ],
            &[vec![-1], vec![8, -4, -6], vec![-8]],
        )
    }

    #[test]
    fn the_mass_of_a_distribution_preprocessing_left_in_no_clause_is_counted() {
        for (a, b) in [(1.0, 1.0), (2.0, 3.0)] {
            let w = preprocessed_distribution(a, b);
            let s = solve(&w.problem, &w.labels, &SearchConfig::default()).unwrap();
            let expected = 0.51 * a * b;
            assert!((s.lower_bound() - expected).abs() < 1e-9, "{a} {b}: {s:?}");
            assert!((s.upper_bound() - expected).abs() < 1e-9, "{a} {b}: {s:?}");
        }
    }
}
