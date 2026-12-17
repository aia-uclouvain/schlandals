//! Preprocessing: the propagation of what the input decides alone, before the search, and the
//! problem it leaves.
//!
//! [`preprocess`] sets to false the values labelled $\bar 0$, propagates them and the unit
//! clauses, and reduces the problem to what is left ([`reduce`]). An assignment of the input that
//! the propagation does not falsify is the values it set to true, a value of each distribution it
//! left in no clause, and an assignment of the reduced problem; so its weight is the `factor` of
//! the propagation, the $\otimes$ of these labels and of the masses of these distributions, times
//! that of the reduced assignment, and the count of the input is `factor` times that of the
//! reduced problem (see the documentation of `compilation`). When no clause is left, every
//! distribution is set or in no clause, and the count is `factor`.

use crate::ac::circuit::Leaf;
use crate::caching::CachingScheme;
use crate::common::Caching;
use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::labels::Labels;
use crate::modelling::problem::*;
use crate::propagator::Propagator;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;
use rustc_hash::FxHashMap;
use search_trail::SaveAndRestore;
use std::cmp::Ordering;
use std::sync::Arc;

/// What preprocessing gives of a problem
pub(crate) enum Preprocessing<S> {
    /// The propagation found a conflict: the problem has no model
    Unsatisfiable,
    /// The problem left, and what the propagation decided
    Reduced(Reduced<S>),
}

/// The problem left by preprocessing, and what the propagation decided (see the module
/// documentation)
pub(crate) struct Reduced<S> {
    /// The problem left: its distributions and variables know their index in the input
    pub(crate) problem: Arc<Problem>,
    /// The $\otimes$ of the labels of the values set to true and of the masses of the
    /// distributions left in no clause, rounded down and up
    pub(crate) factor: (S, S),
    /// The leaves of the values set to true, for the circuits
    pub(crate) forced: Vec<Leaf>,
    /// The leaves of the remaining values of each distribution left in no clause, for the
    /// circuits
    pub(crate) free: Vec<Vec<Leaf>>,
}

/// Preprocesses `problem`, its values labelled by `labels` (see the module documentation)
pub(crate) fn preprocess<S: OrderedSemiring>(
    problem: &Problem,
    labels: &Labels<S>,
) -> Preprocessing<S> {
    let mut state = SearchState::new(problem, labels);
    let mut propagator = Propagator::new(&mut state);
    // The keys of the components are not used: any caching will do
    let mut extractor =
        ComponentExtractor::new(problem, CachingScheme::new(Caching::Hybrid), &mut state);
    propagator.init(problem.number_clauses());
    state.save_state();
    for variable in problem.variables_iter() {
        if problem[variable].is_probabilitic() && state.label(variable).is_zero() {
            propagator.add_to_propagation_stack(variable, false);
        }
    }
    // The unit clauses
    for clause in problem.clauses_iter() {
        if state.is_unit(problem, clause) {
            let l = state.unit_literal(problem, clause);
            propagator.add_to_propagation_stack(l.to_variable(), l.is_positive());
        }
    }
    for l in problem
        .clauses_iter()
        .filter(|c| state.is_unit(problem, *c))
        .map(|c| state.unit_literal(problem, c))
        .collect::<Vec<_>>()
    {
        propagator.add_to_propagation_stack(l.to_variable(), l.is_positive());
    }
    if propagator
        .propagate(problem, &mut state, ComponentIndex(0), &mut extractor)
        .is_err()
    {
        return Preprocessing::Unsatisfiable;
    }
    let (forced, free) = propagator.leaves(problem, &state);
    Preprocessing::Reduced(Reduced {
        problem: Arc::new(reduce(problem, &state).problem),
        factor: propagator.get_propagation_prob(),
        forced,
        free,
    })
}

/// The problem left after preprocessing. Each of its distributions knows its index in the input
/// (`Distribution::old_index`).
pub(crate) struct Reduction {
    pub(crate) problem: Problem,
}

/// Returns the problem without what preprocessing made useless: the clauses no longer active, the
/// distributions no longer constrained, and the variables that are fixed or appear neither in a
/// kept clause nor in a kept distribution. If no clause is left, the variables and distributions
/// are all kept.
///
/// The values of each distribution are placed from the largest label to the smallest, the values
/// of equal labels in the order of the input: the search tries them in that order.
pub(crate) fn reduce<S: OrderedSemiring>(problem: &Problem, state: &SearchState<S>) -> Reduction {
    fn numbered<I: Copy + Eq + std::hash::Hash>(
        kept: impl Iterator<Item = I>,
        new: fn(usize) -> I,
    ) -> FxHashMap<I, I> {
        kept.enumerate().map(|(i, old)| (old, new(i))).collect()
    }
    let clauses: FxHashMap<ClauseIndex, ClauseIndex> = numbered(
        problem.clauses_iter().filter(|c| state.is_active(*c)),
        ClauseIndex,
    );
    // The kept variables in order, each distribution sorted by decreasing label: the values of a
    // distribution are consecutive, and the deterministic variables come after them all.
    let by_label = |kept: Vec<VariableIndex>| {
        let mut kept = kept;
        for values in
            kept.chunk_by_mut(|a, b| problem[*a].distribution() == problem[*b].distribution())
        {
            if problem[values[0]].is_probabilitic() {
                values.sort_by(|a, b| decreasing(state.label(*a), state.label(*b)));
            }
        }
        kept.into_iter()
    };
    let (variables, distributions) = if clauses.is_empty() {
        (
            numbered(by_label(problem.variables_iter().collect()), VariableIndex),
            numbered(problem.distributions_iter(), DistributionIndex),
        )
    } else {
        let distributions: FxHashMap<DistributionIndex, DistributionIndex> = numbered(
            problem
                .distributions_iter()
                .filter(|d| state.is_constrained(*d)),
            DistributionIndex,
        );
        let variables = numbered(
            by_label(
                problem
                    .variables_iter()
                    .filter(|v| {
                        let in_kept_clause = problem[*v]
                            .clauses_positive()
                            .iter()
                            .chain(problem[*v].clauses_negative())
                            .any(|c| clauses.contains_key(c));
                        let in_kept_distribution = problem[*v]
                            .distribution()
                            .is_some_and(|d| distributions.contains_key(&d));
                        !state.is_fixed(*v) && (in_kept_clause || in_kept_distribution)
                    })
                    .collect(),
            ),
            VariableIndex,
        );
        (variables, distributions)
    };
    Reduction {
        problem: problem.reduced(&variables, &distributions, &clauses),
    }
}

/// The order of `a` and `b` from the largest to the smallest, for the order of the semiring, which
/// must be total for the labels: equal when each is at most the other
fn decreasing<S: OrderedSemiring>(a: &S, b: &S) -> Ordering {
    match (a.leq(b), b.leq(a)) {
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{
        Weighted, lit, two_paths, two_paths_labels, two_paths_weighted, weighted,
    };
    use crate::semiring::LogProbability;

    fn c(i: usize) -> ClauseIndex {
        ClauseIndex(i)
    }

    /// The index in the input of each distribution of `problem`
    fn old_indices(problem: &Problem) -> Vec<usize> {
        problem
            .distributions_iter()
            .map(|d| problem[d].old_index())
            .collect()
    }

    #[test]
    fn inactive_clauses_are_removed_and_the_others_renamed() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.deactivate(&problem, c(0));
        let reduction = reduce(&problem, &state);
        let reduced = &reduction.problem;
        // C1, C2 and C3 become 0, 1 and 2; no variable or distribution is removed.
        assert_eq!(3, reduced.number_clauses());
        assert_eq!(6, reduced.number_variables());
        assert_eq!(vec![0, 1], old_indices(reduced));
        assert_eq!(
            vec![lit(6), lit(-5), lit(-3)],
            reduced[c(0)].literals().to_vec()
        );
        // The reduced graph: C2 = 5 <- 2, 4 (now 1) is the parent of C1 = 6 <- 5, 3 (now 0)
        let reduced_state = SearchState::new(reduced, &labels);
        assert_eq!(
            vec![c(1)],
            reduced_state.parents(reduced, c(0)).collect::<Vec<_>>()
        );
        assert_eq!(&[c(1)][..], reduced[VariableIndex(4)].clauses_positive());
        // Variable 1 now appears in no clause, but its distribution is still constrained by C2.
        assert!(reduced[VariableIndex(0)].clauses_negative().is_empty());
        assert_eq!(2, reduced[DistributionIndex(0)].domain_size);
    }

    #[test]
    fn fixed_variables_are_removed_and_the_counters_recomputed() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        // 6 is false: the query C3 is satisfied, C1 = 6 <- 5, 3 loses its head.
        state.deactivate(&problem, c(3));
        state.set_variable(&problem, VariableIndex(5), false);
        let reduction = reduce(&problem, &state);
        let reduced = &reduction.problem;
        assert_eq!(3, reduced.number_clauses());
        assert_eq!(5, reduced.number_variables());
        assert_eq!(vec![lit(-5), lit(-3)], reduced[c(1)].literals().to_vec());
        assert_eq!(1, reduced[c(1)].initial_number_deterministic_in_body());
        let reduced_state = SearchState::new(reduced, &labels);
        assert!(reduced_state.children(reduced, c(1)).next().is_none());
        assert_eq!(0, reduced_state.number_constrained_children(reduced, c(1)));
    }

    #[test]
    fn a_distribution_keeps_only_its_unfixed_values() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        // Value 1 of the first distribution is false, so C0 = 5 <- 1 is satisfied.
        state.set_variable(&problem, VariableIndex(0), false);
        state.deactivate(&problem, c(0));
        let reduction = reduce(&problem, &state);
        let reduced = &reduction.problem;
        assert_eq!(5, reduced.number_variables());
        let first = &reduced[DistributionIndex(0)];
        assert_eq!(1, first.domain_size);
        assert_eq!(VariableIndex(0), first.start());
        // The kept value is input variable 2, which keeps its index in the distribution.
        assert_eq!(Some(1), reduced[VariableIndex(0)].index_in_distribution());
        assert_eq!(VariableIndex(1), reduced[DistributionIndex(1)].start());
    }

    #[test]
    fn unconstrained_distributions_are_removed() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.set_unconstrained(DistributionIndex(0));
        state.set_variable(&problem, VariableIndex(0), true);
        state.set_variable(&problem, VariableIndex(1), false);
        state.deactivate(&problem, c(0));
        state.deactivate(&problem, c(2));
        let reduction = reduce(&problem, &state);
        assert_eq!(vec![1], old_indices(&reduction.problem));
        assert_eq!(1, reduction.problem.number_distributions());
        assert_eq!(
            VariableIndex(0),
            reduction.problem[DistributionIndex(0)].start()
        );
    }

    #[test]
    fn without_clause_left_variables_and_distributions_are_kept() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        for clause in problem.clauses_iter() {
            state.deactivate(&problem, clause);
        }
        state.set_variable(&problem, VariableIndex(0), true);
        let reduction = reduce(&problem, &state);
        assert_eq!(0, reduction.problem.number_clauses());
        assert_eq!(6, reduction.problem.number_variables());
        assert_eq!(2, reduction.problem.number_distributions());
        assert_eq!(2, reduction.problem[DistributionIndex(0)].domain_size);
    }

    #[test]
    fn the_values_are_placed_by_decreasing_label_and_the_clauses_follow() {
        // A = {1: 0.2, 2: 0.5, 3: 0.2}, B = {4: 0.3, 5: 0.7}, 6 <- 1, 4 and not 6. Nothing is
        // removed; A becomes 2, 1, 3 (1 and 3 have the same label and keep their order) and B
        // becomes 5, 4, so the variables 1..6 are the indexes 1, 0, 2, 4, 3, 5.
        let w = weighted(
            &[vec![0.2, 0.5, 0.2], vec![0.3, 0.7]],
            &[vec![6, -1, -4], vec![-6]],
        );
        let state = SearchState::new(&w.problem, &w.labels);
        let reduced = reduce(&w.problem, &state).problem;
        let in_distribution = reduced
            .variables_iter()
            .map(|v| reduced[v].index_in_distribution())
            .collect::<Vec<_>>();
        assert_eq!(
            vec![Some(1), Some(0), Some(2), Some(1), Some(0), None],
            in_distribution
        );
        assert_eq!(
            vec![lit(6), lit(-2), lit(-5)],
            reduced[c(0)].literals().to_vec()
        );
        assert_eq!(VariableIndex(3), reduced[DistributionIndex(1)].start());
        // The labels follow the values: the search state of the reduced problem takes them by
        // their index in the input
        let state = SearchState::new(&reduced, &w.labels);
        let labels = reduced
            .variables_iter()
            .take(5)
            .map(|v| state.label(v).to_linear())
            .collect::<Vec<_>>();
        for (got, expected) in labels.iter().zip([0.5, 0.2, 0.2, 0.7, 0.3]) {
            assert!((got - expected).abs() < 1e-15, "{labels:?}");
        }
    }

    /// The reduced problem of `preprocess`, which must not find a conflict
    fn reduced(w: &Weighted) -> Reduced<LogProbability> {
        match preprocess(&w.problem, &w.labels) {
            Preprocessing::Reduced(reduced) => reduced,
            Preprocessing::Unsatisfiable => panic!("a conflict"),
        }
    }

    fn leaf(distribution: usize, value: usize) -> (usize, usize) {
        (distribution, value)
    }

    /// The (distribution, value) of each leaf
    fn named(leaves: &[Leaf]) -> Vec<(usize, usize)> {
        leaves.iter().map(Leaf::name).collect()
    }

    /// Whether `factor`, rounded down and up, brackets `count` closely
    fn brackets(factor: &(LogProbability, LogProbability), count: f64) -> bool {
        let (down, up) = factor;
        down.ln() <= count.ln() && count.ln() <= up.ln() && up.ln() - down.ln() < 1e-14
    }

    #[test]
    fn preprocessing_sets_the_values_labelled_zero_to_false() {
        // A = {1: 0.5, 2: 0, 3: 0.5}, 4 <- 1 and not 4: 2 is impossible, 1 is false, so 3, the
        // last value of A, is true; no clause is left, and the count is 0.5
        let w = weighted(&[vec![0.5, 0.0, 0.5]], &[vec![4, -1], vec![-4]]);
        let reduced = reduced(&w);
        assert_eq!(0, reduced.problem.number_clauses());
        assert!(brackets(&reduced.factor, 0.5), "{:?}", reduced.factor);
        assert_eq!(vec![leaf(0, 2)], named(&reduced.forced));
        assert!(reduced.free.is_empty());
    }

    #[test]
    fn a_conflict_makes_the_problem_unsatisfiable() {
        let w = weighted(&[vec![0.5, 0.5]], &[vec![3], vec![-3]]);
        assert!(matches!(
            preprocess(&w.problem, &w.labels),
            Preprocessing::Unsatisfiable
        ));
    }

    #[test]
    fn without_clause_left_the_factor_is_the_count() {
        // two_paths with the fact 1: 5 holds, so 3 is false (C1 and not 6), and 4 is true. The
        // formula holds iff 1 and 4: P = 0.6 * 0.3, the labels of the two values set to true.
        let w = two_paths_weighted(&[vec![1]]);
        let reduced = reduced(&w);
        assert_eq!(0, reduced.problem.number_clauses());
        assert!(brackets(&reduced.factor, 0.6 * 0.3), "{:?}", reduced.factor);
        let mut forced = named(&reduced.forced);
        forced.sort();
        assert_eq!(vec![leaf(0, 0), leaf(1, 1)], forced);
        assert!(reduced.free.is_empty());
    }

    #[test]
    fn a_distribution_left_in_no_clause_is_in_the_factor_and_out_of_the_problem() {
        // A = {1: 0.4, 2: 0.3, 3: 0.3}, B = {4, 5}, C = {6, 7}, not 1, 8 <- 4, 6 and not 8: 1 is
        // false, A is left in no clause with 2 and 3 (a mass of 0.6), and the clause on B and C
        // is left
        let w = weighted(
            &[vec![0.4, 0.3, 0.3], vec![0.5, 0.5], vec![0.3, 0.7]],
            &[vec![-1], vec![8, -4, -6], vec![-8]],
        );
        let reduced = reduced(&w);
        assert!(brackets(&reduced.factor, 0.6), "{:?}", reduced.factor);
        assert!(reduced.forced.is_empty());
        assert_eq!(
            vec![vec![leaf(0, 1), leaf(0, 2)]],
            reduced.free.iter().map(|f| named(f)).collect::<Vec<_>>()
        );
        let problem = &reduced.problem;
        assert_eq!(1, problem.number_clauses());
        let old = problem
            .distributions_iter()
            .map(|d| problem[d].old_index())
            .collect::<Vec<_>>();
        assert_eq!(vec![1, 2], old);
    }

    #[test]
    fn the_order_of_the_values_is_that_of_the_semiring() {
        use crate::semiring::Boolean;
        // Decreasing: true before false, and equal elements keep their order
        assert_eq!(Ordering::Less, decreasing(&Boolean(true), &Boolean(false)));
        assert_eq!(
            Ordering::Greater,
            decreasing(&Boolean(false), &Boolean(true))
        );
        assert_eq!(Ordering::Equal, decreasing(&Boolean(true), &Boolean(true)));
    }
}
