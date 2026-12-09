use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::problem::*;
use crate::propagator::Propagator;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;

pub(crate) struct Preprocessor<'b, S> {
    /// Implication problem of the input CNF formula
    problem: &'b Problem,
    /// State manager that allows to retrieve previous values when backtracking in the search tree
    state: &'b mut SearchState<S>,
    /// The propagator
    propagator: &'b mut Propagator<S>,
    /// component extractor
    component_extractor: &'b mut ComponentExtractor<S>,
}

impl<'b, S: OrderedSemiring> Preprocessor<'b, S> {
    pub(crate) fn new(
        problem: &'b Problem,
        state: &'b mut SearchState<S>,
        propagator: &'b mut Propagator<S>,
        component_extractor: &'b mut ComponentExtractor<S>,
    ) -> Self {
        Self {
            problem,
            state,
            propagator,
            component_extractor,
        }
    }

    /// Propagates the values labelled $\bar 0$ (to false) and the unit clauses. Returns `None` if
    /// the problem has no model, and otherwise the mass of the propagation, rounded down and up:
    /// the labels of the values set to true and the remaining masses of the distributions left in
    /// no clause.
    pub(crate) fn preprocess(&mut self) -> Option<(S, S)> {
        for variable in self.problem.variables_iter() {
            if self.problem[variable].is_probabilitic() && self.state.label(variable).is_zero() {
                self.propagator.add_to_propagation_stack(variable, false);
            }
        }

        // Find unit clauses
        for clause in self.problem.clauses_iter() {
            if self.state.is_unit(self.problem, clause) {
                let l = self.state.unit_literal(self.problem, clause);
                self.propagator
                    .add_to_propagation_stack(l.to_variable(), l.is_positive());
            }
        }

        for l in self
            .problem
            .clauses_iter()
            .filter(|c| self.state.is_unit(self.problem, *c))
            .map(|c| self.state.unit_literal(self.problem, c))
        {
            self.propagator
                .add_to_propagation_stack(l.to_variable(), l.is_positive());
        }

        match self.propagator.propagate(
            self.problem,
            self.state,
            ComponentIndex(0),
            self.component_extractor,
        ) {
            Err(_) => None,
            Ok(_) => Some(self.propagator.get_propagation_prob()),
        }
    }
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
    use crate::modelling::problem::examples::{lit, two_paths, two_paths_labels, weighted};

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
        state.deactivate(c(0));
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
        assert_eq!(&[c(1)][..], reduced[c(0)].parents());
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
        state.deactivate(c(3));
        state.set_variable(&problem, VariableIndex(5), false);
        let reduction = reduce(&problem, &state);
        let reduced = &reduction.problem;
        assert_eq!(3, reduced.number_clauses());
        assert_eq!(5, reduced.number_variables());
        assert_eq!(vec![lit(-5), lit(-3)], reduced[c(1)].literals().to_vec());
        assert_eq!(1, reduced[c(1)].initial_number_deterministic_in_body());
        assert!(reduced[c(1)].children().is_empty());
    }

    #[test]
    fn a_distribution_keeps_only_its_unfixed_values() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        // Value 1 of the first distribution is false, so C0 = 5 <- 1 is satisfied.
        state.set_variable(&problem, VariableIndex(0), false);
        state.deactivate(c(0));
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
        state.deactivate(c(0));
        state.deactivate(c(2));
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
            state.deactivate(clause);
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

    #[test]
    fn preprocessing_sets_the_values_labelled_zero_to_false() {
        // A = {1: 0.5, 2: 0, 3: 0.5}, 4 <- 1 and not 4: 2 is impossible, 1 is false, and A keeps
        // the mass of 3 only
        let w = weighted(&[vec![0.5, 0.0, 0.5]], &[vec![4, -1], vec![-4]]);
        let mut state = SearchState::new(&w.problem, &w.labels);
        let mut propagator = Propagator::new(&mut state);
        let mut extractor = ComponentExtractor::new(
            &w.problem,
            crate::caching::CachingScheme::new(crate::common::Caching::Hybrid),
            &mut state,
        );
        propagator.init(w.problem.number_clauses());
        let (down, up) = Preprocessor::new(&w.problem, &mut state, &mut propagator, &mut extractor)
            .preprocess()
            .unwrap();
        assert_eq!(Some(false), state.value(VariableIndex(1)));
        assert_eq!(Some(false), state.value(VariableIndex(0)));
        assert!(
            down.ln() <= 0.5f64.ln() && 0.5f64.ln() <= up.ln(),
            "{down:?} {up:?}"
        );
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
