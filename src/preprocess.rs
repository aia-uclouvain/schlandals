use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::problem::*;
use crate::propagator::Propagator;
use crate::search_state::SearchState;
use crate::semiring::LogProbability;
use rustc_hash::FxHashMap;

pub(crate) struct Preprocessor<'b> {
    /// Implication problem of the input CNF formula
    problem: &'b Problem,
    /// State manager that allows to retrieve previous values when backtracking in the search tree
    state: &'b mut SearchState,
    /// The propagator
    propagator: &'b mut Propagator,
    /// component extractor
    component_extractor: &'b mut ComponentExtractor,
}

impl<'b> Preprocessor<'b> {
    pub(crate) fn new(
        problem: &'b Problem,
        state: &'b mut SearchState,
        propagator: &'b mut Propagator,
        component_extractor: &'b mut ComponentExtractor,
    ) -> Self {
        Self {
            problem,
            state,
            propagator,
            component_extractor,
        }
    }

    /// Propagates the values of weight 0 (to false) and the unit clauses. Returns `None` if the
    /// problem has no model, and otherwise the mass of the propagation, rounded down and up: the
    /// weights of the values set to true and the remaining masses of the distributions left in
    /// no clause.
    pub(crate) fn preprocess(&mut self) -> Option<(LogProbability, LogProbability)> {
        for variable in self.problem.variables_iter() {
            if self.problem[variable].is_probabilitic()
                && self.problem[variable].weight().unwrap() == 0.0
            {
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
/// are all kept, unchanged.
pub(crate) fn reduce(problem: &Problem, state: &SearchState) -> Reduction {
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
    let (variables, distributions) = if clauses.is_empty() {
        (
            numbered(problem.variables_iter(), VariableIndex),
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
            problem.variables_iter().filter(|v| {
                let in_kept_clause = problem[*v]
                    .clauses_positive()
                    .iter()
                    .chain(problem[*v].clauses_negative())
                    .any(|c| clauses.contains_key(c));
                let in_kept_distribution = problem[*v]
                    .distribution()
                    .is_some_and(|d| distributions.contains_key(&d));
                !state.is_fixed(*v) && (in_kept_clause || in_kept_distribution)
            }),
            VariableIndex,
        );
        (variables, distributions)
    };
    Reduction {
        problem: problem.reduced(&variables, &distributions, &clauses),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{lit, two_paths};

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
        let mut state = SearchState::new(&problem);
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
        let mut state = SearchState::new(&problem);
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
        let mut state = SearchState::new(&problem);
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
        let mut state = SearchState::new(&problem);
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
        let mut state = SearchState::new(&problem);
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
}
