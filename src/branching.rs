use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::DistributionIndex;
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;

pub(crate) trait BranchingDecision<S: OrderedSemiring> {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component_extractor: &ComponentExtractor<S>,
        component: ComponentIndex,
    ) -> Option<DistributionIndex>;
    fn init(&mut self, g: &Problem, state: &SearchState<S>);
}

/// This heuristic selects the clause with the minimum in degree.
/// Then, it selects the first unfixed distribution from the clause.
#[derive(Default)]
pub(crate) struct MinInDegree {}

impl<S: OrderedSemiring> BranchingDecision<S> for MinInDegree {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component_extractor: &ComponentExtractor<S>,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut selected: Option<DistributionIndex> = None;
        let mut best_score = usize::MAX;
        for clause in component_extractor.component_iter(component) {
            if state.is_active(clause) {
                let score = state.number_constrained_parents(g, clause);
                if score < best_score
                    && let Some(d) = state.constrained_distribution(g, clause)
                {
                    selected = Some(d);
                    best_score = score;
                }
            }
        }
        selected
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState<S>) {}
}

#[derive(Default)]
pub(crate) struct MinOutDegree {}

impl<S: OrderedSemiring> BranchingDecision<S> for MinOutDegree {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component_extractor: &ComponentExtractor<S>,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut selected: Option<DistributionIndex> = None;
        let mut best_score = usize::MAX;
        for clause in component_extractor.component_iter(component) {
            if state.is_active(clause) {
                let score = state.number_constrained_children(g, clause);
                if score < best_score
                    && let Some(d) = state.constrained_distribution(g, clause)
                {
                    selected = Some(d);
                    best_score = score;
                }
            }
        }
        selected
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState<S>) {}
}

/// The distribution with the fewest values left (see `Branching::MinDomain`)
#[derive(Default)]
pub(crate) struct MinDomain {}

impl<S: OrderedSemiring> BranchingDecision<S> for MinDomain {
    fn branch_on(
        &mut self,
        _g: &Problem,
        state: &mut SearchState<S>,
        component_extractor: &ComponentExtractor<S>,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut distribution: Option<DistributionIndex> = None;
        let mut best_score = usize::MAX;
        for d in component_extractor.component_distribution_iter(component) {
            let score = state.size(d);
            if score < best_score {
                best_score = score;
                distribution = Some(d);
            }
        }
        distribution
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState<S>) {}
}

/// The distribution whose value in the most clauses is in the fewest (see
/// `Branching::MinMaxOccurrences`)
#[derive(Default)]
pub(crate) struct MinMaxOccurrences {}

impl<S: OrderedSemiring> BranchingDecision<S> for MinMaxOccurrences {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component_extractor: &ComponentExtractor<S>,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut distribution: Option<DistributionIndex> = None;
        let mut best_score = usize::MAX;
        for d in component_extractor.component_distribution_iter(component) {
            let score = g[d]
                .iter_variables()
                .filter(|v| !state.is_fixed(*v))
                .map(|v| state.number_clauses(g, v))
                .max()
                .unwrap();
            if score < best_score {
                best_score = score;
                distribution = Some(d);
            }
        }
        distribution
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState<S>) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caching::CachingScheme;
    use crate::common::Caching;
    use crate::modelling::builder::ProblemBuilder;
    use crate::modelling::problem::examples::labels;
    use crate::semiring::LogProbability;

    /// A = {1, 2}, B = {3, 4}, and the clauses 5 <- 1, 3 and not (5 and 1 and 3): two clauses,
    /// as many as the values of each distribution, and values 1 and 3 are in both.
    fn problem() -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_distribution(2).unwrap();
        for clause in [vec![5, -1, -3], vec![-5, -1, -3]] {
            builder.add_clause(clause).unwrap();
        }
        builder.build()
    }

    fn branch(heuristic: &mut dyn BranchingDecision<LogProbability>) -> Option<DistributionIndex> {
        let problem = problem();
        let labels = labels(&problem, &[vec![0.6, 0.4], vec![0.7, 0.3]]);
        let mut state = SearchState::new(&problem, &labels);
        let extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        heuristic.init(&problem, &state);
        heuristic.branch_on(&problem, &mut state, &extractor, ComponentIndex(0))
    }

    #[test]
    fn every_heuristic_finds_a_distribution_whatever_the_number_of_clauses() {
        // MinDomain and MinMaxOccurrences only accepted a score below the number of clauses of the
        // problem: here every score is 2 (the number of values left for MinDomain, the most
        // clauses a value is in for MinMaxOccurrences), so they found no distribution and the
        // search panicked.
        assert!(branch(&mut MinInDegree::default()).is_some());
        assert!(branch(&mut MinOutDegree::default()).is_some());
        assert!(branch(&mut MinDomain::default()).is_some());
        assert!(branch(&mut MinMaxOccurrences::default()).is_some());
    }

    #[test]
    fn min_domain_takes_the_distribution_with_the_fewest_values_left() {
        // Both have two values: the first one is kept
        assert_eq!(
            Some(DistributionIndex(0)),
            branch(&mut MinDomain::default())
        );
    }
}
