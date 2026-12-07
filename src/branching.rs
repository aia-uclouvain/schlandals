use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::DistributionIndex;
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;

pub(crate) trait BranchingDecision {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState,
        component_extractor: &ComponentExtractor,
        component: ComponentIndex,
    ) -> Option<DistributionIndex>;
    fn init(&mut self, g: &Problem, state: &SearchState);
}

/// This heuristic selects the clause with the minimum in degree.
/// Then, it selects the first unfixed distribution from the clause.
#[derive(Default)]
pub(crate) struct MinInDegree {}

impl BranchingDecision for MinInDegree {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState,
        component_extractor: &ComponentExtractor,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut selected: Option<DistributionIndex> = None;
        let mut best_score = usize::MAX;
        for clause in component_extractor.component_iter(component) {
            if state.is_active(clause) {
                let score = state.number_constrained_parents(clause);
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

    fn init(&mut self, _g: &Problem, _state: &SearchState) {}
}

#[derive(Default)]
pub(crate) struct MinOutDegree {}

impl BranchingDecision for MinOutDegree {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState,
        component_extractor: &ComponentExtractor,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut selected: Option<DistributionIndex> = None;
        let mut best_score = usize::MAX;
        for clause in component_extractor.component_iter(component) {
            if state.is_active(clause) {
                let score = state.number_constrained_children(clause);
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

    fn init(&mut self, _g: &Problem, _state: &SearchState) {}
}

#[derive(Default)]
pub(crate) struct Dlcs {}

impl BranchingDecision for Dlcs {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState,
        component_extractor: &ComponentExtractor,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut distribution: Option<DistributionIndex> = None;
        let mut best_score = g.number_clauses();
        for d in component_extractor.component_distribution_iter(component) {
            let score = state.size(d);
            if score < best_score {
                best_score = score;
                distribution = Some(d);
            }
        }
        distribution
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState) {}
}

#[derive(Default)]
pub(crate) struct DLCSVar {}

impl BranchingDecision for DLCSVar {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState,
        component_extractor: &ComponentExtractor,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut distribution: Option<DistributionIndex> = None;
        let mut best_score = g.number_clauses();
        for d in component_extractor.component_distribution_iter(component) {
            let score = g[d]
                .iter_variables()
                .filter(|v| !state.is_fixed(*v))
                .map(|v| state.number_clauses(v))
                .max()
                .unwrap();
            if score < best_score {
                best_score = score;
                distribution = Some(d);
            }
        }
        distribution
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState) {}
}
