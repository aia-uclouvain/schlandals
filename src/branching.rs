//! The heuristics that choose the distribution to branch on.
//!
//! Both read the implication graph of the active clauses (see `crate::search_state`): a clause
//! $p$ is a parent of $c$ when the head of $p$ is in the body of $c$. `MinInDegree` takes a
//! clause with the fewest parents, so the search starts at the roots of the graph and descends it;
//! `MinOutDegree` takes a clause with the fewest children, and climbs it from the queries. The
//! distribution branched on is the first unfixed one in the literals of the clause.
//!
//! **Ties.** Most clauses tie on their degree (at the roots, every in-degree is 0), so the rule
//! that breaks the ties decides much of the search. It depends on the sub-problem only, never on
//! the order in which the data structures list the clauses: that order is permuted by what the
//! search did before, and a sub-problem reached by two paths would branch differently, and share
//! fewer cache entries (randomised tie-breaking makes Cachet slower for that reason: Sang, Beame
//! and Kautz, "Heuristics for Fast Exact Model Counting", SAT 2005). A tie is broken by the degree
//! in the other direction, largest first: the root whose decision reaches the most clauses below
//! it, or the query reached from the most clauses above it. This is the second criterion of
//! dom/deg (Bessière and Régin, "MAC and Combined Heuristics", CP 1996) and of DSATUR (Brélaz,
//! 1979). A tie that remains is broken by the clause index, last.
//!
//! **`BeamFrontier`** follows a static order instead, computed once on the problem left by
//! preprocessing: an order of the existential variables with a small frontier, found by beam
//! search from the roots of the implication graph (see `crate::decomposition`). A clause is
//! reached at the position of the last of its existential variables in the order (0 without
//! any), and a distribution at the first position at which one of its clauses is reached: its
//! rank. It branches on the unfixed distribution of an active clause of the component with the
//! smallest rank, then the smallest index. On a probabilistic graph, the order is an order of the
//! nodes from the source, and an edge is decided when both its ends are in the order: the search
//! sweeps the graph from the source and the sub-problems it meets differ by the state of the
//! frontier. The ranks are fixed, so the choice depends on the sub-problem only.

use crate::components::{ComponentExtractor, ComponentIndex};
use crate::decomposition::{ExistentialGraph, beam_order, default_beam};
use crate::modelling::index::{ClauseIndex, DistributionIndex};
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;
use std::cmp::Reverse;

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

/// The key of a clause in `smallest_degree`: its degree, its degree in the other direction
/// (largest first) and its index
type Key = (usize, Reverse<usize>, usize);

/// The first unfixed distribution of the active clause of `component` with the smallest key
/// `(degree, Reverse(other), index)`: the degree, then the degree in the other direction, largest
/// first, then the index of the clause (see the module documentation). `other` is only asked of
/// the clauses that do not have a larger degree than the best one so far.
fn smallest_degree<S: OrderedSemiring>(
    g: &Problem,
    state: &SearchState<S>,
    component_extractor: &ComponentExtractor<S>,
    component: ComponentIndex,
    degree: impl Fn(ClauseIndex) -> usize,
    other: impl Fn(ClauseIndex) -> usize,
) -> Option<DistributionIndex> {
    let mut selected: Option<(DistributionIndex, Key)> = None;
    for clause in component_extractor.component_iter(component) {
        if !state.is_active(clause) {
            continue;
        }
        let first = degree(clause);
        if selected.is_some_and(|(_, best)| first > best.0) {
            continue;
        }
        let Some(distribution) = state.constrained_distribution(g, clause) else {
            continue;
        };
        let key = (first, Reverse(other(clause)), clause.0);
        if selected.is_none_or(|(_, best)| key < best) {
            selected = Some((distribution, key));
        }
    }
    selected.map(|(distribution, _)| distribution)
}

/// A clause with the fewest active parents, then the most active children (see
/// `Branching::MinInDegree`)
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
        smallest_degree(
            g,
            state,
            component_extractor,
            component,
            |c| state.number_constrained_parents(g, c),
            |c| state.number_constrained_children(g, c),
        )
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState<S>) {}
}

/// A clause with the fewest active children, then the most active parents (see
/// `Branching::MinOutDegree`)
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
        smallest_degree(
            g,
            state,
            component_extractor,
            component,
            |c| state.number_constrained_children(g, c),
            |c| state.number_constrained_parents(g, c),
        )
    }

    fn init(&mut self, _g: &Problem, _state: &SearchState<S>) {}
}

/// The unfixed distribution of smallest rank in the active clauses (see `Branching::BeamFrontier`
/// and the module documentation)
#[derive(Default)]
pub(crate) struct BeamFrontier {
    /// The rank of each distribution, `usize::MAX` for one in no clause
    rank: Vec<usize>,
}

impl BeamFrontier {
    /// The ranks of the distributions of `g` (see the module documentation)
    fn ranks(g: &Problem) -> Vec<usize> {
        let existential = ExistentialGraph::of(g);
        let n = existential.graph.number_vertices();
        let (order, _) = beam_order(&existential.graph, &existential.roots, default_beam(n));
        // Positions from 1, so that a clause without an existential variable is reached first
        let mut position = vec![0; n];
        for (i, &v) in order.iter().enumerate() {
            position[v] = i + 1;
        }
        let mut rank = vec![usize::MAX; g.number_distributions()];
        for clause in g.clauses_iter() {
            let reached = g[clause]
                .iter_variables()
                .filter_map(|v| existential.vertex(v))
                .map(|v| position[v])
                .max()
                .unwrap_or(0);
            for v in g[clause].iter_variables() {
                if let Some(d) = g[v].distribution() {
                    rank[d.0] = rank[d.0].min(reached);
                }
            }
        }
        rank
    }
}

impl<S: OrderedSemiring> BranchingDecision<S> for BeamFrontier {
    fn branch_on(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component_extractor: &ComponentExtractor<S>,
        component: ComponentIndex,
    ) -> Option<DistributionIndex> {
        let mut selected: Option<(usize, DistributionIndex)> = None;
        for clause in component_extractor.component_iter(component) {
            if !state.is_active(clause) {
                continue;
            }
            for v in g[clause].iter_variables() {
                if state.is_fixed(v) {
                    continue;
                }
                if let Some(d) = g[v].distribution() {
                    let key = (self.rank[d.0], d);
                    if selected.is_none_or(|best| key < best) {
                        selected = Some(key);
                    }
                }
            }
        }
        selected.map(|(_, d)| d)
    }

    fn init(&mut self, g: &Problem, _state: &SearchState<S>) {
        self.rank = Self::ranks(g);
    }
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
        builder.add_existential_variable();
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
        // MinDomain and MinMaxOccurrences (since removed) only accepted a score below the number
        // of clauses of the problem, found no distribution here, and the search panicked
        assert!(branch(&mut MinInDegree::default()).is_some());
        assert!(branch(&mut MinOutDegree::default()).is_some());
        assert!(branch(&mut BeamFrontier::default()).is_some());
    }

    #[test]
    fn the_rank_of_an_edge_is_the_position_of_its_last_end() {
        // A path 0 - 1 - 2 - 3 from 0 to 3, its edges given in the order (2, 3), (0, 1), (1, 2).
        // Before preprocessing, the root is node 0 (a fact), and the order 0, 1, 2, 3
        let problem = crate::decomposition::tests::graph_query(4, &[(2, 3), (0, 1), (1, 2)], 0, 3);
        assert_eq!(vec![4, 2, 3], BeamFrontier::ranks(&problem));
        // The search takes the edge (0, 1) first, then (1, 2), then (2, 3)
        let weights = vec![vec![0.5, 0.5]; 3];
        let labels = labels(&problem, &weights);
        let mut state = SearchState::new(&problem, &labels);
        let extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        let mut heuristic = BeamFrontier::default();
        BranchingDecision::<LogProbability>::init(&mut heuristic, &problem, &state);
        let chosen = heuristic.branch_on(&problem, &mut state, &extractor, ComponentIndex(0));
        assert_eq!(Some(DistributionIndex(1)), chosen);
    }

    #[test]
    fn a_clause_without_existential_variable_is_reached_first() {
        // A = {1, 2}, B = {3, 4}, C = {5, 6}; existential 7; 7 <- 1; not (7 and 3); not (2 and 5):
        // the last clause has no existential variable, so C (and A) have rank 0, B rank 1
        let mut builder = ProblemBuilder::new();
        for _ in 0..3 {
            builder.add_distribution(2).unwrap();
        }
        builder.add_existential_variable();
        for clause in [vec![7, -1], vec![-7, -3], vec![-2, -5]] {
            builder.add_clause(clause).unwrap();
        }
        assert_eq!(vec![0, 1, 0], BeamFrontier::ranks(&builder.build()));
    }

    /// A = {1, 2}, B = {3, 4}, C = {5, 6}, and the clauses C0 = 7 <- 1, C1 = 8 <- 3,
    /// C2 = not (8 and 5), C3 = not (8 and 6), C4 = not (7 and 2), C5 = 7 <- 4. The roots C0, C1
    /// and C5 have 1, 2 and 1 children; the leaves C2, C3 and C4 have 1, 1 and 2 parents.
    fn graph() -> Problem {
        let mut builder = ProblemBuilder::new();
        for _ in 0..3 {
            builder.add_distribution(2).unwrap();
        }
        builder.add_existential_variables(2);
        for clause in [
            vec![7, -1],
            vec![8, -3],
            vec![-8, -5],
            vec![-8, -6],
            vec![-7, -2],
            vec![7, -4],
        ] {
            builder.add_clause(clause).unwrap();
        }
        builder.build()
    }

    fn branch_on_graph(
        heuristic: &mut dyn BranchingDecision<LogProbability>,
    ) -> Option<DistributionIndex> {
        let problem = graph();
        let labels = labels(&problem, &[vec![0.5, 0.5], vec![0.5, 0.5], vec![0.5, 0.5]]);
        let mut state = SearchState::new(&problem, &labels);
        let extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        heuristic.branch_on(&problem, &mut state, &extractor, ComponentIndex(0))
    }

    #[test]
    fn a_tie_on_the_degree_goes_to_the_largest_degree_in_the_other_direction() {
        // Three roots: C1, which has the most children, is taken before C0, of a lower index,
        // and the search branches on its distribution B
        assert_eq!(
            Some(DistributionIndex(1)),
            branch_on_graph(&mut MinInDegree::default())
        );
        // Three leaves: C4, which has the most parents, is taken before C2 and C3; its first
        // unfixed distribution is A (value 2)
        assert_eq!(
            Some(DistributionIndex(0)),
            branch_on_graph(&mut MinOutDegree::default())
        );
    }

    #[test]
    fn a_tie_on_both_degrees_goes_to_the_lowest_clause_index() {
        // C0 = 7 <- 1, C1 = 8 <- 3, C2 = not (8 and 5), C3 = not (7 and 2): the roots C0 and C1
        // have one child each, and the leaves C2 and C3 one parent each. MinInDegree takes C0,
        // whose distribution is A; MinOutDegree takes C2, whose only distribution is C.
        let mut builder = ProblemBuilder::new();
        for _ in 0..3 {
            builder.add_distribution(2).unwrap();
        }
        builder.add_existential_variables(2);
        for clause in [vec![7, -1], vec![8, -3], vec![-8, -5], vec![-7, -2]] {
            builder.add_clause(clause).unwrap();
        }
        let problem = builder.build();
        let labels = labels(&problem, &[vec![0.5, 0.5], vec![0.5, 0.5], vec![0.5, 0.5]]);
        let mut state = SearchState::new(&problem, &labels);
        let extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        for (heuristic, expected) in [
            (
                &mut MinInDegree::default() as &mut dyn BranchingDecision<LogProbability>,
                0,
            ),
            (&mut MinOutDegree::default(), 2),
        ] {
            let chosen = heuristic.branch_on(&problem, &mut state, &extractor, ComponentIndex(0));
            assert_eq!(Some(DistributionIndex(expected)), chosen);
        }
    }
}
