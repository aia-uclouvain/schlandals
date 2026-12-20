//! The structure of a problem, as a search sees it after preprocessing.
//!
//! [`structure`] preprocesses the problem as [`crate::search::solve`] does, then measures the
//! existential graph of what is left: one vertex per existential variable, two adjacent when they
//! share a clause or a distribution. On a probabilistic graph, it is the input graph restricted to
//! what can be on a path from the source to the target, without them. See [`Structure`] for the
//! measures.

use crate::decomposition::{ExistentialGraph, beam_order, default_beam};
use crate::error::Result;
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::preprocess::{Preprocessing, preprocess};
use crate::semiring::OrderedSemiring;

/// The measures of the existential graph of a problem after preprocessing (see the module
/// documentation)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Structure {
    /// The distributions, existential variables and clauses left by preprocessing
    pub distributions: usize,
    pub existential_variables: usize,
    pub clauses: usize,
    /// The largest frontier of the order the `BeamFrontier` branching follows: its vertex
    /// separation number, an upper bound on the pathwidth
    pub sweep_width: usize,
}

/// The structure of `problem` after preprocessing with `labels`, `None` if preprocessing finds it
/// unsatisfiable (see the module documentation)
///
/// # Errors
///
/// [`crate::Error::InvalidArgument`] if `labels` are not those of the distributions of `problem`.
pub fn structure<S: OrderedSemiring>(
    problem: &Problem,
    labels: &Labels<S>,
) -> Result<Option<Structure>> {
    labels.check(problem)?;
    Ok(match preprocess(problem, labels) {
        Preprocessing::Unsatisfiable => None,
        Preprocessing::Reduced(reduced) => Some(measure(&reduced.problem)),
    })
}

/// The structure of `problem` as it is
fn measure(problem: &Problem) -> Structure {
    let g = ExistentialGraph::of(problem);
    let n = g.graph.number_vertices();
    Structure {
        distributions: problem.number_distributions(),
        existential_variables: n,
        clauses: problem.number_clauses(),
        sweep_width: beam_order(&g.graph, &g.roots, default_beam(n)).1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomposition::tests::graph_query;
    use crate::modelling::labels::Labels;
    use crate::modelling::problem::examples::{two_paths, two_paths_labels, weighted};
    use crate::semiring::LogProbability;

    #[test]
    fn the_structure_of_a_graph_query_is_that_of_the_graph() {
        // A 3 x 4 grid from a corner (0) to the opposite one (11): preprocessing removes both,
        // and the graph measured is the grid without these two corners
        let at = |r: usize, c: usize| 4 * r + c;
        let mut edges = vec![];
        for r in 0..3 {
            for c in 0..4 {
                if c + 1 < 4 {
                    edges.push((at(r, c), at(r, c + 1)));
                }
                if r + 1 < 3 {
                    edges.push((at(r, c), at(r + 1, c)));
                }
            }
        }
        let problem = graph_query(12, &edges, 0, 11);
        let weights = vec![vec![0.5, 0.5]; edges.len()];
        let labels = Labels::<LogProbability>::from_weights(&problem, &weights).unwrap();
        let s = structure(&problem, &labels).unwrap().unwrap();
        assert_eq!(10, s.existential_variables);
        assert_eq!(edges.len(), s.distributions);
        // A sweep of a 3-row grid keeps about a column in its frontier, and the cycles left need
        // at least two vertices in it
        assert!((2..=4).contains(&s.sweep_width), "{s:?}");
    }

    #[test]
    fn the_structure_is_measured_after_preprocessing() {
        // two_paths: A = {1, 2}, B = {3, 4}; 5 <- 1; 6 <- 5, 3; 5 <- 2, 4; not 6. Preprocessing
        // sets 6 to false and leaves 5 <- 1; not (5 and 3); 5 <- 2, 4: one existential variable
        let s = structure(&two_paths(), &two_paths_labels())
            .unwrap()
            .unwrap();
        assert_eq!(
            Structure {
                distributions: 2,
                existential_variables: 1,
                clauses: 3,
                sweep_width: 0,
            },
            s
        );
        // An unsatisfiable problem: a fact contradicted
        let w = weighted(&[vec![0.6, 0.4]], &[vec![3], vec![-3]]);
        assert_eq!(None, structure(&w.problem, &w.labels).unwrap());
    }

    #[test]
    fn labels_of_another_problem_are_refused() {
        let w = weighted(&[vec![0.5, 0.5]], &[vec![-1]]);
        assert!(structure(&two_paths(), &w.labels).is_err());
    }
}
