//! This module provide the implementation of a distribution in Schlandals.
//! A distribution is a set of variable that respects the following constraints:
//!     1. Every variable must have a weight
//!     2. The sum of the variables' weight must sum to 1
//!     3. In each model of the input formula, exactly one of the variables is set to true
//!
//! This holds what does not change during the search. The number of unfixed variables, the
//! remaining probability mass and the clauses still constraining the distribution are in the
//! search state (`crate::search_state`).

use super::index::{ClauseIndex, VariableIndex, push_if_not_last, rename_clauses};
use rustc_hash::FxHashMap;

/// A distribution of the input problem
#[derive(Debug)]
pub struct Distribution {
    /// Id of the distribution in the problem
    id: usize,
    /// First variable in the distribution
    first: VariableIndex,
    pub domain_size: usize,
    /// The clauses in which a variable of the distribution appears, in the order in which they
    /// were added. We assume that the distribution do not appear twice in the same clause.
    clauses: Vec<ClauseIndex>,
    /// Sum of the weights of the variables of the distribution
    total_mass: f64,
    /// Initial first variable of the distribution in the problem
    old_first: VariableIndex,
}

impl Distribution {
    pub(super) fn new(id: usize, first: VariableIndex, size: usize, total_mass: f64) -> Self {
        Self {
            id,
            first,
            domain_size: size,
            clauses: vec![],
            total_mass,
            old_first: first,
        }
    }

    pub(super) fn add_clause(&mut self, clause: ClauseIndex) {
        push_if_not_last(&mut self.clauses, clause);
    }

    pub(super) fn shrink_to_fit(&mut self) {
        self.clauses.shrink_to_fit();
    }

    /// Returns the clauses in which a variable of the distribution appears
    pub fn clauses(&self) -> &[ClauseIndex] {
        &self.clauses
    }

    /// Returns the sum of the weights of the variables of the distribution
    pub fn total_mass(&self) -> f64 {
        self.total_mass
    }

    /// Returns the initial index of the distribution in the problem
    pub fn old_index(&self) -> usize {
        self.id
    }

    /// Returns the initial first variable of the distribution in the problem
    pub fn old_first(&self) -> VariableIndex {
        self.old_first
    }

    /// Returns the start of the distribution in the vector of variables in the problem.
    pub fn start(&self) -> VariableIndex {
        self.first
    }

    pub(super) fn set_start(&mut self, start: VariableIndex) {
        self.first = start;
    }

    pub(super) fn set_domain_size(&mut self, domain_size: usize) {
        self.domain_size = domain_size;
    }

    /// Returns this distribution in a reduced problem, with its clauses renamed. Its first
    /// variable and number of values are set by the problem, which knows the kept variables.
    pub(super) fn reduced(
        &self,
        clauses_map: &FxHashMap<ClauseIndex, ClauseIndex>,
    ) -> Distribution {
        let mut distribution = Distribution {
            id: self.id,
            first: self.first,
            domain_size: self.domain_size,
            clauses: self.clauses.clone(),
            total_mass: self.total_mass,
            old_first: self.old_first,
        };
        distribution.rename_clauses(clauses_map);
        distribution
    }

    /// Renames the clauses of the distribution, dropping the ones not in the map
    pub(super) fn rename_clauses(&mut self, map: &FxHashMap<ClauseIndex, ClauseIndex>) {
        rename_clauses(&mut self.clauses, map);
    }

    // --- ITERATOR --- //

    /// Returns an iterator on the variables of the distribution
    pub fn iter_variables(&self) -> impl Iterator<Item = VariableIndex> + use<> {
        (self.first.0..(self.first.0 + self.domain_size)).map(VariableIndex)
    }
}

impl std::fmt::Display for Distribution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "D{}", self.id + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variables_of_a_distribution_are_contiguous() {
        let mut d = Distribution::new(0, VariableIndex(3), 3, 1.0);
        assert_eq!(
            vec![VariableIndex(3), VariableIndex(4), VariableIndex(5)],
            d.iter_variables().collect::<Vec<VariableIndex>>()
        );
        // After compaction, the distribution may start elsewhere and have fewer values.
        d.set_start(VariableIndex(0));
        d.set_domain_size(2);
        assert_eq!(
            vec![VariableIndex(0), VariableIndex(1)],
            d.iter_variables().collect::<Vec<VariableIndex>>()
        );
        assert_eq!(VariableIndex(3), d.old_first());
    }

    #[test]
    fn clauses_keep_their_order_without_duplicates_and_can_be_renamed() {
        let mut d = Distribution::new(0, VariableIndex(0), 2, 1.0);
        for c in [1, 1, 4, 6] {
            d.add_clause(ClauseIndex(c));
        }
        assert_eq!(
            &[ClauseIndex(1), ClauseIndex(4), ClauseIndex(6)],
            d.clauses()
        );
        let map: FxHashMap<ClauseIndex, ClauseIndex> = [
            (ClauseIndex(6), ClauseIndex(0)),
            (ClauseIndex(1), ClauseIndex(1)),
        ]
        .into_iter()
        .collect();
        d.rename_clauses(&map);
        assert_eq!(&[ClauseIndex(1), ClauseIndex(0)], d.clauses());
    }
}
