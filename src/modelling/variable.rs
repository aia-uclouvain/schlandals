//! An implementation of a variable in Schlandals. A variable is the core unit
//! for reasoning in schlandals as they define the distributions.
//!
//! This holds what does not change during the search. The value of the variable and the clauses
//! in which it is still constrained are in the search state (`crate::search_state`).

use super::index::{ClauseIndex, DistributionIndex, push_if_not_last, rename_clauses};
use malachite::rational::Rational;
use rustc_hash::FxHashMap;

/// Data structure that actually holds the data of a  variable of the input problem
#[derive(Debug)]
pub struct Variable {
    /// The id of the variable in the input problem
    id: usize,
    /// The weight of the variable. None if the variable is deterministic
    weight: Option<Rational>,
    /// Index of the variable in the distribution (from the initial problem, after sorting them by
    /// weight)
    index_in_distribution: Option<usize>,
    /// The distribution in which the variable is.  None if the variable is deterministic
    distribution: Option<DistributionIndex>,
    /// The clauses in which the variable appears with positive polarity, in the order in which
    /// they were added
    clauses_positive: Vec<ClauseIndex>,
    /// The clauses in which the variable appears with negative polarity, in the order in which
    /// they were added
    clauses_negative: Vec<ClauseIndex>,
    /// Random u64 associated to the variable, used for hash computation
    hash: u64,
}

impl Variable {
    pub(super) fn new(
        id: usize,
        weight: Option<Rational>,
        index_in_distribution: Option<usize>,
        distribution: Option<DistributionIndex>,
        hash: u64,
    ) -> Self {
        Self {
            id,
            weight,
            index_in_distribution,
            distribution,
            clauses_positive: vec![],
            clauses_negative: vec![],
            hash,
        }
    }

    /// Sets the weight of the variable to the given value
    pub(super) fn set_weight(&mut self, weight: Rational) {
        self.weight = Some(weight);
    }

    /// Sets the index of the variable in the distribution
    pub(super) fn set_distribution_index(&mut self, index: usize) {
        self.index_in_distribution = Some(index);
    }

    /// Set the distribution of the variable to the given distribution
    pub(super) fn set_distribution(&mut self, distribution: DistributionIndex) {
        self.distribution = Some(distribution);
    }

    /// Returns the distribution of the variable
    pub fn distribution(&self) -> Option<DistributionIndex> {
        self.distribution
    }

    /// Returns true iff the variable is probabilistic
    pub fn is_probabilitic(&self) -> bool {
        self.weight.is_some()
    }

    /// Returns the weight of the variable
    pub fn weight(&self) -> Option<Rational> {
        self.weight.clone()
    }

    pub fn index_in_distribution(&self) -> Option<usize> {
        self.index_in_distribution
    }

    /// Returns the initial index of the variable in the problem
    pub fn old_index(&self) -> usize {
        self.id
    }

    /// Adds the clause in the positive occurence list
    pub(super) fn add_clause_positive_occurence(&mut self, clause: ClauseIndex) {
        push_if_not_last(&mut self.clauses_positive, clause);
    }

    /// Adds the clause in the negative occurence list
    pub(super) fn add_clause_negative_occurence(&mut self, clause: ClauseIndex) {
        push_if_not_last(&mut self.clauses_negative, clause);
    }

    /// Returns the clauses in which the variable appears with a positive polarity
    pub fn clauses_positive(&self) -> &[ClauseIndex] {
        &self.clauses_positive
    }

    /// Returns the clauses in which the variable appears with a negative polarity
    pub fn clauses_negative(&self) -> &[ClauseIndex] {
        &self.clauses_negative
    }

    pub(super) fn shrink_to_fit(&mut self) {
        self.clauses_positive.shrink_to_fit();
        self.clauses_negative.shrink_to_fit();
    }

    /// Returns the hash of the variable
    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Returns this variable in a reduced problem, with its distribution and clauses renamed
    pub(super) fn reduced(
        &self,
        distributions_map: &FxHashMap<DistributionIndex, DistributionIndex>,
        clauses_map: &FxHashMap<ClauseIndex, ClauseIndex>,
    ) -> Variable {
        let mut variable = Variable {
            id: self.id,
            weight: self.weight.clone(),
            index_in_distribution: self.index_in_distribution,
            distribution: self.distribution.map(|d| distributions_map[&d]),
            clauses_positive: self.clauses_positive.clone(),
            clauses_negative: self.clauses_negative.clone(),
            hash: self.hash,
        };
        variable.rename_clauses(clauses_map);
        variable
    }

    /// Renames the clauses in which the variable appears, dropping the ones not in the map
    pub(super) fn rename_clauses(&mut self, map: &FxHashMap<ClauseIndex, ClauseIndex>) {
        rename_clauses(&mut self.clauses_positive, map);
        rename_clauses(&mut self.clauses_negative, map);
    }
}

impl std::fmt::Display for Variable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "V{}", self.id + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_variable_without_weight_is_deterministic() {
        let v = Variable::new(0, None, None, None, 0);
        assert!(!v.is_probabilitic());
        assert_eq!(None, v.distribution());
    }

    #[test]
    fn occurrences_keep_their_order_without_duplicates() {
        let mut v = Variable::new(0, None, None, None, 0);
        for c in [0, 2, 2, 5] {
            v.add_clause_positive_occurence(ClauseIndex(c));
        }
        v.add_clause_negative_occurence(ClauseIndex(1));
        v.add_clause_negative_occurence(ClauseIndex(1));
        assert_eq!(
            &[ClauseIndex(0), ClauseIndex(2), ClauseIndex(5)],
            v.clauses_positive()
        );
        assert_eq!(&[ClauseIndex(1)], v.clauses_negative());
    }

    #[test]
    fn renaming_the_clauses_renames_both_polarities() {
        let mut v = Variable::new(0, None, None, None, 0);
        v.add_clause_positive_occurence(ClauseIndex(1));
        v.add_clause_positive_occurence(ClauseIndex(3));
        v.add_clause_negative_occurence(ClauseIndex(2));
        let map: FxHashMap<ClauseIndex, ClauseIndex> = [
            (ClauseIndex(3), ClauseIndex(0)),
            (ClauseIndex(2), ClauseIndex(1)),
        ]
        .into_iter()
        .collect();
        v.rename_clauses(&map);
        assert_eq!(&[ClauseIndex(0)], v.clauses_positive());
        assert_eq!(&[ClauseIndex(1)], v.clauses_negative());
    }
}
