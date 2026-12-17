//! This module provide the implementation of a distribution in Schlandals.
//! A distribution is a set of variable that respects the following constraints:
//!     1. Every variable must have a weight
//!     2. The sum of the variables' weight must sum to 1
//!     3. In each model of the input formula, exactly one of the variables is set to true
//!
//! This holds what does not change during the search. The number of unfixed variables, the
//! remaining probability mass and the clauses still constraining the distribution (read from the
//! literals of the clauses) are in the search state (`crate::search_state`).

use super::index::VariableIndex;

/// A distribution of the input problem
#[derive(Debug)]
pub(crate) struct Distribution {
    /// Id of the distribution in the problem
    id: usize,
    /// First variable in the distribution
    first: VariableIndex,
    pub(crate) domain_size: usize,
}

impl Distribution {
    pub(super) fn new(id: usize, first: VariableIndex, size: usize) -> Self {
        Self {
            id,
            first,
            domain_size: size,
        }
    }

    /// Returns the initial index of the distribution in the problem
    pub(crate) fn old_index(&self) -> usize {
        self.id
    }

    /// Returns the start of the distribution in the vector of variables in the problem.
    #[cfg(test)]
    pub(crate) fn start(&self) -> VariableIndex {
        self.first
    }

    pub(super) fn set_start(&mut self, start: VariableIndex) {
        self.first = start;
    }

    pub(super) fn set_domain_size(&mut self, domain_size: usize) {
        self.domain_size = domain_size;
    }

    /// Returns this distribution in a reduced problem. Its first variable and number of values
    /// are set by the problem, which knows the kept variables.
    pub(super) fn reduced(&self) -> Distribution {
        Distribution {
            id: self.id,
            first: self.first,
            domain_size: self.domain_size,
        }
    }

    // --- ITERATOR --- //

    /// Returns an iterator on the variables of the distribution
    pub(crate) fn iter_variables(&self) -> impl Iterator<Item = VariableIndex> + use<> {
        (self.first.0..(self.first.0 + self.domain_size)).map(VariableIndex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variables_of_a_distribution_are_contiguous() {
        let mut d = Distribution::new(0, VariableIndex(3), 3);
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
    }
}
