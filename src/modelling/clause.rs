//! Representation of a clause in Schlandals. All clauses used in Schlandals are Horn clause, which
//! means that they have at most one positive literal, the head of the clause.
//!
//! This holds what does not change during the search: the literals, in the order of the input.
//! Whether the clause is active, the counters used by the propagation and the two watched
//! literals are in the search state (`crate::search_state`), which also reads the implication
//! graph of the clauses from the occurrences of the variables.

use super::index::VariableIndex;
use super::literal::Literal;
use rustc_hash::FxHashMap;

#[derive(Debug)]
pub(crate) struct Clause {
    /// id of the clause in the input problem
    id: usize,
    /// The literals of the clause
    literals: Vec<Literal>,
    /// Random bitstring used for hash computation
    hash: u64,
    /// Number of deterministic variables in the body of the clause when it was created
    number_deterministic_in_body: usize,
    /// True if the head of the clause is a probabilistic variable
    has_probabilistic_head: bool,
    is_binary: bool,
}

impl Clause {
    pub(super) fn new(
        id: usize,
        literals: Vec<Literal>,
        number_deterministic_in_body: usize,
        has_probabilistic_head: bool,
        hash: u64,
    ) -> Self {
        let is_binary = literals.len() == 2;
        Self {
            id,
            literals,
            hash,
            number_deterministic_in_body,
            has_probabilistic_head,
            is_binary,
        }
    }

    /// Returns the hash of the clause
    pub(crate) fn hash(&self) -> u64 {
        self.hash
    }

    /// Returns the number of deterministic variables in the body when the clause was created
    pub(crate) fn initial_number_deterministic_in_body(&self) -> usize {
        self.number_deterministic_in_body
    }

    /// Returns true iff the head of the clause is a probabilistic variable
    pub(crate) fn has_probabilistic_head(&self) -> bool {
        self.has_probabilistic_head
    }

    /// Returns the literals of the clause
    pub(crate) fn literals(&self) -> &[Literal] {
        &self.literals
    }

    // --- ITERATORRS --- //

    /// Returns an interator on the literals of the clause
    pub(crate) fn iter(&self) -> impl Iterator<Item = Literal> + use<'_> {
        self.literals.iter().copied()
    }

    /// Returns an iterator on the variables represented by the literals of the clause
    pub(crate) fn iter_variables(&self) -> impl Iterator<Item = VariableIndex> + '_ {
        self.literals.iter().map(|l| l.to_variable())
    }

    /// Returns this clause in a reduced problem: the literals on removed variables are dropped,
    /// the others renamed (in their order), and the counters recomputed with
    /// `is_probabilistic`, which tells whether a variable of the reduced problem is probabilistic.
    pub(super) fn reduced(
        &self,
        variables_map: &FxHashMap<VariableIndex, VariableIndex>,
        is_probabilistic: impl Fn(VariableIndex) -> bool,
    ) -> Clause {
        let literals: Vec<Literal> = self
            .literals
            .iter()
            .filter_map(|l| {
                variables_map
                    .get(&l.to_variable())
                    .map(|v| Literal::from_variable(*v, l.is_positive()))
            })
            .collect();
        let number_deterministic_in_body = literals
            .iter()
            .filter(|l| !l.is_positive() && !is_probabilistic(l.to_variable()))
            .count();
        let has_probabilistic_head = literals
            .iter()
            .any(|l| l.is_positive() && is_probabilistic(l.to_variable()));
        let is_binary = literals.len() == 2;
        Clause {
            id: self.id,
            literals,
            hash: self.hash,
            number_deterministic_in_body,
            has_probabilistic_head,
            is_binary,
        }
    }

    pub(crate) fn is_binary(&self) -> bool {
        self.is_binary
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(v: usize, positive: bool) -> Literal {
        Literal::from_variable(VariableIndex(v), positive)
    }

    #[test]
    fn a_clause_with_two_literals_is_binary() {
        let binary = Clause::new(0, vec![lit(1, true), lit(0, false)], 0, false, 0);
        let ternary = Clause::new(
            0,
            vec![lit(2, true), lit(0, false), lit(1, false)],
            0,
            false,
            0,
        );
        assert!(binary.is_binary());
        assert!(!ternary.is_binary());
    }

    #[test]
    fn a_reduced_clause_drops_removed_variables_and_recomputes_its_counters() {
        // 5 <- 1, 3, 4 (indexes 4, 0, 2, 3)
        let c = Clause::new(
            7,
            vec![lit(4, true), lit(0, false), lit(2, false), lit(3, false)],
            2,
            false,
            0,
        );
        // Variable 2 is removed; 4 -> 3 is now probabilistic, 0 -> 0 and 3 -> 1 are not.
        let variables: FxHashMap<VariableIndex, VariableIndex> = [
            (VariableIndex(4), VariableIndex(3)),
            (VariableIndex(0), VariableIndex(0)),
            (VariableIndex(3), VariableIndex(1)),
        ]
        .into_iter()
        .collect();
        let r = c.reduced(&variables, |v| v.0 == 3);
        assert_eq!(
            vec![lit(3, true), lit(0, false), lit(1, false)],
            r.literals().to_vec()
        );
        assert_eq!(2, r.initial_number_deterministic_in_body());
        assert!(r.has_probabilistic_head());
        assert_eq!(c.hash(), r.hash());
    }

    #[test]
    fn a_reduced_clause_is_binary_when_two_literals_are_left() {
        // 5 <- 1, 3 loses the fixed variable 3 in the reduced problem: 5 <- 1 is binary
        let clause = Clause::new(
            0,
            vec![lit(4, true), lit(0, false), lit(2, false)],
            0,
            false,
            0,
        );
        assert!(!clause.is_binary());
        let variables: FxHashMap<VariableIndex, VariableIndex> = [
            (VariableIndex(0), VariableIndex(0)),
            (VariableIndex(4), VariableIndex(1)),
        ]
        .into_iter()
        .collect();
        let reduced = clause.reduced(&variables, |_| false);
        assert_eq!(2, reduced.iter().count());
        assert!(reduced.is_binary());
    }
}
