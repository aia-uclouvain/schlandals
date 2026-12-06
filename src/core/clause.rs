//! Representation of a clause in Schlandals. All clauses used in Schlandals are Horn clause, which
//! means that they have at most one positive literal, the head of the clause.
//! The literals of the clause (head included) are stored in a vector that implements the 2-watch literals
//! method.
//! However, the specific needs of Schlandals for the propagation impose that each clause is watched by two pairs
//! of watched literals.
//! One pair is composed of deterministic literals, and the other of probabilistic ones.
//! In this way the propagator can, at any time, query a boud on the number of unfixed deterministic/probabilistic
//! variables in the clause.
//!
//! This holds what does not change during the search, except the order of the literals (the
//! watched ones come first). Whether the clause is active, its constrained parents and children,
//! and the counters used by the propagation are in the search state (`crate::search_state`).

use super::index::{ClauseIndex, VariableIndex, push_if_not_last, rename_clauses};
use super::literal::Literal;
use rustc_hash::FxHashMap;

#[derive(Debug)]
pub struct Clause {
    /// id of the clause in the input problem
    id: usize,
    /// The literals of the clause. Implemented using a vector with watched literals
    literals: Vec<Literal>,
    /// The children of the clause in the implication problem, in the order in which they were
    /// linked
    children: Vec<ClauseIndex>,
    /// The parents of the clause in the implication problem, in the order in which they were
    /// linked
    parents: Vec<ClauseIndex>,
    /// Random bitstring used for hash computation
    hash: u64,
    /// Number of deterministic variables in the body of the clause when it was created
    number_deterministic_in_body: usize,
    /// True if the head of the clause is a probabilistic variable
    has_probabilistic_head: bool,
    is_binary: bool,
}

impl Clause {
    pub fn new(
        id: usize,
        literals: Vec<Literal>,
        number_deterministic_in_body: usize,
        has_probabilistic_head: bool,
    ) -> Self {
        let is_binary = literals.len() == 2;
        Self {
            id,
            literals,
            children: vec![],
            parents: vec![],
            hash: rand::random(),
            number_deterministic_in_body,
            has_probabilistic_head,
            is_binary,
        }
    }

    /// Adds a child to the current clause. The child clause has the head of the current clause
    /// as a negative literals in it. The caller ensures that it is not already a child.
    pub fn add_child(&mut self, child: ClauseIndex) {
        self.children.push(child);
    }

    /// Adds a parent to the current clause. The parent clause has its head as a negative literal
    /// in the current clause. The caller ensures that it is not already a parent.
    pub fn add_parent(&mut self, parent: ClauseIndex) {
        self.parents.push(parent);
    }

    /// Adds a child while another clause is being created: the child is that clause, and it is
    /// the only one appended to existing lists at that time.
    pub fn link_new_child(&mut self, child: ClauseIndex) {
        push_if_not_last(&mut self.children, child);
    }

    /// Adds a parent while another clause is being created (see `link_new_child`).
    pub fn link_new_parent(&mut self, parent: ClauseIndex) {
        push_if_not_last(&mut self.parents, parent);
    }

    pub fn shrink_to_fit(&mut self) {
        self.children.shrink_to_fit();
        self.parents.shrink_to_fit();
    }

    /// Returns the hash of the clause
    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Returns the children of the clause in the initial problem
    pub fn children(&self) -> &[ClauseIndex] {
        &self.children
    }

    /// Returns the parents of the clause in the initial problem
    pub fn parents(&self) -> &[ClauseIndex] {
        &self.parents
    }

    /// Returns the number of deterministic variables in the body when the clause was created
    pub fn initial_number_deterministic_in_body(&self) -> usize {
        self.number_deterministic_in_body
    }

    /// Returns true iff the head of the clause is a probabilistic variable
    pub fn has_probabilistic_head(&self) -> bool {
        self.has_probabilistic_head
    }

    /// Notify the clause that the given variable has taken a value. Updates the watchers
    /// accordingly, using `is_fixed` to know which variables already have a value.
    pub fn notify_variable_value(
        &mut self,
        variable: VariableIndex,
        is_fixed: impl Fn(VariableIndex) -> bool,
    ) -> VariableIndex {
        if self.literals[0].to_variable() == variable {
            self.literals.swap(0, 1);
        }
        for i in 2..self.literals.len() {
            if !is_fixed(self.literals[i].to_variable()) {
                self.literals.swap(1, i);
                break;
            }
        }
        self.literals[1].to_variable()
    }

    /// Returns the literals of the clause, the watched ones first
    pub fn literals(&self) -> &[Literal] {
        &self.literals
    }

    // --- ITERATORRS --- //

    /// Returns an interator on the literals of the clause
    pub fn iter(&self) -> impl Iterator<Item = Literal> + use<'_> {
        self.literals.iter().copied()
    }

    /// Returns an iterator on the variables represented by the literals of the clause
    pub fn iter_variables(&self) -> impl Iterator<Item = VariableIndex> + '_ {
        self.literals.iter().map(|l| l.to_variable())
    }

    /// Renames the parents and children of the clause, dropping the ones not in the map
    pub fn rename_clauses(&mut self, map: &FxHashMap<ClauseIndex, ClauseIndex>) {
        rename_clauses(&mut self.children, map);
        rename_clauses(&mut self.parents, map);
    }

    pub fn clear_literals(&mut self, map: &FxHashMap<VariableIndex, VariableIndex>) {
        for i in (0..self.literals.len()).rev() {
            let v = self.literals[i].to_variable();
            match map.get(&v).copied() {
                Some(new_v) => {
                    self.literals[i].update_variable(new_v);
                }
                None => {
                    self.literals.swap_remove(i);
                }
            }
        }
    }

    pub fn get_watchers(&self) -> Vec<VariableIndex> {
        self.literals
            .iter()
            .take(2)
            .map(|l| l.to_variable())
            .collect()
    }

    pub fn is_binary(&self) -> bool {
        self.is_binary
    }
}

// Writes a clause as C{id}: l1 l2 ... ln
impl std::fmt::Display for Clause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "C{}: {}",
            self.id + 1,
            self.literals
                .iter()
                .map(|l| format!("{}", l))
                .collect::<Vec<String>>()
                .join(" ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(v: usize, positive: bool) -> Literal {
        Literal::from_variable(VariableIndex(v), positive)
    }

    fn variables(clause: &Clause) -> Vec<usize> {
        clause.iter_variables().map(|v| v.0).collect()
    }

    #[test]
    fn a_clause_with_two_literals_is_binary() {
        let binary = Clause::new(0, vec![lit(1, true), lit(0, false)], 0, false);
        let ternary = Clause::new(
            0,
            vec![lit(2, true), lit(0, false), lit(1, false)],
            0,
            false,
        );
        assert!(binary.is_binary());
        assert!(!ternary.is_binary());
    }

    #[test]
    fn notifying_a_watched_variable_moves_an_unfixed_literal_in_its_place() {
        // Literals on variables 0 1 2 3; 0 and 1 are watched, 0 becomes fixed.
        let mut c = Clause::new(
            0,
            vec![lit(0, true), lit(1, false), lit(2, false), lit(3, false)],
            0,
            false,
        );
        let new_watcher = c.notify_variable_value(VariableIndex(0), |v| v.0 == 0);
        assert_eq!(VariableIndex(2), new_watcher);
        assert_eq!(vec![1, 2, 0, 3], variables(&c));
    }

    #[test]
    fn without_unfixed_literal_the_watcher_stays() {
        let mut c = Clause::new(
            0,
            vec![lit(0, true), lit(1, false), lit(2, false)],
            0,
            false,
        );
        let new_watcher = c.notify_variable_value(VariableIndex(0), |v| v.0 != 1);
        // The fixed variable is still a watcher: the clause is unit on variable 1.
        assert_eq!(VariableIndex(0), new_watcher);
        assert_eq!(vec![1, 0, 2], variables(&c));
    }

    #[test]
    fn renaming_the_variables_drops_the_removed_ones() {
        let mut c = Clause::new(
            0,
            vec![lit(4, true), lit(1, false), lit(3, false)],
            0,
            false,
        );
        let map: FxHashMap<VariableIndex, VariableIndex> = [
            (VariableIndex(4), VariableIndex(2)),
            (VariableIndex(3), VariableIndex(0)),
        ]
        .into_iter()
        .collect();
        c.clear_literals(&map);
        assert_eq!(vec![2, 0], variables(&c));
        assert!(c.literals()[0].is_positive());
    }

    #[test]
    fn links_created_with_a_new_clause_are_not_repeated() {
        let mut c = Clause::new(0, vec![lit(0, true)], 0, false);
        c.link_new_child(ClauseIndex(3));
        c.link_new_child(ClauseIndex(3));
        c.link_new_parent(ClauseIndex(5));
        c.link_new_parent(ClauseIndex(5));
        assert_eq!(&[ClauseIndex(3)], c.children());
        assert_eq!(&[ClauseIndex(5)], c.parents());
    }
}
