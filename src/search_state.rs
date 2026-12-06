//! The state of the search: everything that changes while the solver explores the problem, kept
//! apart from the `Problem`, which holds what the input defines.
//!
//! `SearchState` owns the trail (`StateManager`) and, for each variable, clause and distribution
//! of the problem, the reversible values the search reads and updates: the value of a variable
//! and the clauses in which it is still constrained; whether a clause is active, its constrained
//! parents and children, and the counters of the {f,t}-reachability; the number of unfixed values,
//! the remaining probability mass and the constraining clauses of a distribution. They are indexed
//! by the same `VariableIndex`, `ClauseIndex` and `DistributionIndex` as the problem.
//!
//! It also holds the two watched literals of each clause, as positions in the clause's literals
//! (which never move), and for each variable the clauses in which it is watched. As in other
//! watched-literal schemes, they are not restored on backtrack: any pair of literals is a valid
//! watch, since `is_unit` only reports a clause whose first watch is unfixed and second is fixed.
//!
//! The reversible sets are built from the lists of the problem, in their order, so the iteration
//! order of the search does not depend on whether the state lives here or in the problem.
//!
//! Other search structures (the propagator, the component extractor) keep their own reversible
//! values in the same trail, through `trail` and `trail_mut`.

use crate::core::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::core::literal::Literal;
use crate::core::problem::{Problem, compact};
use crate::core::sparse_set::SparseSet;
use malachite::base::num::conversion::traits::RoundingFrom;
use malachite::base::rounding_modes::RoundingMode::Nearest;
use malachite::rational::Rational;
use rustc_hash::FxHashMap;
use search_trail::{
    BoolManager, F64Manager, OptionBoolManager, ReversibleBool, ReversibleF64,
    ReversibleOptionBool, ReversibleUsize, SaveAndRestore, StateManager, UsizeManager,
};

/// The search state of a variable
struct VariableState {
    /// The value assigned to the variable
    value: ReversibleOptionBool,
    /// The constrained clauses in which the variable appears with positive polarity
    clauses_positive: SparseSet<ClauseIndex>,
    /// The constrained clauses in which the variable appears with negative polarity
    clauses_negative: SparseSet<ClauseIndex>,
}

/// The search state of a clause
struct ClauseState {
    /// Is the clause active (i.e., not yet satisfied)
    active: ReversibleBool,
    /// Number of unfixed deterministic variables in the body of the clause
    number_deterministic_in_body: ReversibleUsize,
    is_head_f_reachable: ReversibleBool,
    modified: ReversibleBool,
    /// Positions, in the clause's literals, of the two watched literals. Both are 0 for a clause
    /// with a single literal.
    watched: [usize; 2],
    /// The constrained children of the clause in the implication problem
    children: SparseSet<ClauseIndex>,
    /// The constrained parents of the clause in the implication problem
    parents: SparseSet<ClauseIndex>,
}

/// The search state of a distribution
struct DistributionState {
    /// Number of unfixed variables in the distribution
    size: ReversibleUsize,
    /// The clauses still constraining the distribution
    clauses: SparseSet<ClauseIndex>,
    /// Sum of the weight of the unfixed variables in the distribution
    remaining: ReversibleF64,
}

pub struct SearchState {
    trail: StateManager,
    variables: Vec<VariableState>,
    clauses: Vec<ClauseState>,
    distributions: Vec<DistributionState>,
    /// For each variable, the clauses in which one of its literals is watched
    watchers: Vec<Vec<ClauseIndex>>,
}

/// A reversible set filled with the given (distinct) elements, in their order
fn sparse_set_of(elements: &[ClauseIndex], trail: &mut StateManager) -> SparseSet<ClauseIndex> {
    SparseSet::from_distinct(elements, trail)
}

impl SearchState {
    /// Creates the initial search state of the problem: no variable is fixed, every clause is
    /// active and every distribution has all its mass.
    pub fn new(problem: &Problem) -> Self {
        let mut trail = StateManager::default();
        let variables = problem
            .variables_iter()
            .map(|v| VariableState {
                value: trail.manage_option_bool(None),
                clauses_positive: sparse_set_of(problem[v].clauses_positive(), &mut trail),
                clauses_negative: sparse_set_of(problem[v].clauses_negative(), &mut trail),
            })
            .collect();
        let clauses = problem
            .clauses_iter()
            .map(|c| ClauseState {
                active: trail.manage_bool(true),
                number_deterministic_in_body: trail
                    .manage_usize(problem[c].initial_number_deterministic_in_body()),
                is_head_f_reachable: trail.manage_bool(problem[c].has_probabilistic_head()),
                modified: trail.manage_bool(false),
                watched: [0, 0],
                children: sparse_set_of(problem[c].children(), &mut trail),
                parents: sparse_set_of(problem[c].parents(), &mut trail),
            })
            .collect();
        let distributions = problem
            .distributions_iter()
            .map(|d| DistributionState {
                size: trail.manage_usize(problem[d].domain_size),
                clauses: sparse_set_of(problem[d].clauses(), &mut trail),
                remaining: trail.manage_f64(problem[d].total_mass()),
            })
            .collect();
        let mut state = Self {
            trail,
            variables,
            clauses,
            distributions,
            watchers: vec![],
        };
        state.reset_watches(problem);
        state
    }

    /// Watches the first two literals of every clause.
    fn reset_watches(&mut self, problem: &Problem) {
        self.watchers = (0..problem.number_variables()).map(|_| vec![]).collect();
        for clause in problem.clauses_iter() {
            let literals = problem[clause].literals();
            let second = if literals.len() > 1 { 1 } else { 0 };
            self.clauses[clause.0].watched = [0, second];
            self.watchers[literals[0].to_variable().0].push(clause);
            if second == 1 {
                self.watchers[literals[1].to_variable().0].push(clause);
            }
        }
    }

    /// The trail, for the reversible values of the other search structures
    pub fn trail(&self) -> &StateManager {
        &self.trail
    }

    /// The trail, for the reversible values of the other search structures
    pub fn trail_mut(&mut self) -> &mut StateManager {
        &mut self.trail
    }

    // --- VARIABLES --- //

    /// Returns the value of the variable
    pub fn value(&self, variable: VariableIndex) -> Option<bool> {
        self.trail.get_option_bool(self.variables[variable.0].value)
    }

    /// Returns true iff the variable is fixed
    pub fn is_fixed(&self, variable: VariableIndex) -> bool {
        self.value(variable).is_some()
    }

    /// Sets a variable to true or false. If it is probabilistic and set to false, its weight is
    /// removed from the remaining mass of its distribution.
    pub fn set_variable(&mut self, problem: &Problem, variable: VariableIndex, value: bool) {
        self.trail
            .set_option_bool(self.variables[variable.0].value, value);

        // If probabilistic and false, update the counter
        if !value && problem[variable].is_probabilitic() {
            let distribution = problem[variable].distribution().unwrap();
            self.remove_probability_mass(distribution, problem[variable].weight().unwrap());
        }
    }

    /// Returns an iterator on the constrained clauses in which the variable appears with a positive
    /// polarity
    pub fn positive_occurrences(
        &self,
        variable: VariableIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.variables[variable.0]
            .clauses_positive
            .iter(&self.trail)
    }

    /// Returns an iterator on the constrained clauses in which the variable appears with a negative
    /// polarity
    pub fn negative_occurrences(
        &self,
        variable: VariableIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.variables[variable.0]
            .clauses_negative
            .iter(&self.trail)
    }

    /// Returns the number of constrained clauses in which the variable appears
    pub fn number_clauses(&self, variable: VariableIndex) -> usize {
        let state = &self.variables[variable.0];
        state.clauses_positive.len(&self.trail) + state.clauses_negative.len(&self.trail)
    }

    // --- CLAUSES --- //

    /// Returns true iff the clause is constrained
    pub fn is_active(&self, clause: ClauseIndex) -> bool {
        self.trail.get_bool(self.clauses[clause.0].active)
    }

    /// Set the clause as unconstrained. This operation is reverted when the trail is restored.
    pub fn deactivate(&mut self, clause: ClauseIndex) {
        self.trail.set_bool(self.clauses[clause.0].active, false);
    }

    pub fn set_modified(&mut self, clause: ClauseIndex) {
        self.trail.set_bool(self.clauses[clause.0].modified, true);
    }

    pub fn is_modified(&self, clause: ClauseIndex) -> bool {
        self.trail.get_bool(self.clauses[clause.0].modified)
    }

    /// Returns true iff the clause stil has unfixed deterministic variables in its body
    pub fn has_deterministic_in_body(&self, clause: ClauseIndex) -> bool {
        self.trail
            .get_usize(self.clauses[clause.0].number_deterministic_in_body)
            > 0
    }

    pub fn refresh_number_deterministic_in_body(&mut self, clause: ClauseIndex, number: usize) {
        self.trail
            .set_usize(self.clauses[clause.0].number_deterministic_in_body, number);
    }

    pub fn set_head_f_reachable(&mut self, clause: ClauseIndex) {
        self.trail
            .set_bool(self.clauses[clause.0].is_head_f_reachable, true);
    }

    pub fn is_head_f_reachable(&self, clause: ClauseIndex) -> bool {
        self.trail
            .get_bool(self.clauses[clause.0].is_head_f_reachable)
    }

    /// Returns an iterator on the (constrained) parents of the clause
    pub fn parents(&self, clause: ClauseIndex) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.clauses[clause.0].parents.iter(&self.trail)
    }

    /// Returns an iterator on the (constrained) children of the clause
    pub fn children(&self, clause: ClauseIndex) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.clauses[clause.0].children.iter(&self.trail)
    }

    /// Returns the number of constrained parent of the clause
    pub fn number_constrained_parents(&self, clause: ClauseIndex) -> usize {
        self.clauses[clause.0].parents.len(&self.trail)
    }

    /// Returns the number of constrained children of the clause
    pub fn number_constrained_children(&self, clause: ClauseIndex) -> usize {
        self.clauses[clause.0].children.len(&self.trail)
    }

    /// Remove a parent from the parents of the clause. Reverted when the trail is restored.
    pub fn remove_parent(&mut self, clause: ClauseIndex, parent: ClauseIndex) {
        self.clauses[clause.0]
            .parents
            .remove(parent, &mut self.trail);
    }

    /// Remove a child from the children of the clause. Reverted when the trail is restored.
    pub fn remove_child(&mut self, clause: ClauseIndex, child: ClauseIndex) {
        self.clauses[clause.0]
            .children
            .remove(child, &mut self.trail);
    }

    /// Returns true iff the clause is unit: active, with its first watched literal unfixed and the
    /// second one fixed (the second watch is only left on a fixed literal when no other literal is
    /// unfixed, see `notify_variable_value`)
    pub fn is_unit(&self, problem: &Problem, clause: ClauseIndex) -> bool {
        if !self.is_active(clause) {
            return false;
        }
        let literals = problem[clause].literals();
        if literals.len() == 1 {
            return true;
        }
        let [first, second] = self.clauses[clause.0].watched;
        !self.is_fixed(literals[first].to_variable())
            && self.is_fixed(literals[second].to_variable())
    }

    /// Returns the last unfixed literal in the unit clause
    pub fn unit_literal(&self, problem: &Problem, clause: ClauseIndex) -> Literal {
        debug_assert!(self.is_unit(problem, clause));
        problem[clause].literals()[self.clauses[clause.0].watched[0]]
    }

    // --- WATCHED LITERALS --- //

    /// Returns the number of clauses in which the variable is watched
    pub fn number_watchers(&self, variable: VariableIndex) -> usize {
        self.watchers[variable.0].len()
    }

    /// Returns the i-th clause in which the variable is watched
    pub fn watched_clause(&self, variable: VariableIndex, i: usize) -> ClauseIndex {
        self.watchers[variable.0][i]
    }

    /// The watched variable has been fixed: if another literal of the clause is unfixed and not
    /// watched, the first such literal (in the order of the clause) becomes the second watch, and
    /// the clause moves from the watchers of `variable` (at position `i` in its list) to the
    /// watchers of that literal's variable. Otherwise `variable` stays watched, in second position.
    /// Returns the variable watched in second position.
    pub fn notify_variable_value(
        &mut self,
        problem: &Problem,
        clause: ClauseIndex,
        variable: VariableIndex,
        i: usize,
    ) -> VariableIndex {
        let literals = problem[clause].literals();
        let mut watched = self.clauses[clause.0].watched;
        if literals[watched[0]].to_variable() == variable {
            watched.swap(0, 1);
        }
        if let Some(position) = (0..literals.len()).find(|p| {
            *p != watched[0] && *p != watched[1] && !self.is_fixed(literals[*p].to_variable())
        }) {
            watched[1] = position;
        }
        self.clauses[clause.0].watched = watched;
        let new_watcher = literals[watched[1]].to_variable();
        if new_watcher != variable {
            self.watchers[variable.0].swap_remove(i);
            self.watchers[new_watcher.0].push(clause);
        }
        new_watcher
    }

    /// If the clause still has unfixed probabilistic variables, returns the distribution of the
    /// first of them, in the order of the clause's literals. Else, returns None.
    pub fn constrained_distribution(
        &self,
        problem: &Problem,
        clause: ClauseIndex,
    ) -> Option<DistributionIndex> {
        problem[clause]
            .iter()
            .filter(|l| {
                let v = l.to_variable();
                !self.is_fixed(v) && problem[v].is_probabilitic()
            })
            .map(|l| problem[l.to_variable()].distribution().unwrap())
            .next()
    }

    // --- DISTRIBUTIONS --- //

    /// Returns the number of unfixed variables in the distribution
    pub fn size(&self, distribution: DistributionIndex) -> usize {
        self.trail
            .get_usize(self.distributions[distribution.0].size)
    }

    /// Returns the sum of the weights of the unfixed variables of the distribution
    pub fn remaining(&self, distribution: DistributionIndex) -> f64 {
        self.trail
            .get_f64(self.distributions[distribution.0].remaining)
    }

    pub fn set_remaining(&mut self, distribution: DistributionIndex, value: Rational) {
        let remaining = f64::rounding_from(value, Nearest).0;
        self.trail
            .set_f64(self.distributions[distribution.0].remaining, remaining);
    }

    fn remove_probability_mass(&mut self, distribution: DistributionIndex, removed: Rational) {
        let state = &self.distributions[distribution.0];
        let old_value = self.trail.get_f64(state.remaining);
        let new_value = old_value - f64::rounding_from(removed, Nearest).0;
        self.trail.set_f64(state.remaining, new_value);
        let old_size = self.trail.get_usize(state.size);
        self.trail.set_usize(state.size, old_size - 1);
    }

    pub fn is_constrained(&self, distribution: DistributionIndex) -> bool {
        self.distributions[distribution.0].clauses.len(&self.trail) != 0
    }

    pub fn set_unconstrained(&mut self, distribution: DistributionIndex) {
        self.distributions[distribution.0]
            .clauses
            .remove_all(&mut self.trail);
    }

    pub fn remove_clause(&mut self, distribution: DistributionIndex, clause: ClauseIndex) {
        self.distributions[distribution.0]
            .clauses
            .remove(clause, &mut self.trail);
    }

    // --- PROPAGATION OVER THE OCCURRENCES OF A VARIABLE --- //

    /// Deactivates the active clauses in which the variable appears with the given polarity and
    /// appends them to `deactivated`.
    pub fn deactivate_occurrences(
        &mut self,
        variable: VariableIndex,
        positive: bool,
        deactivated: &mut Vec<ClauseIndex>,
    ) {
        let state = &self.variables[variable.0];
        let occurrences = if positive {
            &state.clauses_positive
        } else {
            &state.clauses_negative
        };
        for clause in occurrences.iter(&self.trail) {
            let active = self.clauses[clause.0].active;
            if self.trail.get_bool(active) {
                self.trail.set_bool(active, false);
                debug_assert!(!deactivated.contains(&clause));
                deactivated.push(clause);
            }
        }
    }

    /// Sets the head of the clauses in which the variable appears positively as f-reachable
    pub fn set_head_f_reachable_of_positive_occurrences(&mut self, variable: VariableIndex) {
        let state = &self.variables[variable.0];
        for clause in state.clauses_positive.iter(&self.trail) {
            self.trail
                .set_bool(self.clauses[clause.0].is_head_f_reachable, true);
        }
    }

    /// Decrements the number of deterministic variables in the body of the clauses in which the
    /// variable appears negatively
    pub fn decrement_deterministic_in_body_of_negative_occurrences(
        &mut self,
        variable: VariableIndex,
    ) {
        let state = &self.variables[variable.0];
        for clause in state.clauses_negative.iter(&self.trail) {
            self.trail
                .decrement_usize(self.clauses[clause.0].number_deterministic_in_body);
        }
    }

    // --- COMPACTION AFTER PREPROCESSING --- //

    /// Removes from the problem and from the state the clauses, distributions and variables that
    /// preprocessing made useless, and renames the others so that their indexes are contiguous.
    pub fn clear_after_preprocess(&mut self, problem: &mut Problem) {
        // First, we delete the clauses
        let mut clauses_map: FxHashMap<ClauseIndex, ClauseIndex> = FxHashMap::default();
        for clause in problem.clauses_iter() {
            if self.is_active(clause) {
                clauses_map.insert(clause, ClauseIndex(clauses_map.len()));
            }
        }
        let any_clause_left = problem.compact_clauses(&clauses_map);
        compact(&mut self.clauses, |i| {
            clauses_map.contains_key(&ClauseIndex(i))
        });
        if !any_clause_left {
            return;
        }
        for state in self.clauses.iter_mut() {
            state.children.clear(&clauses_map, &mut self.trail);
            state.parents.clear(&clauses_map, &mut self.trail);
        }

        let mut distributions_map: FxHashMap<DistributionIndex, DistributionIndex> =
            FxHashMap::default();
        for distribution in problem.distributions_iter() {
            if self.is_constrained(distribution) {
                let new_size = problem[distribution]
                    .iter_variables()
                    .filter(|v| !self.is_fixed(*v))
                    .count();
                problem[distribution].set_domain_size(new_size);
                distributions_map.insert(distribution, DistributionIndex(distributions_map.len()));
            }
        }
        problem.compact_distributions(&distributions_map);
        compact(&mut self.distributions, |i| {
            distributions_map.contains_key(&DistributionIndex(i))
        });

        let mut variables_map: FxHashMap<VariableIndex, VariableIndex> = FxHashMap::default();
        for variable in problem.variables_iter() {
            let state = &mut self.variables[variable.0];
            state.clauses_positive.clear(&clauses_map, &mut self.trail);
            state.clauses_negative.clear(&clauses_map, &mut self.trail);
            let number_remaining_clauses =
                state.clauses_positive.len(&self.trail) + state.clauses_negative.len(&self.trail);
            let is_fixed = self.trail.get_option_bool(state.value).is_some();
            let is_unconstrained = if problem[variable].is_probabilitic() {
                let distribution = problem[variable].distribution().unwrap();
                (number_remaining_clauses == 0 && !distributions_map.contains_key(&distribution))
                    || is_fixed
            } else {
                number_remaining_clauses == 0 || is_fixed
            };
            if !is_unconstrained {
                variables_map.insert(variable, VariableIndex(variables_map.len()));
            }
        }
        problem.compact_variables(&variables_map, &distributions_map, &clauses_map);
        compact(&mut self.variables, |i| {
            variables_map.contains_key(&VariableIndex(i))
        });

        problem.rebuild_after_compaction(&variables_map, &clauses_map);
        for state in self.distributions.iter_mut() {
            state.clauses.clear(&clauses_map, &mut self.trail);
        }
        self.reset_watches(problem);
    }
}

impl SaveAndRestore for SearchState {
    fn save_state(&mut self) {
        self.trail.save_state();
    }

    fn restore_state(&mut self) {
        self.trail.restore_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::rational;
    use crate::core::problem::examples::{lit, two_paths};

    // Indexes in `two_paths`: variables 1..6 of the input are 0..5, clauses C0..C3 are 0..3.
    const V1: VariableIndex = VariableIndex(0);
    const V2: VariableIndex = VariableIndex(1);
    const V3: VariableIndex = VariableIndex(2);
    const V5: VariableIndex = VariableIndex(4);
    const V6: VariableIndex = VariableIndex(5);
    const D0: DistributionIndex = DistributionIndex(0);
    const D1: DistributionIndex = DistributionIndex(1);

    fn c(i: usize) -> ClauseIndex {
        ClauseIndex(i)
    }

    fn clauses(iter: impl Iterator<Item = ClauseIndex>) -> Vec<usize> {
        iter.map(|c| c.0).collect()
    }

    #[test]
    fn the_initial_state_has_nothing_fixed_and_everything_active() {
        let problem = two_paths();
        let state = SearchState::new(&problem);
        assert!(problem.variables_iter().all(|v| !state.is_fixed(v)));
        assert!(problem.clauses_iter().all(|c| state.is_active(c)));
        assert_eq!(2, state.size(D0));
        assert!((state.remaining(D0) - 1.0).abs() < 1e-12);
        assert!(state.is_constrained(D0) && state.is_constrained(D1));
        assert!(state.has_deterministic_in_body(c(1)));
        assert!(!state.has_deterministic_in_body(c(0)));
        assert!(!state.is_head_f_reachable(c(0)));
        assert!(!state.is_modified(c(0)));
        assert_eq!(3, state.number_clauses(V5));
    }

    #[test]
    fn the_reversible_sets_start_as_the_lists_of_the_problem() {
        let problem = two_paths();
        let state = SearchState::new(&problem);
        assert_eq!(vec![0, 2], clauses(state.parents(c(1))));
        assert_eq!(vec![3], clauses(state.children(c(1))));
        assert_eq!(vec![0, 2], clauses(state.positive_occurrences(V5)));
        assert_eq!(vec![1], clauses(state.negative_occurrences(V5)));
        assert_eq!(2, state.number_constrained_parents(c(1)));
        assert_eq!(1, state.number_constrained_children(c(1)));
    }

    #[test]
    fn setting_a_value_to_false_removes_its_mass_until_the_trail_is_restored() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.save_state();
        state.set_variable(&problem, V1, false);
        assert_eq!(Some(false), state.value(V1));
        assert_eq!(1, state.size(D0));
        assert!((state.remaining(D0) - 0.4).abs() < 1e-12);
        state.restore_state();
        assert_eq!(None, state.value(V1));
        assert_eq!(2, state.size(D0));
        assert!((state.remaining(D0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn setting_a_value_to_true_keeps_the_mass() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.set_variable(&problem, V1, true);
        assert_eq!(Some(true), state.value(V1));
        assert_eq!(2, state.size(D0));
        // Deterministic variables have no distribution to update.
        state.set_variable(&problem, V5, false);
        assert_eq!(Some(false), state.value(V5));
    }

    #[test]
    fn clause_updates_are_reverted_by_the_trail() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.save_state();
        state.deactivate(c(0));
        state.set_modified(c(0));
        state.set_head_f_reachable(c(1));
        state.remove_parent(c(1), c(0));
        state.remove_child(c(0), c(1));
        state.refresh_number_deterministic_in_body(c(1), 0);
        assert!(!state.is_active(c(0)));
        assert!(state.is_modified(c(0)));
        assert!(state.is_head_f_reachable(c(1)));
        assert_eq!(vec![2], clauses(state.parents(c(1))));
        assert!(state.children(c(0)).next().is_none());
        assert!(!state.has_deterministic_in_body(c(1)));
        state.restore_state();
        assert!(state.is_active(c(0)));
        assert!(!state.is_modified(c(0)));
        assert!(!state.is_head_f_reachable(c(1)));
        assert_eq!(2, state.number_constrained_parents(c(1)));
        assert_eq!(1, state.number_constrained_children(c(0)));
        assert!(state.has_deterministic_in_body(c(1)));
    }

    fn watched(state: &SearchState, variable: VariableIndex) -> Vec<usize> {
        (0..state.number_watchers(variable))
            .map(|i| state.watched_clause(variable, i).0)
            .collect()
    }

    #[test]
    fn a_clause_starts_watched_by_its_first_two_literals() {
        let problem = two_paths();
        let state = SearchState::new(&problem);
        assert_eq!(vec![0, 1, 2], watched(&state, V5));
        assert_eq!(vec![1, 3], watched(&state, V6));
        assert_eq!(vec![0], watched(&state, V1));
        // Variable 3 is the third literal of C1.
        assert!(watched(&state, V3).is_empty());
    }

    #[test]
    fn a_fixed_watch_is_replaced_by_the_first_unfixed_literal() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        // C1 = 6 <- 5, 3 is watched by 6 and 5. Fixing 6 moves the watch to 3.
        state.set_variable(&problem, V6, false);
        let i = (0..state.number_watchers(V6))
            .find(|i| state.watched_clause(V6, *i) == c(1))
            .unwrap();
        assert_eq!(V3, state.notify_variable_value(&problem, c(1), V6, i));
        assert_eq!(vec![3], watched(&state, V6));
        assert_eq!(vec![1], watched(&state, V3));
        assert!(!state.is_unit(&problem, c(1)));
        // Fixing 3 leaves no unfixed literal to watch but 5: the watch stays, the clause is unit.
        state.set_variable(&problem, V3, false);
        assert_eq!(V3, state.notify_variable_value(&problem, c(1), V3, 0));
        assert_eq!(vec![1], watched(&state, V3));
        assert!(state.is_unit(&problem, c(1)));
        assert_eq!(lit(-5), state.unit_literal(&problem, c(1)));
    }

    #[test]
    fn a_clause_with_one_literal_keeps_its_watch() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.set_variable(&problem, V6, true);
        let i = (0..state.number_watchers(V6))
            .find(|i| state.watched_clause(V6, *i) == c(3))
            .unwrap();
        assert_eq!(V6, state.notify_variable_value(&problem, c(3), V6, i));
        assert_eq!(vec![1, 3], watched(&state, V6));
    }

    #[test]
    fn a_clause_is_unit_when_only_its_first_watched_literal_is_unfixed() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        // C3 has a single literal: it is unit as long as it is active.
        assert!(state.is_unit(&problem, c(3)));
        assert_eq!(lit(-6), state.unit_literal(&problem, c(3)));
        // C0 = 5 <- 1, watched by 5 then 1: unit once 1 is fixed.
        assert!(!state.is_unit(&problem, c(0)));
        state.set_variable(&problem, V1, true);
        assert!(state.is_unit(&problem, c(0)));
        assert_eq!(lit(5), state.unit_literal(&problem, c(0)));
        state.deactivate(c(0));
        assert!(!state.is_unit(&problem, c(0)));
    }

    #[test]
    fn the_constrained_distribution_is_the_first_unfixed_probabilistic_literal() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        assert_eq!(Some(D1), state.constrained_distribution(&problem, c(1)));
        assert_eq!(Some(D0), state.constrained_distribution(&problem, c(2)));
        state.set_variable(&problem, V3, false);
        // C1 = 6 <- 5, 3 has no other probabilistic literal.
        assert_eq!(None, state.constrained_distribution(&problem, c(1)));
        state.set_variable(&problem, V2, false);
        assert_eq!(Some(D1), state.constrained_distribution(&problem, c(2)));
        assert_eq!(None, state.constrained_distribution(&problem, c(3)));
    }

    #[test]
    fn distributions_lose_their_clauses_reversibly() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.save_state();
        state.remove_clause(D0, c(0));
        assert!(state.is_constrained(D0));
        state.remove_clause(D0, c(2));
        assert!(!state.is_constrained(D0));
        state.set_unconstrained(D1);
        assert!(!state.is_constrained(D1));
        state.restore_state();
        assert!(state.is_constrained(D0) && state.is_constrained(D1));
        state.set_remaining(D1, rational(0.25));
        assert!((state.remaining(D1) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn deactivating_occurrences_reports_only_the_clauses_still_active() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.deactivate(c(2));
        let mut deactivated = vec![];
        state.deactivate_occurrences(V5, true, &mut deactivated);
        assert_eq!(vec![c(0)], deactivated);
        assert!(!state.is_active(c(0)) && state.is_active(c(1)));
        state.deactivate_occurrences(V5, true, &mut deactivated);
        assert_eq!(vec![c(0)], deactivated);
        state.deactivate_occurrences(V5, false, &mut deactivated);
        assert_eq!(vec![c(0), c(1)], deactivated);
    }

    #[test]
    fn occurrence_updates_touch_the_clauses_of_one_polarity() {
        let problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.set_head_f_reachable_of_positive_occurrences(V5);
        assert!(state.is_head_f_reachable(c(0)) && state.is_head_f_reachable(c(2)));
        assert!(!state.is_head_f_reachable(c(1)));
        state.decrement_deterministic_in_body_of_negative_occurrences(V5);
        assert!(!state.has_deterministic_in_body(c(1)));
        assert!(state.has_deterministic_in_body(c(3)));
    }

    #[test]
    fn compaction_renames_the_clauses_left_in_problem_and_state() {
        let mut problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.deactivate(c(0));
        state.clear_after_preprocess(&mut problem);
        // C1, C2 and C3 become 0, 1 and 2; no variable or distribution is removed.
        assert_eq!(3, problem.number_clauses());
        assert_eq!(6, problem.number_variables());
        assert_eq!(2, problem.number_distributions());
        assert_eq!(
            vec![lit(6), lit(-5), lit(-3)],
            problem[c(0)].literals().to_vec()
        );
        assert!(problem.clauses_iter().all(|c| state.is_active(c)));
        assert_eq!(vec![1], clauses(state.parents(c(0))));
        assert_eq!(&[c(1)][..], problem[c(0)].parents());
        assert_eq!(vec![1], clauses(state.positive_occurrences(V5)));
        assert_eq!(vec![0], clauses(state.negative_occurrences(V5)));
        // Variable 1 now appears in no clause, but its distribution is still constrained by C2.
        assert_eq!(0, state.number_clauses(V1));
    }

    #[test]
    fn compaction_removes_the_fixed_variables_from_problem_and_state() {
        let mut problem = two_paths();
        let mut state = SearchState::new(&problem);
        state.deactivate(c(3));
        state.set_variable(&problem, V6, false);
        state.clear_after_preprocess(&mut problem);
        assert_eq!(3, problem.number_clauses());
        assert_eq!(5, problem.number_variables());
        assert!(problem.variables_iter().all(|v| !state.is_fixed(v)));
        // C1 = 6 <- 5, 3 loses its literal on 6.
        let remaining: Vec<VariableIndex> = problem[c(1)].iter_variables().collect();
        assert_eq!(2, remaining.len());
        assert!(remaining.contains(&V5) && remaining.contains(&V3));
        assert_eq!(vec![0, 1, 2], watched(&state, V5));
    }

    #[test]
    fn compaction_stops_when_no_clause_is_left() {
        let mut problem = two_paths();
        let mut state = SearchState::new(&problem);
        for clause in problem.clauses_iter() {
            state.deactivate(clause);
        }
        state.clear_after_preprocess(&mut problem);
        assert_eq!(0, problem.number_clauses());
        // Variables and distributions are left as they were.
        assert_eq!(6, problem.number_variables());
        assert_eq!(2, problem.number_distributions());
    }
}
