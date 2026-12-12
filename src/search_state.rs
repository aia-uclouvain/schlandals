//! The state of the search: everything that changes while the solver explores the problem, kept
//! apart from the `Problem`, which holds what the input defines.
//!
//! `SearchState` owns the trail (`StateManager`) and, for each variable, clause and distribution
//! of the problem, the reversible values the search reads and updates: the value of a variable
//! and the clauses in which it is still constrained; whether a clause is active, its constrained
//! parents and children, and the counters of the {f,t}-reachability; the number of unfixed values,
//! the remaining mass (in the semiring of the labels) and the constraining clauses of a distribution. They are indexed
//! by the same `VariableIndex`, `ClauseIndex` and `DistributionIndex` as the problem.
//!
//! It also holds the label of each probabilistic variable, rounded to nearest, down and up, taken
//! from the `Labels` of the search by the index in the input of the variable's distribution and
//! its index in it: the same labels serve the problem before preprocessing and the reduced one.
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
//!
//! Finally, it holds the clauses learned from the conflicts (see `crate::propagator`). They are
//! implied by the problem, so they are kept when the trail is restored, and only serve to
//! propagate: they are in no component, no cache key and no reachability. Each has two watched
//! literals, in the standard scheme: a watch moves only to a literal that is not false.

use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::labels::Labels;
use crate::modelling::literal::Literal;
use crate::modelling::problem::Problem;
use crate::semiring::{OrderedSemiring, Rounding};
use crate::sparse_set::SparseSet;
use search_trail::{
    BoolManager, OptionBoolManager, ReversibleBool, ReversibleOptionBool, ReversibleUsize,
    SaveAndRestore, StateManager, UsizeManager,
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
    /// Has the clause lost a literal (i.e., one of its variables is fixed). Only the modified
    /// clauses are in the cache keys: the others are as in the problem.
    modified: ReversibleBool,
    /// Positions, in the clause's literals, of the two watched literals. Both are 0 for a clause
    /// with a single literal.
    watched: [usize; 2],
    /// The constrained children of the clause in the implication problem
    children: SparseSet<ClauseIndex>,
    /// The constrained parents of the clause in the implication problem
    parents: SparseSet<ClauseIndex>,
}

/// A reversible value of any type: the values it took along the current branch of the search,
/// the last one current. The trail restores the length of the stack, and the values above it are
/// dropped by the next `set`.
struct ReversibleStack<T> {
    values: Vec<T>,
    length: ReversibleUsize,
}

impl<T> ReversibleStack<T> {
    fn new(value: T, trail: &mut StateManager) -> Self {
        Self {
            values: vec![value],
            length: trail.manage_usize(1),
        }
    }

    fn get(&self, trail: &StateManager) -> &T {
        &self.values[trail.get_usize(self.length) - 1]
    }

    fn set(&mut self, value: T, trail: &mut StateManager) {
        let length = trail.get_usize(self.length);
        self.values.truncate(length);
        self.values.push(value);
        trail.set_usize(self.length, length + 1);
    }
}

/// The search state of a distribution
struct DistributionState<S> {
    /// Number of unfixed variables in the distribution
    size: ReversibleUsize,
    /// The clauses still constraining the distribution
    clauses: SparseSet<ClauseIndex>,
    /// The $\oplus$ of the labels of the variables of the distribution not set to false, rounded
    /// down and up. Recomputed from the labels when a value is removed, never by subtracting it: a
    /// difference of masses loses the precision of the small ones (and a semiring has no
    /// subtraction).
    remaining: ReversibleStack<(S, S)>,
}

/// A clause learned from a conflict
struct LearnedClause {
    literals: Vec<Literal>,
    /// Positions, in `literals`, of the two watched literals; both 0 for a single literal
    watched: [usize; 2],
}

pub(crate) struct SearchState<S> {
    trail: StateManager,
    variables: Vec<VariableState>,
    clauses: Vec<ClauseState>,
    distributions: Vec<DistributionState<S>>,
    /// For each variable, the clauses in which one of its literals is watched
    watchers: Vec<Vec<ClauseIndex>>,
    /// The label of each variable, rounded to nearest, down and up ($\bar 1$ for a
    /// deterministic variable, which has none)
    labels: Vec<[S; 3]>,
    /// The clauses learned from the conflicts
    learned: Vec<LearnedClause>,
    /// For each variable, the learned clauses in which one of its literals is watched
    learned_watchers: Vec<Vec<usize>>,
}

/// The position of the labels rounded with `rounding` in the entries of `SearchState::labels`
fn position(rounding: Rounding) -> usize {
    match rounding {
        Rounding::Nearest => 0,
        Rounding::Down => 1,
        Rounding::Up => 2,
    }
}

/// A reversible set filled with the given (distinct) elements, in their order
fn sparse_set_of(elements: &[ClauseIndex], trail: &mut StateManager) -> SparseSet<ClauseIndex> {
    SparseSet::from_distinct(elements, trail)
}

impl<S: OrderedSemiring> SearchState<S> {
    /// Creates the initial search state of the problem, with the labels `labels` (given in the
    /// order of the input, which may be that of a problem `problem` was reduced from): no variable
    /// is fixed, every clause is active and every distribution has all its mass.
    pub(crate) fn new(problem: &Problem, labels: &Labels<S>) -> Self {
        let mut trail = StateManager::default();
        let labels: Vec<[S; 3]> = problem
            .variables_iter()
            .map(|v| match problem[v].distribution() {
                None => [S::one(), S::one(), S::one()],
                Some(d) => {
                    let (d, value) = (
                        problem[d].old_index(),
                        problem[v].index_in_distribution().unwrap(),
                    );
                    [Rounding::Nearest, Rounding::Down, Rounding::Up]
                        .map(|r| labels.rounded(d, value, r).clone())
                }
            })
            .collect();
        let mass = |d: DistributionIndex| {
            let all = &labels;
            let labels = |rounding| {
                problem[d]
                    .iter_variables()
                    .map(move |v| all[v.0][position(rounding)].clone())
            };
            (
                S::sum_down(labels(Rounding::Down)),
                S::sum_up(labels(Rounding::Up)),
            )
        };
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
                is_head_f_reachable: trail.manage_bool(
                    problem[c].has_probabilistic_head()
                        || !problem[c].iter().any(|l| l.is_positive()),
                ),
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
                remaining: ReversibleStack::new(mass(d), &mut trail),
            })
            .collect();
        let mut state = Self {
            trail,
            variables,
            clauses,
            distributions,
            watchers: vec![],
            labels,
            learned: vec![],
            learned_watchers: (0..problem.number_variables()).map(|_| vec![]).collect(),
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
    pub(crate) fn trail(&self) -> &StateManager {
        &self.trail
    }

    /// The trail, for the reversible values of the other search structures
    pub(crate) fn trail_mut(&mut self) -> &mut StateManager {
        &mut self.trail
    }

    // --- VARIABLES --- //

    /// Returns the value of the variable
    pub(crate) fn value(&self, variable: VariableIndex) -> Option<bool> {
        self.trail.get_option_bool(self.variables[variable.0].value)
    }

    /// Returns true iff the variable is fixed
    pub(crate) fn is_fixed(&self, variable: VariableIndex) -> bool {
        self.value(variable).is_some()
    }

    /// Sets a variable to true or false. If it is probabilistic and set to false, the remaining
    /// mass of its distribution is computed again without it.
    pub(crate) fn set_variable(&mut self, problem: &Problem, variable: VariableIndex, value: bool) {
        self.trail
            .set_option_bool(self.variables[variable.0].value, value);

        // If probabilistic and false, update the counter
        if !value && problem[variable].is_probabilitic() {
            let distribution = problem[variable].distribution().unwrap();
            self.remove_value(problem, distribution);
        }
    }

    /// Returns an iterator on the constrained clauses in which the variable appears with a positive
    /// polarity
    pub(crate) fn positive_occurrences(
        &self,
        variable: VariableIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.variables[variable.0]
            .clauses_positive
            .iter(&self.trail)
    }

    /// Returns an iterator on the constrained clauses in which the variable appears with a negative
    /// polarity
    pub(crate) fn negative_occurrences(
        &self,
        variable: VariableIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.variables[variable.0]
            .clauses_negative
            .iter(&self.trail)
    }

    /// Returns the number of constrained clauses in which the variable appears
    pub(crate) fn number_clauses(&self, variable: VariableIndex) -> usize {
        let state = &self.variables[variable.0];
        state.clauses_positive.len(&self.trail) + state.clauses_negative.len(&self.trail)
    }

    // --- CLAUSES --- //

    /// Returns true iff the clause is constrained
    pub(crate) fn is_active(&self, clause: ClauseIndex) -> bool {
        self.trail.get_bool(self.clauses[clause.0].active)
    }

    /// Set the clause as unconstrained. This operation is reverted when the trail is restored.
    pub(crate) fn deactivate(&mut self, clause: ClauseIndex) {
        self.trail.set_bool(self.clauses[clause.0].active, false);
    }

    /// Marks as modified the active clauses in which `variable` occurs, whether it is watched in
    /// them or not
    pub(crate) fn set_modified_occurrences(&mut self, variable: VariableIndex) {
        let state = &self.variables[variable.0];
        for clause in state
            .clauses_positive
            .iter(&self.trail)
            .chain(state.clauses_negative.iter(&self.trail))
        {
            if self.trail.get_bool(self.clauses[clause.0].active) {
                self.trail.set_bool(self.clauses[clause.0].modified, true);
            }
        }
    }

    pub(crate) fn is_modified(&self, clause: ClauseIndex) -> bool {
        self.trail.get_bool(self.clauses[clause.0].modified)
    }

    /// Returns true iff the clause stil has unfixed deterministic variables in its body
    pub(crate) fn has_deterministic_in_body(&self, clause: ClauseIndex) -> bool {
        self.trail
            .get_usize(self.clauses[clause.0].number_deterministic_in_body)
            > 0
    }

    pub(crate) fn is_head_f_reachable(&self, clause: ClauseIndex) -> bool {
        self.trail
            .get_bool(self.clauses[clause.0].is_head_f_reachable)
    }

    /// Returns an iterator on the (constrained) parents of the clause
    pub(crate) fn parents(&self, clause: ClauseIndex) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.clauses[clause.0].parents.iter(&self.trail)
    }

    /// Returns an iterator on the (constrained) children of the clause
    pub(crate) fn children(&self, clause: ClauseIndex) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.clauses[clause.0].children.iter(&self.trail)
    }

    /// Returns the number of constrained parent of the clause
    pub(crate) fn number_constrained_parents(&self, clause: ClauseIndex) -> usize {
        self.clauses[clause.0].parents.len(&self.trail)
    }

    /// Returns the number of constrained children of the clause
    pub(crate) fn number_constrained_children(&self, clause: ClauseIndex) -> usize {
        self.clauses[clause.0].children.len(&self.trail)
    }

    /// Remove a parent from the parents of the clause. Reverted when the trail is restored.
    pub(crate) fn remove_parent(&mut self, clause: ClauseIndex, parent: ClauseIndex) {
        self.clauses[clause.0]
            .parents
            .remove(parent, &mut self.trail);
    }

    /// Remove a child from the children of the clause. Reverted when the trail is restored.
    pub(crate) fn remove_child(&mut self, clause: ClauseIndex, child: ClauseIndex) {
        self.clauses[clause.0]
            .children
            .remove(child, &mut self.trail);
    }

    /// Returns true iff the clause is unit: active, with its first watched literal unfixed and the
    /// second one fixed (the second watch is only left on a fixed literal when no other literal is
    /// unfixed, see `notify_variable_value`)
    pub(crate) fn is_unit(&self, problem: &Problem, clause: ClauseIndex) -> bool {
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
    pub(crate) fn unit_literal(&self, problem: &Problem, clause: ClauseIndex) -> Literal {
        debug_assert!(self.is_unit(problem, clause));
        problem[clause].literals()[self.clauses[clause.0].watched[0]]
    }

    // --- WATCHED LITERALS --- //

    /// Returns the number of clauses in which the variable is watched
    pub(crate) fn number_watchers(&self, variable: VariableIndex) -> usize {
        self.watchers[variable.0].len()
    }

    /// Returns the i-th clause in which the variable is watched
    pub(crate) fn watched_clause(&self, variable: VariableIndex, i: usize) -> ClauseIndex {
        self.watchers[variable.0][i]
    }

    /// The watched variable has been fixed: if another literal of the clause is unfixed and not
    /// watched, the first such literal (in the order of the clause) becomes the second watch, and
    /// the clause moves from the watchers of `variable` (at position `i` in its list) to the
    /// watchers of that literal's variable. Otherwise `variable` stays watched, in second position.
    /// Returns the variable watched in second position.
    pub(crate) fn notify_variable_value(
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
    pub(crate) fn constrained_distribution(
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
    pub(crate) fn size(&self, distribution: DistributionIndex) -> usize {
        self.trail
            .get_usize(self.distributions[distribution.0].size)
    }

    /// The $\oplus$ of the labels of the variables of the distribution not set to false, rounded
    /// down
    pub(crate) fn remaining_down(&self, distribution: DistributionIndex) -> &S {
        &self.distributions[distribution.0]
            .remaining
            .get(&self.trail)
            .0
    }

    /// The $\oplus$ of the labels of the variables of the distribution not set to false, rounded
    /// up
    pub(crate) fn remaining_up(&self, distribution: DistributionIndex) -> &S {
        &self.distributions[distribution.0]
            .remaining
            .get(&self.trail)
            .1
    }

    /// The label of the probabilistic `variable`, rounded to nearest
    pub(crate) fn label(&self, variable: VariableIndex) -> &S {
        &self.labels[variable.0][position(Rounding::Nearest)]
    }

    /// The label of the probabilistic `variable`, rounded down
    pub(crate) fn label_down(&self, variable: VariableIndex) -> &S {
        &self.labels[variable.0][position(Rounding::Down)]
    }

    /// The label of the probabilistic `variable`, rounded up
    pub(crate) fn label_up(&self, variable: VariableIndex) -> &S {
        &self.labels[variable.0][position(Rounding::Up)]
    }

    /// Accounts for a value of `distribution` just set to false
    fn remove_value(&mut self, problem: &Problem, distribution: DistributionIndex) {
        let remaining = || {
            problem[distribution]
                .iter_variables()
                .filter(|v| self.value(*v) != Some(false))
        };
        let down = S::sum_down(remaining().map(|v| self.label_down(v).clone()));
        let up = S::sum_up(remaining().map(|v| self.label_up(v).clone()));
        let state = &mut self.distributions[distribution.0];
        state.remaining.set((down, up), &mut self.trail);
        let size = state.size;
        let old_size = self.trail.get_usize(size);
        self.trail.set_usize(size, old_size - 1);
    }

    pub(crate) fn is_constrained(&self, distribution: DistributionIndex) -> bool {
        self.distributions[distribution.0].clauses.len(&self.trail) != 0
    }

    pub(crate) fn set_unconstrained(&mut self, distribution: DistributionIndex) {
        self.distributions[distribution.0]
            .clauses
            .remove_all(&mut self.trail);
    }

    pub(crate) fn remove_clause(&mut self, distribution: DistributionIndex, clause: ClauseIndex) {
        self.distributions[distribution.0]
            .clauses
            .remove(clause, &mut self.trail);
    }

    // --- PROPAGATION OVER THE OCCURRENCES OF A VARIABLE --- //

    /// Deactivates the active clauses in which the variable appears with the given polarity and
    /// appends them to `deactivated`.
    pub(crate) fn deactivate_occurrences(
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
    pub(crate) fn set_head_f_reachable_of_positive_occurrences(&mut self, variable: VariableIndex) {
        let state = &self.variables[variable.0];
        for clause in state.clauses_positive.iter(&self.trail) {
            self.trail
                .set_bool(self.clauses[clause.0].is_head_f_reachable, true);
        }
    }

    /// Decrements the number of deterministic variables in the body of the clauses in which the
    /// variable appears negatively
    pub(crate) fn decrement_deterministic_in_body_of_negative_occurrences(
        &mut self,
        variable: VariableIndex,
    ) {
        let state = &self.variables[variable.0];
        for clause in state.clauses_negative.iter(&self.trail) {
            self.trail
                .decrement_usize(self.clauses[clause.0].number_deterministic_in_body);
        }
    }
}

// --- LEARNED CLAUSES --- //

impl<S: OrderedSemiring> SearchState<S> {
    /// Whether `literal` is true (`Some(true)`), false (`Some(false)`) or unfixed (`None`)
    pub(crate) fn literal_value(&self, literal: Literal) -> Option<bool> {
        self.value(literal.to_variable())
            .map(|value| value == literal.is_positive())
    }

    /// Adds the clause `literals`, learned from a conflict, watched at the positions `watched`,
    /// and returns its index
    pub(crate) fn add_learned(&mut self, literals: Vec<Literal>, watched: [usize; 2]) -> usize {
        let index = self.learned.len();
        self.learned_watchers[literals[watched[0]].to_variable().0].push(index);
        if watched[1] != watched[0] {
            self.learned_watchers[literals[watched[1]].to_variable().0].push(index);
        }
        self.learned.push(LearnedClause { literals, watched });
        index
    }

    /// The literals of the learned clause `clause`
    pub(crate) fn learned_literals(&self, clause: usize) -> &[Literal] {
        &self.learned[clause].literals
    }

    /// The number of learned clauses
    pub(crate) fn number_learned(&self) -> usize {
        self.learned.len()
    }

    /// The literal of the learned clause `clause` that the clause forces: its only literal not
    /// false, if it is unfixed and every other literal is false
    pub(crate) fn learned_unit(&self, clause: usize) -> Option<Literal> {
        let mut unfixed = None;
        for literal in self.learned[clause].literals.iter() {
            match self.literal_value(*literal) {
                Some(true) => return None,
                Some(false) => {}
                None if unfixed.is_some() => return None,
                None => unfixed = Some(*literal),
            }
        }
        unfixed
    }

    /// Updates the learned clauses watched on `variable`, which was just fixed: a clause whose
    /// watched literal on `variable` became false moves the watch to another literal that is not
    /// false; if there is none, `unit` is called with its other watched literal if that one is
    /// unfixed (the clause forces it), and the index of a clause whose literals are all false is
    /// returned as an error (a conflict).
    pub(crate) fn propagate_learned(
        &mut self,
        variable: VariableIndex,
        mut unit: impl FnMut(Literal, usize),
    ) -> Result<(), usize> {
        let mut watchers = std::mem::take(&mut self.learned_watchers[variable.0]);
        let mut result = Ok(());
        let mut k = 0;
        while k < watchers.len() {
            let clause = watchers[k];
            let mut watched = self.learned[clause].watched;
            if self.learned[clause].literals[watched[0]].to_variable() == variable {
                watched.swap(0, 1);
            }
            let literals = &self.learned[clause].literals;
            if result.is_err() || self.literal_value(literals[watched[1]]) == Some(true) {
                k += 1;
                continue;
            }
            let replacement = (0..literals.len()).find(|p| {
                *p != watched[0]
                    && *p != watched[1]
                    && self.literal_value(literals[*p]) != Some(false)
            });
            if let Some(position) = replacement {
                let new_watcher = literals[position].to_variable();
                watched[1] = position;
                self.learned[clause].watched = watched;
                self.learned_watchers[new_watcher.0].push(clause);
                watchers.swap_remove(k);
                continue;
            }
            self.learned[clause].watched = watched;
            let other = self.learned[clause].literals[watched[0]];
            match self.literal_value(other) {
                Some(true) => {}
                None => unit(other, clause),
                Some(false) => result = Err(clause),
            }
            k += 1;
        }
        // No clause moved its watch to `variable` itself: the list is still free
        debug_assert!(self.learned_watchers[variable.0].is_empty());
        self.learned_watchers[variable.0] = watchers;
        result
    }
}

impl<S> SaveAndRestore for SearchState<S> {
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
    use crate::modelling::problem::examples::{lit, two_paths, two_paths_labels};
    use crate::semiring::{LogProbability, MaxLogProbability};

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

    /// Whether the remaining mass of `distribution`, rounded down and up, is `mass` up to
    /// rounding
    fn has_mass(
        state: &SearchState<LogProbability>,
        distribution: DistributionIndex,
        mass: f64,
    ) -> bool {
        let (down, up) = (
            state.remaining_down(distribution),
            state.remaining_up(distribution),
        );
        down.ln() <= mass.ln() && mass.ln() <= up.ln() && up.ln() - down.ln() < 1e-14
    }

    #[test]
    fn the_initial_state_has_nothing_fixed_and_everything_active() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let state = SearchState::new(&problem, &labels);
        assert!(problem.variables_iter().all(|v| !state.is_fixed(v)));
        assert!(problem.clauses_iter().all(|c| state.is_active(c)));
        assert_eq!(2, state.size(D0));
        assert!(has_mass(&state, D0, 1.0));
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
        let labels = two_paths_labels();
        let state = SearchState::new(&problem, &labels);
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
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.save_state();
        state.set_variable(&problem, V1, false);
        assert_eq!(Some(false), state.value(V1));
        assert_eq!(1, state.size(D0));
        assert!(has_mass(&state, D0, 0.4));
        state.restore_state();
        assert_eq!(None, state.value(V1));
        assert_eq!(2, state.size(D0));
        assert!(has_mass(&state, D0, 1.0));
    }

    #[test]
    fn setting_a_value_to_true_keeps_the_mass() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.set_variable(&problem, V1, true);
        assert_eq!(Some(true), state.value(V1));
        assert_eq!(2, state.size(D0));
        // The true value still counts in the mass when the other one is set to false
        state.set_variable(&problem, V2, false);
        assert!(has_mass(&state, D0, 0.6));
        // Deterministic variables have no distribution to update.
        state.set_variable(&problem, V5, false);
        assert_eq!(Some(false), state.value(V5));
    }

    #[test]
    fn a_clause_starts_f_reachable_when_its_head_is_false_or_probabilistic() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let state = SearchState::new(&problem, &labels);
        // C0 = 5 <- 1 and C1 = 6 <- 5, 3 have a deterministic head, C3 = not 6 has none (its
        // head is false), and C2 = 5 <- 2, 4 has a deterministic head too.
        assert!(!state.is_head_f_reachable(c(0)));
        assert!(!state.is_head_f_reachable(c(1)));
        assert!(!state.is_head_f_reachable(c(2)));
        assert!(state.is_head_f_reachable(c(3)));
        // A clause whose head is a value of a distribution is f-reachable from the start
        let problem = crate::modelling::problem::examples::two_paths_with(&[vec![1, -6]]);
        let labels = two_paths_labels();
        let state = SearchState::new(&problem, &labels);
        assert!(state.is_head_f_reachable(c(4)));
    }

    #[test]
    fn clause_updates_are_reverted_by_the_trail() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.save_state();
        state.deactivate(c(0));
        state.set_modified_occurrences(V5);
        // C1 is 6 <- 5, 3: setting 6 to false makes its head f-reachable
        state.set_head_f_reachable_of_positive_occurrences(V6);
        state.remove_parent(c(1), c(0));
        state.remove_child(c(0), c(1));
        state.decrement_deterministic_in_body_of_negative_occurrences(V5);
        assert!(!state.is_active(c(0)));
        assert!(state.is_modified(c(1)));
        assert!(state.is_head_f_reachable(c(1)));
        assert_eq!(vec![2], clauses(state.parents(c(1))));
        assert!(state.children(c(0)).next().is_none());
        assert!(!state.has_deterministic_in_body(c(1)));
        state.restore_state();
        assert!(state.is_active(c(0)));
        assert!(!state.is_modified(c(1)));
        assert!(!state.is_head_f_reachable(c(1)));
        assert_eq!(2, state.number_constrained_parents(c(1)));
        assert_eq!(1, state.number_constrained_children(c(0)));
        assert!(state.has_deterministic_in_body(c(1)));
    }

    #[test]
    fn fixing_a_variable_modifies_the_active_clauses_in_which_it_occurs_watched_or_not() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        // C1 = 6 <- 5, 3 watches 6 and 5, not 3: it is modified by 3 all the same
        assert!(!watched(&state, V3).contains(&1));
        state.save_state();
        state.set_modified_occurrences(V3);
        assert!(state.is_modified(c(1)));
        assert!(!state.is_modified(c(0)) && !state.is_modified(c(2)) && !state.is_modified(c(3)));
        state.restore_state();
        assert!(!state.is_modified(c(1)));
        // A clause already satisfied is not modified anymore: it leaves the cache keys anyway
        state.deactivate(c(0));
        state.set_modified_occurrences(V5);
        assert!(!state.is_modified(c(0)));
        assert!(state.is_modified(c(1)) && state.is_modified(c(2)));
    }

    fn watched(state: &SearchState<LogProbability>, variable: VariableIndex) -> Vec<usize> {
        (0..state.number_watchers(variable))
            .map(|i| state.watched_clause(variable, i).0)
            .collect()
    }

    #[test]
    fn a_clause_starts_watched_by_its_first_two_literals() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let state = SearchState::new(&problem, &labels);
        assert_eq!(vec![0, 1, 2], watched(&state, V5));
        assert_eq!(vec![1, 3], watched(&state, V6));
        assert_eq!(vec![0], watched(&state, V1));
        // Variable 3 is the third literal of C1.
        assert!(watched(&state, V3).is_empty());
    }

    #[test]
    fn a_fixed_watch_is_replaced_by_the_first_unfixed_literal() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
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
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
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
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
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
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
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
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.save_state();
        state.remove_clause(D0, c(0));
        assert!(state.is_constrained(D0));
        state.remove_clause(D0, c(2));
        assert!(!state.is_constrained(D0));
        state.set_unconstrained(D1);
        assert!(!state.is_constrained(D1));
        state.restore_state();
        assert!(state.is_constrained(D0) && state.is_constrained(D1));
    }

    #[test]
    fn deactivating_occurrences_reports_only_the_clauses_still_active() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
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
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        state.set_head_f_reachable_of_positive_occurrences(V5);
        assert!(state.is_head_f_reachable(c(0)) && state.is_head_f_reachable(c(2)));
        assert!(!state.is_head_f_reachable(c(1)));
        state.decrement_deterministic_in_body_of_negative_occurrences(V5);
        assert!(!state.has_deterministic_in_body(c(1)));
        assert!(state.has_deterministic_in_body(c(3)));
    }

    #[test]
    fn a_reversible_stack_restores_its_values_and_drops_the_dead_ones() {
        let mut trail = StateManager::default();
        let mut stack = ReversibleStack::new(String::from("a"), &mut trail);
        trail.save_state();
        stack.set(String::from("b"), &mut trail);
        trail.save_state();
        stack.set(String::from("c"), &mut trail);
        assert_eq!("c", stack.get(&trail));
        trail.restore_state();
        assert_eq!("b", stack.get(&trail));
        // After the backtrack, "c" is dead: the next value replaces it
        stack.set(String::from("d"), &mut trail);
        assert_eq!("d", stack.get(&trail));
        assert_eq!(3, stack.values.len());
        trail.restore_state();
        assert_eq!("a", stack.get(&trail));
    }

    #[test]
    fn the_masses_are_those_of_the_semiring_of_the_labels() {
        // two_paths in the max semiring: the mass of a distribution is its largest label left
        let problem = two_paths();
        let labels =
            Labels::<MaxLogProbability>::from_weights(&problem, &[vec![0.6, 0.4], vec![0.7, 0.3]])
                .unwrap();
        let mut state = SearchState::new(&problem, &labels);
        let mass = |state: &SearchState<MaxLogProbability>| state.remaining_up(D0).ln().exp();
        assert!((mass(&state) - 0.6).abs() < 1e-12);
        state.save_state();
        state.set_variable(&problem, V1, false);
        assert!((mass(&state) - 0.4).abs() < 1e-12);
        state.restore_state();
        assert!((mass(&state) - 0.6).abs() < 1e-12);
    }

    #[test]
    fn a_learned_clause_moves_its_watches_then_forces_its_last_literal_or_conflicts() {
        // The learned clause not 1 or not 3 or 5, watched on not 1 and not 3
        let problem = two_paths();
        let labels = two_paths_labels();
        let mut state = SearchState::new(&problem, &labels);
        let clause = state.add_learned(vec![lit(-1), lit(-3), lit(5)], [0, 1]);
        let mut forced = vec![];
        // 1 true: the watch moves from not 1 to 5, which is unfixed
        state.save_state();
        state.set_variable(&problem, V1, true);
        assert!(
            state
                .propagate_learned(V1, |l, c| forced.push((l, c)))
                .is_ok()
        );
        assert!(forced.is_empty());
        // 3 true: no literal left to watch, the clause forces 5
        state.set_variable(&problem, V3, true);
        assert!(
            state
                .propagate_learned(V3, |l, c| forced.push((l, c)))
                .is_ok()
        );
        assert_eq!(vec![(lit(5), clause)], forced);
        assert_eq!(Some(lit(5)), state.learned_unit(clause));
        // 5 false: every literal is false, a conflict
        state.set_variable(&problem, V5, false);
        assert_eq!(Err(clause), state.propagate_learned(V5, |_, _| {}));
        // The watches are not restored with the trail, and stay valid: back to nothing fixed,
        // the clause forces nothing until two of its literals are false
        state.restore_state();
        assert_eq!(None, state.learned_unit(clause));
        state.set_variable(&problem, V1, true);
        assert!(
            state
                .propagate_learned(V1, |_, _| panic!("nothing to force"))
                .is_ok()
        );
    }
}
