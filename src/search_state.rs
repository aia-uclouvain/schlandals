//! The state of the search: everything that changes while the solver explores the problem, kept
//! apart from the `Problem`, which holds what the input defines.
//!
//! `SearchState` owns the trail (`StateManager`) and, for each variable, clause and distribution
//! of the problem, the reversible values the search reads and updates: the value of a variable
//! and the active clauses in which it appears (`crate::occurrences`); whether a clause is
//! active, and the counters of the {f,t}-reachability; the number of unfixed values, the
//! remaining mass (in the semiring of the labels) and the number of clauses that still constrain a
//! distribution.
//! They are indexed by the same `VariableIndex`, `ClauseIndex` and `DistributionIndex` as the
//! problem.
//!
//! The implication graph of the clauses is not stored: a clause $p$ is a parent of a clause $c$
//! when the head of $p$ is in the body of $c$, and these edges are read from the active
//! occurrences of the variables. The graph of the search keeps the edges between active clauses
//! (`parents`, `children`): an edge leaves it exactly when one of its clauses is deactivated, since
//! fixing the variable of the edge satisfies one of them (true, the parent, whose head it is;
//! false, the child, which has it negated in its body). A Horn clause has one head, so two
//! variables of a body never give the same parent, and the number of active parents of $c$ is
//! the sum, over the variables of its body, of the number of active clauses with that variable as
//! head (`number_constrained_parents`). A deactivated clause leaves the active occurrences of its
//! variables at once.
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
//! The reversible sets start as the lists of the problem, in their order. Removals permute them,
//! so the order in which the search visits the clauses depends on its history.
//!
//! Other search structures (the propagator, the component extractor) keep their own reversible
//! values in the same trail, through `trail` and `trail_mut`.
//!
//! Finally, it holds the clauses learned from the conflicts (see `crate::propagator`). They are
//! implied by the problem, so they are kept when the trail is restored, and only serve to
//! propagate: they are in no component, no cache key and no reachability. Each has two watched
//! literals, in the standard scheme: a watch moves only to a literal that is not false.

use crate::incidence::Incidence;
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::labels::Labels;
use crate::modelling::literal::Literal;
use crate::modelling::problem::Problem;
use crate::occurrences::Occurrences;
use crate::semiring::{OrderedSemiring, Rounding};
use search_trail::{
    BoolManager, OptionBoolManager, ReversibleBool, ReversibleOptionBool, ReversibleUsize,
    SaveAndRestore, StateManager, UsizeManager,
};

/// The search state of a variable
struct VariableState {
    /// The value assigned to the variable
    value: ReversibleOptionBool,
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
    /// The active clauses in which each variable appears, with each polarity
    occurrences: Occurrences,
    clauses: Vec<ClauseState>,
    distributions: Vec<DistributionState<S>>,
    /// For each distribution, the clauses that still constrain it (see `remove_clause`)
    constraining: Incidence,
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
            .map(|_| VariableState {
                value: trail.manage_option_bool(None),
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
            })
            .collect();
        let distributions = problem
            .distributions_iter()
            .map(|d| DistributionState {
                size: trail.manage_usize(problem[d].domain_size),
                remaining: ReversibleStack::new(mass(d), &mut trail),
            })
            .collect();
        let occurrences = Occurrences::new(problem, &mut trail);
        let constraining = Incidence::new(
            problem.number_distributions(),
            problem.number_clauses(),
            |clause| {
                problem[clause]
                    .iter_variables()
                    .filter_map(|v| problem[v].distribution().map(|d| d.0))
            },
            &mut trail,
        );
        let mut state = Self {
            trail,
            variables,
            occurrences,
            clauses,
            distributions,
            constraining,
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

    /// Returns an iterator on the active clauses in which the variable appears with a positive
    /// polarity
    pub(crate) fn positive_occurrences(
        &self,
        variable: VariableIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.occurrences.iter(&self.trail, variable, true)
    }

    /// Returns an iterator on the active clauses in which the variable appears with a negative
    /// polarity
    pub(crate) fn negative_occurrences(
        &self,
        variable: VariableIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        self.occurrences.iter(&self.trail, variable, false)
    }

    // --- CLAUSES --- //

    /// Returns true iff the clause is constrained
    pub(crate) fn is_active(&self, clause: ClauseIndex) -> bool {
        self.trail.get_bool(self.clauses[clause.0].active)
    }

    /// Set the clause as unconstrained, and removes it from the active occurrences of its
    /// variables. This operation is reverted when the trail is restored.
    pub(crate) fn deactivate(&mut self, clause: ClauseIndex) {
        debug_assert!(self.is_active(clause));
        self.trail.set_bool(self.clauses[clause.0].active, false);
        self.occurrences.remove(&mut self.trail, clause);
    }

    /// Marks as modified the active clauses in which `variable` occurs, whether it is watched in
    /// them or not
    pub(crate) fn set_modified_occurrences(&mut self, variable: VariableIndex) {
        for positive in [false, true] {
            for i in 0..self.occurrences.len(&self.trail, variable, positive) {
                let clause = self.occurrences.get(&self.trail, variable, positive, i);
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

    /// Returns an iterator on the active parents of the clause: the active clauses whose head is
    /// in its body, other than itself (see the module documentation), each once.
    pub(crate) fn parents<'a>(
        &'a self,
        problem: &'a Problem,
        clause: ClauseIndex,
    ) -> impl Iterator<Item = ClauseIndex> + 'a {
        let literals = problem[clause].literals();
        literals
            .iter()
            .enumerate()
            // A literal written twice is one occurrence
            .filter(|(i, l)| !l.is_positive() && !literals[..*i].contains(l))
            .flat_map(move |(_, l)| self.positive_occurrences(l.to_variable()))
            .filter(move |p| *p != clause)
    }

    /// Returns an iterator on the active children of the clause: the active clauses with its
    /// head in their body, other than itself (see the module documentation)
    pub(crate) fn children<'a>(
        &'a self,
        problem: &'a Problem,
        clause: ClauseIndex,
    ) -> impl Iterator<Item = ClauseIndex> + 'a {
        problem[clause]
            .iter()
            .filter(|l| l.is_positive())
            .flat_map(move |l| self.negative_occurrences(l.to_variable()))
            .filter(move |c| *c != clause)
    }

    /// Returns the number of active parents of the clause: for each variable of its body, the
    /// number of active clauses with that variable as head, less the clause itself if it is an
    /// active one
    pub(crate) fn number_constrained_parents(
        &self,
        problem: &Problem,
        clause: ClauseIndex,
    ) -> usize {
        let literals = problem[clause].literals();
        let mut number = 0;
        for (i, literal) in literals.iter().enumerate() {
            if literal.is_positive() || literals[..i].contains(literal) {
                continue;
            }
            let variable = literal.to_variable();
            number += self.occurrences.len(&self.trail, variable, true);
            if self.is_active(clause) && literals.contains(&Literal::from_variable(variable, true))
            {
                number -= 1;
            }
        }
        number
    }

    /// Returns the number of active children of the clause: the number of active clauses with its
    /// head in their body, less the clause itself if it is an active one
    pub(crate) fn number_constrained_children(
        &self,
        problem: &Problem,
        clause: ClauseIndex,
    ) -> usize {
        let literals = problem[clause].literals();
        let Some(head) = literals.iter().find(|l| l.is_positive()) else {
            return 0;
        };
        let number = self.occurrences.len(&self.trail, head.to_variable(), false);
        if self.is_active(clause)
            && literals.contains(&Literal::from_variable(head.to_variable(), false))
        {
            number - 1
        } else {
            number
        }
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

    /// Whether a clause still constrains the distribution
    pub(crate) fn is_constrained(&self, distribution: DistributionIndex) -> bool {
        self.constraining.len(&self.trail, distribution.0) != 0
    }

    /// No clause constrains the distribution anymore, until the trail is restored
    pub(crate) fn set_unconstrained(&mut self, distribution: DistributionIndex) {
        self.constraining.clear(&mut self.trail, distribution.0);
    }

    /// The clause, which has a variable of the distribution, does not constrain it anymore, until
    /// the trail is restored. Removing it again, or after `set_unconstrained`, does nothing.
    pub(crate) fn remove_clause(&mut self, distribution: DistributionIndex, clause: ClauseIndex) {
        self.constraining
            .remove_from(&mut self.trail, distribution.0, clause);
    }

    // --- PROPAGATION OVER THE OCCURRENCES OF A VARIABLE --- //

    /// Deactivates the active clauses in which the variable appears with the given polarity and
    /// appends them to `deactivated`, from the last of the list: each one leaves the list, so the
    /// next is the new last one.
    pub(crate) fn deactivate_occurrences(
        &mut self,
        variable: VariableIndex,
        positive: bool,
        deactivated: &mut Vec<ClauseIndex>,
    ) {
        let number = self.occurrences.len(&self.trail, variable, positive);
        for last in (0..number).rev() {
            let clause = self.occurrences.get(&self.trail, variable, positive, last);
            self.deactivate(clause);
            debug_assert!(!deactivated.contains(&clause));
            deactivated.push(clause);
        }
    }

    /// Sets the head of the clauses in which the variable appears positively as f-reachable
    pub(crate) fn set_head_f_reachable_of_positive_occurrences(
        &mut self,
        problem: &Problem,
        variable: VariableIndex,
    ) {
        for clause in problem[variable].clauses_positive() {
            self.trail
                .set_bool(self.clauses[clause.0].is_head_f_reachable, true);
        }
    }

    /// Decrements the number of deterministic variables in the body of the clauses in which the
    /// variable appears negatively
    pub(crate) fn decrement_deterministic_in_body_of_negative_occurrences(
        &mut self,
        problem: &Problem,
        variable: VariableIndex,
    ) {
        for clause in problem[variable].clauses_negative() {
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
    }

    #[test]
    fn the_graph_and_the_occurrences_start_as_in_the_problem() {
        let problem = two_paths();
        let labels = two_paths_labels();
        let state = SearchState::new(&problem, &labels);
        assert_eq!(vec![0, 2], clauses(state.parents(&problem, c(1))));
        assert_eq!(vec![3], clauses(state.children(&problem, c(1))));
        assert_eq!(vec![0, 2], clauses(state.positive_occurrences(V5)));
        assert_eq!(vec![1], clauses(state.negative_occurrences(V5)));
        assert_eq!(2, state.number_constrained_parents(&problem, c(1)));
        assert_eq!(1, state.number_constrained_children(&problem, c(1)));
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
        state.set_head_f_reachable_of_positive_occurrences(&problem, V6);
        state.decrement_deterministic_in_body_of_negative_occurrences(&problem, V5);
        assert!(!state.is_active(c(0)));
        assert!(state.is_modified(c(1)));
        assert!(state.is_head_f_reachable(c(1)));
        // C0 = 5 <- 1 leaves the graph: C2 is the only parent of C1 left
        assert_eq!(vec![2], clauses(state.parents(&problem, c(1))));
        assert_eq!(1, state.number_constrained_parents(&problem, c(1)));
        assert!(!state.has_deterministic_in_body(c(1)));
        state.restore_state();
        assert!(state.is_active(c(0)));
        assert!(!state.is_modified(c(1)));
        assert!(!state.is_head_f_reachable(c(1)));
        assert_eq!(2, state.number_constrained_parents(&problem, c(1)));
        assert_eq!(1, state.number_constrained_children(&problem, c(0)));
        assert!(state.has_deterministic_in_body(c(1)));
    }

    #[test]
    fn a_repeated_literal_or_the_clause_itself_is_not_a_second_edge() {
        // C4 = 6 <- 5, 5: C0 and C2 are its parents once each, and it is a second child of C0
        let problem = crate::modelling::problem::examples::two_paths_with(&[vec![6, -5, -5]]);
        let state = SearchState::new(&problem, &two_paths_labels());
        assert_eq!(vec![0, 2], clauses(state.parents(&problem, c(4))));
        assert_eq!(2, state.number_constrained_parents(&problem, c(4)));
        assert_eq!(vec![1, 4], clauses(state.children(&problem, c(0))));
        assert_eq!(2, state.number_constrained_children(&problem, c(0)));
        // C4 = 5 <- 5, 3 has its head in its body: it is not its own parent or child
        let problem = crate::modelling::problem::examples::two_paths_with(&[vec![5, -5, -3]]);
        let state = SearchState::new(&problem, &two_paths_labels());
        assert_eq!(vec![0, 2], clauses(state.parents(&problem, c(4))));
        assert_eq!(2, state.number_constrained_parents(&problem, c(4)));
        assert_eq!(vec![1], clauses(state.children(&problem, c(4))));
        assert_eq!(1, state.number_constrained_children(&problem, c(4)));
    }

    #[test]
    fn the_numbers_of_parents_and_children_are_those_of_the_active_graph() {
        // Deactivates clauses in a pseudo-random order, one level of the trail each, and checks
        // the numbers of every clause against its edges, then restores them level by level
        let problem = crate::modelling::problem::examples::two_paths_with(&[
            vec![6, -5, -5],
            vec![5, -5, -3],
            vec![-6, -2],
            vec![5, -4],
        ]);
        let mut state = SearchState::new(&problem, &two_paths_labels());
        let check = |state: &SearchState<LogProbability>| {
            for clause in problem.clauses_iter() {
                let parents = state.parents(&problem, clause).collect::<Vec<_>>();
                let children = state.children(&problem, clause).collect::<Vec<_>>();
                assert!(parents.iter().chain(&children).all(|n| state.is_active(*n)));
                assert_eq!(
                    parents.len(),
                    state.number_constrained_parents(&problem, clause)
                );
                assert_eq!(
                    children.len(),
                    state.number_constrained_children(&problem, clause)
                );
            }
        };
        let order = [3, 7, 0, 5, 1, 6, 2, 4];
        let initial = problem
            .clauses_iter()
            .map(|c| state.parents(&problem, c).count())
            .collect::<Vec<_>>();
        for clause in order {
            check(&state);
            state.save_state();
            state.deactivate(c(clause));
        }
        check(&state);
        for _ in order {
            state.restore_state();
            check(&state);
        }
        let restored = problem
            .clauses_iter()
            .map(|c| state.parents(&problem, c).count())
            .collect::<Vec<_>>();
        assert_eq!(initial, restored);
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
    fn a_clause_constrains_each_of_its_distributions_once() {
        // C4 = not (1 and 2 and 3): two values of D0, one of D1. D0 is in C0, C2 and C4.
        let problem = crate::modelling::problem::examples::two_paths_with(&[vec![-1, -2, -3]]);
        let mut state = SearchState::new(&problem, &two_paths_labels());
        state.save_state();
        state.remove_clause(D0, c(4));
        // Removed twice (as when a clause is deactivated after a value of its distribution was
        // set to false): it counts once
        state.remove_clause(D0, c(4));
        state.remove_clause(D0, c(0));
        assert!(state.is_constrained(D0));
        state.remove_clause(D0, c(2));
        assert!(!state.is_constrained(D0));
        state.restore_state();
        assert!(state.is_constrained(D0));
        // After `set_unconstrained`, a removal does nothing, and the restore gives back all of them
        state.save_state();
        state.set_unconstrained(D0);
        state.remove_clause(D0, c(4));
        assert!(!state.is_constrained(D0));
        state.restore_state();
        for clause in [0, 2] {
            state.remove_clause(D0, c(clause));
        }
        assert!(state.is_constrained(D0));
        state.remove_clause(D0, c(4));
        assert!(!state.is_constrained(D0));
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
        state.set_head_f_reachable_of_positive_occurrences(&problem, V5);
        assert!(state.is_head_f_reachable(c(0)) && state.is_head_f_reachable(c(2)));
        assert!(!state.is_head_f_reachable(c(1)));
        state.decrement_deterministic_in_body_of_negative_occurrences(&problem, V5);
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
