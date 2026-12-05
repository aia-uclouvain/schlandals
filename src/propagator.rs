//! This module give the implentation of the propagator used during the search.
//! It is called at the creation of the solver, to do an initial propagation, and
//! during the search after all branching decisions.
//! In practice, it first does a boolean unit propagation (BUP) until a fix point is
//! reached.
//! In our case, the BUP works as follows (any inconsistency throws an UNSAT errors and ends
//! the propagation immediatly):
//!     - There is a propagation stack S
//!     - While S is not empty, pop a tuple (variable, value) and assign value to variable
//!     - if value = true:
//!         - If the variable is probabilistic, for all variable v' in the distribution, add (v', false)
//!           to the propagation stack
//!         - Set all clauses which have the variable as their head to be unconstrained
//!         - Remove the variable from the body of all the clauses in which it appears. If the body has no
//!           more variable in it, add to the propagation stack (head, true) with head the head of the clause.
//!     - if value = false:
//!         - If the variable is probabilistic and only one variable (v') remain not fixed in the distribution,
//!           add (v', true) to the propagation stack
//!         - Set all the clauses which have the variable in their implicant as unconstrained
//!         
//! Once this is done, each clause is set as f-reachable or t-reachable. A clause is f-reachable if
//!     1. Its head is set to F OR
//!     2. Its head is an unfixed probabilistic variable OR
//!     3. One of its descendant in the implication problem is f-reachable
//! On the other hand, a clause is t-reachable if
//!     1. Its implicant has no deterministic variable OR
//!     2. One of its ancestor in the implication problem is t-reachable
//!
//! This is done by a simple traversal of the implication problem, starting from the clauses respecting condition
//! 1,2 for f-reachability or 1 for t-reachability. Finally every unconstrained clause is processed.

use search_trail::{ReversibleUsize, StateManager, UsizeManager};

use crate::common::rational;
use crate::core::components::{ComponentExtractor, ComponentIndex};
use crate::core::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::core::problem::Problem;
use malachite::rational::Rational;

use super::core::flags::*;
use super::core::literal::Literal;

/// The propagation found a conflict: the current partial assignment has no model.
#[derive(Debug)]
pub struct Conflict;

pub type PropagationResult = Result<(), Conflict>;

pub struct Propagator {
    propagation_stack: Vec<(VariableIndex, bool)>,
    unconstrained_clauses: Vec<ClauseIndex>,
    clause_flags: Vec<ClauseFlags>,
    assignments: Vec<Literal>,
    base_assignments: ReversibleUsize,
    unconstrained_distributions: Vec<DistributionIndex>,
    propagation_prob: Rational,
}

impl Propagator {
    pub fn new(state: &mut StateManager) -> Self {
        Self {
            propagation_stack: vec![],
            unconstrained_clauses: vec![],
            clause_flags: vec![],
            assignments: vec![],
            base_assignments: state.manage_usize(0),
            unconstrained_distributions: vec![],
            propagation_prob: rational(0.0),
        }
    }

    /// Sets the number of clauses for the f-reachable and t-reachable vectors
    pub fn init(&mut self, number_clauses: usize) {
        self.clause_flags.resize(number_clauses, ClauseFlags::new());
    }

    /// Adds a variable to be propagated with the given value
    pub fn add_to_propagation_stack(&mut self, variable: VariableIndex, value: bool) {
        self.propagation_stack.push((variable, value));
    }

    /// Propagates a variable to the given value. The component of the variable is also given to be able to use the {f-t}-reachability.
    pub fn propagate_variable(
        &mut self,
        variable: VariableIndex,
        value: bool,
        g: &mut Problem,
        state: &mut StateManager,
        component: ComponentIndex,
        extractor: &mut ComponentExtractor,
    ) -> PropagationResult {
        self.add_to_propagation_stack(variable, value);
        self.propagate(g, state, component, extractor)
    }

    /// Adds a clause to be processed as unconstrained
    pub fn add_unconstrained_clause(
        &mut self,
        clause: ClauseIndex,
        g: &Problem,
        state: &mut StateManager,
    ) {
        if g[clause].is_active(state) {
            g.deactivate_clause(clause, state);
            debug_assert!(!self.unconstrained_clauses.contains(&clause));
            self.unconstrained_clauses.push(clause);
        }
    }

    /// Returns the propagation probability of the last call to propagate
    pub fn get_propagation_prob(&self) -> Rational {
        self.propagation_prob.clone()
    }

    /// Returns an iterator over the assignments made during the last propagation
    pub fn assignments_iter(&self, state: &StateManager) -> impl Iterator<Item = Literal> + '_ {
        let start = state.get_usize(self.base_assignments);
        self.assignments.iter().skip(start).copied()
    }

    /// Returns true if there are any assignments in the assignments queue
    pub fn has_assignments(&self, state: &StateManager) -> bool {
        let start = state.get_usize(self.base_assignments);
        start < self.assignments.len()
    }

    /// Returns true if there are any unconstrained distributions in the queue
    pub fn has_unconstrained_distribution(&self) -> bool {
        !self.unconstrained_distributions.is_empty()
    }

    /// Returns an iterator over the distribution made unconstrained during the last propagation
    pub fn unconstrained_distributions_iter(&self) -> impl Iterator<Item = DistributionIndex> + '_ {
        self.unconstrained_distributions.iter().copied()
    }

    /// Computes the unconstrained probability of a distribution. When a distribution does not appear anymore in any constrained
    /// clauses, the probability of branching on it can be pre-computed. This is what this function returns.
    fn propagate_unconstrained_distribution(
        &mut self,
        g: &Problem,
        distribution: DistributionIndex,
        state: &StateManager,
    ) {
        if g[distribution].is_constrained(state) {
            self.unconstrained_distributions.push(distribution);
            self.propagation_prob *= rational(g[distribution].remaining(state));
        }
    }

    /// Propagates all the unconstrained clauses in the unconstrained clauses stack. It actually updates the sparse-sets of
    /// parents/children in the problem and, if necessary, computes the unconstrained probability of the distributions.
    /// It returns the overall unconstrained probability of the component after the whole propagation.
    pub fn propagate_unconstrained_clauses(&mut self, g: &mut Problem, state: &mut StateManager) {
        while let Some(clause) = self.unconstrained_clauses.pop() {
            for parent in g[clause].iter_parents(state).collect::<Vec<ClauseIndex>>() {
                g[parent].remove_child(clause, state);
            }
            for child in g[clause].iter_children(state).collect::<Vec<ClauseIndex>>() {
                g[child].remove_parent(clause, state);
            }
            debug_assert!(!self.unconstrained_clauses.contains(&clause));
            for distribution in g[clause]
                .iter_variables()
                .filter(|v| g[*v].is_probabilitic())
                .map(|v| g[v].distribution().unwrap())
                .collect::<Vec<DistributionIndex>>()
            {
                g[distribution].remove_clause(clause, state);
            }
        }
    }

    /// Clears the propagation stack as well as the unconstrained clauses stack. This function
    /// is called when an UNSAT has been encountered.
    fn clear(&mut self) {
        self.propagation_stack.clear();
        self.unconstrained_clauses.clear();
        self.unconstrained_distributions.clear();
    }

    pub fn restore(&mut self, state: &StateManager) {
        let limit = state.get_usize(self.base_assignments);
        self.assignments.truncate(limit);
    }

    /// Propagates all variables in the propagation stack. The component of being currently solved is also passed as parameter to allow the computation of
    /// the {f-t}-reachability.
    pub fn propagate(
        &mut self,
        g: &mut Problem,
        state: &mut StateManager,
        component: ComponentIndex,
        extractor: &mut ComponentExtractor,
    ) -> PropagationResult {
        debug_assert!(self.unconstrained_clauses.is_empty());
        state.set_usize(self.base_assignments, self.assignments.len());
        self.unconstrained_distributions.clear();
        self.propagation_prob = rational(1.0);
        while let Some((variable, value)) = self.propagation_stack.pop() {
            if let Some(v) = g[variable].value(state) {
                if v == value {
                    continue;
                }
                self.clear();
                // TODO: clause learning was removed to keep the problem immutable during the
                // search; re-add it in the search state, with a test, once the split is done.
                return PropagationResult::Err(Conflict);
            }
            self.assignments.push(Literal::from_variable(
                variable,
                value,
                g[variable].get_value_index(),
            ));
            g.set_variable(variable, value, state);

            if value {
                for clause in g[variable].iter_clauses_positive_occurence(state) {
                    self.add_unconstrained_clause(clause, g, state);
                }
            } else {
                for clause in g[variable].iter_clauses_negative_occurence(state) {
                    self.add_unconstrained_clause(clause, g, state);
                }
                for clause in g[variable].iter_clauses_positive_occurence(state) {
                    g[clause].set_head_f_reachable(state);
                }
            }

            for i in (0..g.number_watchers(variable)).rev() {
                let clause = g.get_clause_watched(variable, i);
                if g[clause].is_active(state) {
                    g[clause].modified(state);
                    let new_watcher = g[clause].notify_variable_value(variable, state);
                    if new_watcher != variable {
                        g.remove_watcher(variable, i);
                        g.add_watcher(new_watcher, clause);
                    }
                    if g[clause].is_unit(state) {
                        let l = g[clause].get_unit_assigment(state);
                        self.add_to_propagation_stack(l.to_variable(), l.is_positive());
                    }
                }
            }

            if g[variable].is_probabilitic() {
                let distribution = g[variable].distribution().unwrap();
                if !value {
                    for clause in g[variable]
                        .iter_clauses_positive_occurence(state)
                        .collect::<Vec<ClauseIndex>>()
                    {
                        g[distribution].remove_clause(clause, state);
                    }
                }
                if value {
                    g[distribution].set_unconstrained(state);
                    self.propagation_prob *= g[variable].weight().unwrap();
                    for v in g[distribution]
                        .iter_variables()
                        .filter(|va| !g[*va].is_fixed(state) && *va != variable)
                    {
                        self.add_to_propagation_stack(v, false);
                    }
                } else if g[distribution].size(state) == 1
                    && let Some(v) = g[distribution]
                        .iter_variables()
                        .find(|v| !g[*v].is_fixed(state))
                {
                    self.add_to_propagation_stack(v, true);
                }
            } else if value {
                for clause in g[variable].iter_clauses_negative_occurence(state) {
                    g[clause].decrement_deterministic_in_body(state);
                }
            }
        }
        self.set_reachability(g, state, component, extractor);
        for clause in extractor.component_iter(component) {
            if !self.clause_flags[clause.0].is_reachable() {
                self.add_unconstrained_clause(clause, g, state);
            }
        }
        self.propagate_unconstrained_clauses(g, state);
        for distribution in extractor.component_distribution_iter(component) {
            if !g[distribution].is_constrained(state) {
                self.propagate_unconstrained_distribution(g, distribution, state);
            }
        }
        PropagationResult::Ok(())
    }

    /// Sets the clause to be t-reachable and recursively sets its children to be t-reachable. Notice
    /// that we will never sets a clause that is not in the current components. Since the current components
    /// contains all the constrained clauses reachable from the current clause, it contains all the children of the
    /// clause. Since we juste unit-propagated the components, we only have to check for unconstrained clause to avoid unncessary
    /// computations.
    fn set_t_reachability(&mut self, g: &Problem, state: &StateManager, clause: ClauseIndex) {
        if !self.clause_flags[clause.0].is_set(ClauseFlag::TrueReachable) {
            self.clause_flags[clause.0].set(ClauseFlag::TrueReachable);
            for child in g[clause].iter_children(state) {
                if g[child].is_active(state) {
                    self.set_t_reachability(g, state, child);
                }
            }
        }
    }

    /// Sets the clause to be f-reachable and recursively sets its parents to be f-reachable. Notice
    /// that we will never sets a clause that is not in the current components. Since the current components
    /// contains all the constrained clauses reachable from the current clause, it contains all the parents of the
    /// clause. Since we juste unit-propagated the components, we only have to check for unconstrained clause to avoid unncessary
    /// computations.
    fn set_f_reachability(&mut self, g: &Problem, state: &StateManager, clause: ClauseIndex) {
        if !self.clause_flags[clause.0].is_set(ClauseFlag::FalseReachable) {
            self.clause_flags[clause.0].set(ClauseFlag::FalseReachable);
            for parent in g[clause].iter_parents(state) {
                if g[parent].is_active(state) {
                    self.set_f_reachability(g, state, parent);
                }
            }
        }
    }

    /// Sets the t-reachability and f-reachability for all clauses in the component
    fn set_reachability(
        &mut self,
        g: &mut Problem,
        state: &mut StateManager,
        component: ComponentIndex,
        extractor: &ComponentExtractor,
    ) {
        // First we update the parents/child in the problem and clear the flags
        for clause in extractor.component_iter(component) {
            self.clause_flags[clause.0].clear();
            for parent in g[clause].iter_parents(state).collect::<Vec<ClauseIndex>>() {
                if !g[parent].is_active(state) {
                    g[clause].remove_parent(parent, state);
                    g[parent].remove_child(clause, state);
                }
            }

            for child in g[clause].iter_children(state).collect::<Vec<ClauseIndex>>() {
                if !g[child].is_active(state) {
                    g[clause].remove_child(child, state);
                    g[child].remove_parent(clause, state);
                }
            }
        }

        for clause in extractor.component_iter(component) {
            if g[clause].is_active(state) {
                if g[clause].is_head_f_reachable(state) {
                    self.set_f_reachability(g, state, clause);
                }
                if !g[clause].has_deterministic_in_body(state) {
                    self.set_t_reachability(g, state, clause);
                }
            }
        }
    }

    pub fn iter_propagated_assignments(&self) -> impl Iterator<Item = Literal> + '_ {
        self.assignments.iter().copied()
    }

    pub fn reduce(&mut self, number_clauses: usize) {
        self.clause_flags.truncate(number_clauses);
        self.clause_flags.shrink_to_fit();
        self.assignments.clear();
    }
}
