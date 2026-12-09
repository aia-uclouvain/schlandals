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

use search_trail::{ReversibleUsize, UsizeManager};

use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::LogProbability;

use super::modelling::literal::Literal;

/// The propagation found a conflict: the current partial assignment has no model.
#[derive(Debug)]
pub(crate) struct Conflict;

pub(crate) type PropagationResult = Result<(), Conflict>;

pub(crate) struct Propagator {
    propagation_stack: Vec<(VariableIndex, bool)>,
    unconstrained_clauses: Vec<ClauseIndex>,
    clause_flags: Vec<ClauseFlags>,
    assignments: Vec<Literal>,
    base_assignments: ReversibleUsize,
    unconstrained_distributions: Vec<DistributionIndex>,
    /// The mass of the last propagation (the weights of the values it set to true and the
    /// remaining masses of the distributions it left in no clause), rounded down and up
    propagation_prob: (LogProbability, LogProbability),
}

impl Propagator {
    pub(crate) fn new(state: &mut SearchState) -> Self {
        Self {
            propagation_stack: vec![],
            unconstrained_clauses: vec![],
            clause_flags: vec![],
            assignments: vec![],
            base_assignments: state.trail_mut().manage_usize(0),
            unconstrained_distributions: vec![],
            propagation_prob: (LogProbability::ZERO, LogProbability::ZERO),
        }
    }

    /// Sets the number of clauses for the f-reachable and t-reachable vectors
    pub(crate) fn init(&mut self, number_clauses: usize) {
        self.clause_flags.resize(number_clauses, ClauseFlags::new());
    }

    /// Adds a variable to be propagated with the given value
    pub(crate) fn add_to_propagation_stack(&mut self, variable: VariableIndex, value: bool) {
        self.propagation_stack.push((variable, value));
    }

    /// Propagates a variable to the given value. The component of the variable is also given to be able to use the {f-t}-reachability.
    pub(crate) fn propagate_variable(
        &mut self,
        variable: VariableIndex,
        value: bool,
        g: &Problem,
        state: &mut SearchState,
        component: ComponentIndex,
        extractor: &mut ComponentExtractor,
    ) -> PropagationResult {
        self.add_to_propagation_stack(variable, value);
        self.propagate(g, state, component, extractor)
    }

    /// Adds a clause to be processed as unconstrained
    pub(crate) fn add_unconstrained_clause(
        &mut self,
        clause: ClauseIndex,
        state: &mut SearchState,
    ) {
        if state.is_active(clause) {
            state.deactivate(clause);
            debug_assert!(!self.unconstrained_clauses.contains(&clause));
            self.unconstrained_clauses.push(clause);
        }
    }

    /// The mass of the last propagation, rounded down and up
    pub(crate) fn get_propagation_prob(&self) -> (LogProbability, LogProbability) {
        self.propagation_prob
    }

    /// Returns an iterator over the assignments made during the last propagation
    pub(crate) fn assignments_iter(
        &self,
        state: &SearchState,
    ) -> impl Iterator<Item = Literal> + '_ {
        let start = state.trail().get_usize(self.base_assignments);
        self.assignments.iter().skip(start).copied()
    }

    /// Returns true if there are any assignments in the assignments queue
    pub(crate) fn has_assignments(&self, state: &SearchState) -> bool {
        let start = state.trail().get_usize(self.base_assignments);
        start < self.assignments.len()
    }

    /// Returns true if there are any unconstrained distributions in the queue
    pub(crate) fn has_unconstrained_distribution(&self) -> bool {
        !self.unconstrained_distributions.is_empty()
    }

    /// Returns an iterator over the distribution made unconstrained during the last propagation
    pub(crate) fn unconstrained_distributions_iter(
        &self,
    ) -> impl Iterator<Item = DistributionIndex> + '_ {
        self.unconstrained_distributions.iter().copied()
    }

    /// Accounts for a distribution that the propagation left in no clause. If none of its values
    /// is true, any of its remaining values extends a model, so the propagated mass is multiplied
    /// by its remaining mass and the compiler sums its remaining values. If a value is true, its
    /// weight is already in the propagated mass.
    fn propagate_unconstrained_distribution(
        &mut self,
        g: &Problem,
        distribution: DistributionIndex,
        state: &SearchState,
    ) {
        if !g[distribution]
            .iter_variables()
            .any(|v| state.value(v) == Some(true))
        {
            self.unconstrained_distributions.push(distribution);
            let (down, up) = self.propagation_prob;
            self.propagation_prob = (
                down.mul_down(state.remaining_down(distribution)),
                up.mul_up(state.remaining_up(distribution)),
            );
        }
    }

    /// Propagates all the unconstrained clauses in the unconstrained clauses stack. It actually updates the sparse-sets of
    /// parents/children in the problem and, if necessary, computes the unconstrained probability of the distributions.
    /// It returns the overall unconstrained probability of the component after the whole propagation.
    pub(crate) fn propagate_unconstrained_clauses(&mut self, g: &Problem, state: &mut SearchState) {
        while let Some(clause) = self.unconstrained_clauses.pop() {
            for parent in state.parents(clause).collect::<Vec<ClauseIndex>>() {
                state.remove_child(parent, clause);
            }
            for child in state.children(clause).collect::<Vec<ClauseIndex>>() {
                state.remove_parent(child, clause);
            }
            debug_assert!(!self.unconstrained_clauses.contains(&clause));
            for distribution in g[clause]
                .iter_variables()
                .filter(|v| g[*v].is_probabilitic())
                .map(|v| g[v].distribution().unwrap())
                .collect::<Vec<DistributionIndex>>()
            {
                state.remove_clause(distribution, clause);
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

    pub(crate) fn restore(&mut self, state: &SearchState) {
        let limit = state.trail().get_usize(self.base_assignments);
        self.assignments.truncate(limit);
    }

    /// Propagates all variables in the propagation stack. The component of being currently solved is also passed as parameter to allow the computation of
    /// the {f-t}-reachability.
    pub(crate) fn propagate(
        &mut self,
        g: &Problem,
        state: &mut SearchState,
        component: ComponentIndex,
        extractor: &mut ComponentExtractor,
    ) -> PropagationResult {
        debug_assert!(self.unconstrained_clauses.is_empty());
        state
            .trail_mut()
            .set_usize(self.base_assignments, self.assignments.len());
        self.unconstrained_distributions.clear();
        self.propagation_prob = (LogProbability::ONE, LogProbability::ONE);
        while let Some((variable, value)) = self.propagation_stack.pop() {
            if let Some(v) = state.value(variable) {
                if v == value {
                    continue;
                }
                self.clear();
                // TODO: clause learning was removed to keep the problem immutable during the
                // search; re-add it in the search state, with a test, once the split is done.
                return PropagationResult::Err(Conflict);
            }
            self.assignments
                .push(Literal::from_variable(variable, value));
            state.set_variable(g, variable, value);

            if value {
                state.deactivate_occurrences(variable, true, &mut self.unconstrained_clauses);
            } else {
                state.deactivate_occurrences(variable, false, &mut self.unconstrained_clauses);
                state.set_head_f_reachable_of_positive_occurrences(variable);
            }

            for i in (0..state.number_watchers(variable)).rev() {
                let clause = state.watched_clause(variable, i);
                if state.is_active(clause) {
                    state.set_modified(clause);
                    state.notify_variable_value(g, clause, variable, i);
                    if state.is_unit(g, clause) {
                        let l = state.unit_literal(g, clause);
                        self.add_to_propagation_stack(l.to_variable(), l.is_positive());
                    }
                }
            }

            if g[variable].is_probabilitic() {
                let distribution = g[variable].distribution().unwrap();
                if !value {
                    for clause in state
                        .positive_occurrences(variable)
                        .collect::<Vec<ClauseIndex>>()
                    {
                        state.remove_clause(distribution, clause);
                    }
                }
                if value {
                    state.set_unconstrained(distribution);
                    let weight = g[variable].weight().unwrap();
                    let (down, up) = self.propagation_prob;
                    self.propagation_prob = (
                        down.mul_down(LogProbability::from_linear_down(weight)),
                        up.mul_up(LogProbability::from_linear_up(weight)),
                    );
                    for v in g[distribution]
                        .iter_variables()
                        .filter(|va| !state.is_fixed(*va) && *va != variable)
                    {
                        self.add_to_propagation_stack(v, false);
                    }
                } else if state.size(distribution) == 1
                    && let Some(v) = g[distribution]
                        .iter_variables()
                        .find(|v| !state.is_fixed(*v))
                {
                    self.add_to_propagation_stack(v, true);
                }
            } else if value {
                state.decrement_deterministic_in_body_of_negative_occurrences(variable);
            }
        }
        self.set_reachability(state, component, extractor);
        for clause in extractor.component_iter(component) {
            if !self.clause_flags[clause.0].is_reachable() {
                self.add_unconstrained_clause(clause, state);
            }
        }
        self.propagate_unconstrained_clauses(g, state);
        for distribution in extractor.component_distribution_iter(component) {
            if !state.is_constrained(distribution) {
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
    fn set_t_reachability(&mut self, state: &SearchState, clause: ClauseIndex) {
        if !self.clause_flags[clause.0].is_set(ClauseFlag::TrueReachable) {
            self.clause_flags[clause.0].set(ClauseFlag::TrueReachable);
            for child in state.children(clause) {
                if state.is_active(child) {
                    self.set_t_reachability(state, child);
                }
            }
        }
    }

    /// Sets the clause to be f-reachable and recursively sets its parents to be f-reachable. Notice
    /// that we will never sets a clause that is not in the current components. Since the current components
    /// contains all the constrained clauses reachable from the current clause, it contains all the parents of the
    /// clause. Since we juste unit-propagated the components, we only have to check for unconstrained clause to avoid unncessary
    /// computations.
    fn set_f_reachability(&mut self, state: &SearchState, clause: ClauseIndex) {
        if !self.clause_flags[clause.0].is_set(ClauseFlag::FalseReachable) {
            self.clause_flags[clause.0].set(ClauseFlag::FalseReachable);
            for parent in state.parents(clause) {
                if state.is_active(parent) {
                    self.set_f_reachability(state, parent);
                }
            }
        }
    }

    /// Sets the t-reachability and f-reachability for all clauses in the component
    fn set_reachability(
        &mut self,
        state: &mut SearchState,
        component: ComponentIndex,
        extractor: &ComponentExtractor,
    ) {
        // First we update the parents/child in the problem and clear the flags
        for clause in extractor.component_iter(component) {
            self.clause_flags[clause.0].clear();
            for parent in state.parents(clause).collect::<Vec<ClauseIndex>>() {
                if !state.is_active(parent) {
                    state.remove_parent(clause, parent);
                    state.remove_child(parent, clause);
                }
            }

            for child in state.children(clause).collect::<Vec<ClauseIndex>>() {
                if !state.is_active(child) {
                    state.remove_child(clause, child);
                    state.remove_parent(child, clause);
                }
            }
        }

        for clause in extractor.component_iter(component) {
            if state.is_active(clause) {
                if state.is_head_f_reachable(clause) {
                    self.set_f_reachability(state, clause);
                }
                if !state.has_deterministic_in_body(clause) {
                    self.set_t_reachability(state, clause);
                }
            }
        }
    }

    /// Starts again on a new search state (after preprocessing reduced the problem), for a
    /// problem with the given number of clauses.
    pub(crate) fn reset(&mut self, state: &mut SearchState, number_clauses: usize) {
        self.base_assignments = state.trail_mut().manage_usize(0);
        self.clause_flags = vec![ClauseFlags::new(); number_clauses];
        self.assignments.clear();
        self.clear();
    }
}

// --- Reachability flags of the clauses --- //

//  Inspired from @xgillard rsolve (https://www.github.com/xgillard/rsolve)

/// Flags that a clause can take
enum ClauseFlag {
    /// No flags
    Clear = 0,
    /// The clause is reachable from a clause whose implicant might be true
    TrueReachable = 1,
    /// The clause is reachable from a clause whose consequence might be false
    FalseReachable = 2,
}

#[derive(Clone, Copy)]
struct ClauseFlags(u8);

impl ClauseFlags {
    #[inline]
    fn new() -> Self {
        ClauseFlags(ClauseFlag::Clear as u8)
    }

    #[inline]
    fn set(&mut self, flag: ClauseFlag) {
        self.0 |= flag as u8;
    }

    #[inline]
    fn clear(&mut self) {
        self.0 = ClauseFlag::Clear as u8;
    }

    #[inline]
    fn is_set(&self, flag: ClauseFlag) -> bool {
        self.0 & (flag as u8) != 0
    }

    #[inline]
    fn is_reachable(&self) -> bool {
        self.0 ^ (ClauseFlag::FalseReachable as u8 | ClauseFlag::TrueReachable as u8) == 0
    }
}

impl Default for ClauseFlags {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caching::CachingScheme;
    use crate::common::Caching;
    use crate::modelling::builder::ProblemBuilder;

    /// A = {1: 0.2, 2: 0.3, 3: 0.5}, B = {4: 0.6, 5: 0.4}, and the clauses 6 <- 1, not 6, and the
    /// fact 4. The problem stores the values by decreasing weight: 1, 2, 3 are the indexes 2, 1,
    /// 0, and 4, 5 are 3, 4; 6 is 5.
    fn problem() -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.2, 0.3, 0.5]).unwrap();
        builder.add_distribution(vec![0.6, 0.4]).unwrap();
        for clause in [vec![6, -1], vec![-6], vec![4]] {
            builder.add_clause(clause).unwrap();
        }
        builder.build()
    }

    #[test]
    fn a_distribution_left_in_no_clause_keeps_its_remaining_mass() {
        // not 6 sets 6 to false, so 6 <- 1 sets 1 to false: A keeps 2 and 3, a mass of 0.8, and
        // is left in no clause. The fact 4 sets B to its value 4, of weight 0.6. Any assignment
        // that extends the propagation is a model, of mass 0.6 * 0.8 = 0.48 in all.
        let problem = problem();
        let mut state = SearchState::new(&problem);
        let mut propagator = Propagator::new(&mut state);
        let mut extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        propagator.init(problem.number_clauses());
        propagator.add_to_propagation_stack(VariableIndex(5), false);
        propagator.add_to_propagation_stack(VariableIndex(3), true);
        let result = propagator.propagate(&problem, &mut state, ComponentIndex(0), &mut extractor);
        assert!(result.is_ok());
        assert_eq!(Some(false), state.value(VariableIndex(2)));
        let (down, up) = propagator.get_propagation_prob();
        assert!(
            down.ln() <= 0.48f64.ln() && 0.48f64.ln() <= up.ln(),
            "{down:?} {up:?}"
        );
        assert!(up.ln() - down.ln() < 1e-14, "{down:?} {up:?}");
        // Only A is summed by the compiler: B has a value set to true
        assert_eq!(
            vec![DistributionIndex(0)],
            propagator
                .unconstrained_distributions_iter()
                .collect::<Vec<_>>()
        );
    }
}
