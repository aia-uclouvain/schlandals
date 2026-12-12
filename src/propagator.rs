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
//!
//! # Clause learning
//!
//! With clause learning, each assignment records its decision level (the number of propagations
//! on the current path of the search, each started by a decision) and its reason: the decision,
//! a clause of the problem or a learned clause that became unit, another value of its
//! distribution set to true, or the last value left in its distribution. Each reason is a clause
//! whose other literals are false: $\neg v \vee \neg u$ for a value $u$ excluded by a value $v$
//! of its distribution, and the disjunction of the values of the distribution for its last value.
//!
//! At a conflict, the clause whose literals are all false is resolved with the reasons of its
//! literals of the current level, from the last assigned, until a single literal of the current
//! level is left: the first unique implication point (Marques-Silva and Sakallah, "GRASP: a search
//! algorithm for propositional satisfiability", IEEE Transactions on Computers, 1999; Zhang,
//! Madigan, Moskewicz and Malik, "Efficient conflict driven learning in a Boolean satisfiability
//! solver", ICCAD 2001). Each step is a resolution of implied clauses, so the learned clause is
//! implied by the problem, the exactly-one constraints of its distributions included. It is added
//! to the search state, watched on its literal of the current level and on one of the highest
//! level among the others.
//!
//! The search does not jump back: it explores every value of a distribution anyway. A learned
//! clause is asserting once the conflicting value is undone, so it is checked at the start of the
//! next propagation; a learned clause of a single literal is checked at the start of every
//! propagation. A learned clause forces only the literals of the component being explored: a
//! value of another component set to true would count in this one (Sang et al. ignore these
//! propagations too). Learning a clause never changes the count of the problem, but it can change
//! the count found for a component whose residual formula is unsatisfiable, which `crate::solver`
//! keeps out of the cache.

use search_trail::{ReversibleUsize, UsizeManager};

use crate::ac::circuit::Leaf;
use crate::components::{ComponentExtractor, ComponentIndex};
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;

use super::modelling::literal::Literal;

/// The propagation found a conflict: the current partial assignment has no model.
#[derive(Debug)]
pub(crate) struct Conflict;

/// Why a variable is assigned (see the module documentation)
#[derive(Debug, Clone, Copy)]
enum Reason {
    /// A decision of the search, or an assignment of the preprocessing
    Decision,
    /// The clause of the problem became unit
    Clause(ClauseIndex),
    /// The learned clause became unit
    Learned(usize),
    /// Another value of its distribution, this one, was set to true
    Excluded(VariableIndex),
    /// It is the last value left in its distribution
    LastValue,
}

/// The resolution of a conflict in progress (see `Propagator::learn`)
struct Analysis {
    /// The decision level of the conflict
    level: usize,
    /// The number of literals of the current level still to resolve
    current: usize,
    /// The literals of the other levels, kept in the learned clause
    kept: Vec<Literal>,
    /// The variables met, marked in `Learning::seen`
    met: Vec<VariableIndex>,
}

impl Analysis {
    /// Meets the literals `literals`, all false, but that of `except`
    fn meet<S: OrderedSemiring>(
        &mut self,
        literals: &[Literal],
        except: Option<VariableIndex>,
        learning: &mut Learning,
        state: &SearchState<S>,
    ) {
        for literal in literals {
            let v = literal.to_variable();
            if Some(v) == except || learning.seen[v.0] {
                continue;
            }
            debug_assert_eq!(Some(false), state.literal_value(*literal));
            learning.seen[v.0] = true;
            self.met.push(v);
            if learning.levels[v.0] == self.level {
                self.current += 1;
            } else {
                self.kept.push(*literal);
            }
        }
    }
}

/// What clause learning keeps for each assignment
struct Learning {
    /// The reason of each variable's assignment
    reasons: Vec<Reason>,
    /// The decision level of each variable's assignment
    levels: Vec<usize>,
    /// The decision level of the current propagation
    level: ReversibleUsize,
    /// The variables met during the analysis of a conflict
    seen: Vec<bool>,
    /// The learned clauses of a single literal, checked at every propagation
    units: Vec<usize>,
    /// The clause learned at the last conflict, checked at the next propagation
    recent: Option<usize>,
}

pub(crate) type PropagationResult = Result<(), Conflict>;

pub(crate) struct Propagator<S> {
    propagation_stack: Vec<(VariableIndex, bool, Reason)>,
    unconstrained_clauses: Vec<ClauseIndex>,
    clause_flags: Vec<ClauseFlags>,
    assignments: Vec<Literal>,
    base_assignments: ReversibleUsize,
    unconstrained_distributions: Vec<DistributionIndex>,
    /// The mass of the last propagation (the $\otimes$ of the labels of the values it set to true
    /// and of the remaining masses of the distributions it left in no clause), rounded down and up
    propagation_prob: (S, S),
    /// The state of clause learning, if it is enabled
    learning: Option<Learning>,
}

impl<S: OrderedSemiring> Propagator<S> {
    pub(crate) fn new(state: &mut SearchState<S>) -> Self {
        Self {
            propagation_stack: vec![],
            unconstrained_clauses: vec![],
            clause_flags: vec![],
            assignments: vec![],
            base_assignments: state.trail_mut().manage_usize(0),
            unconstrained_distributions: vec![],
            propagation_prob: (S::zero(), S::zero()),
            learning: None,
        }
    }

    /// Learns a clause at each conflict, for a problem of `number_variables` variables
    pub(crate) fn enable_learning(&mut self, state: &mut SearchState<S>, number_variables: usize) {
        self.learning = Some(Learning {
            reasons: vec![Reason::Decision; number_variables],
            levels: vec![0; number_variables],
            level: state.trail_mut().manage_usize(0),
            seen: vec![false; number_variables],
            units: vec![],
            recent: None,
        });
    }

    /// Sets the number of clauses for the f-reachable and t-reachable vectors
    pub(crate) fn init(&mut self, number_clauses: usize) {
        self.clause_flags.resize(number_clauses, ClauseFlags::new());
    }

    /// Adds a variable to be propagated with the given value
    pub(crate) fn add_to_propagation_stack(&mut self, variable: VariableIndex, value: bool) {
        self.propagation_stack
            .push((variable, value, Reason::Decision));
    }

    /// Propagates a variable to the given value. The component of the variable is also given to be able to use the {f-t}-reachability.
    pub(crate) fn propagate_variable(
        &mut self,
        variable: VariableIndex,
        value: bool,
        g: &Problem,
        state: &mut SearchState<S>,
        component: ComponentIndex,
        extractor: &mut ComponentExtractor<S>,
    ) -> PropagationResult {
        // The learned clauses that may force a literal, below the decision so that it comes first
        if let Some(learning) = &mut self.learning {
            let recent = learning.recent.take();
            for clause in learning.units.iter().copied().chain(recent) {
                if let Some(literal) = state.learned_unit(clause)
                    && extractor.contains(g, component, literal.to_variable())
                {
                    self.propagation_stack.push((
                        literal.to_variable(),
                        literal.is_positive(),
                        Reason::Learned(clause),
                    ));
                }
            }
        }
        self.add_to_propagation_stack(variable, value);
        self.propagate(g, state, component, extractor)
    }

    /// Adds a clause to be processed as unconstrained
    pub(crate) fn add_unconstrained_clause(
        &mut self,
        clause: ClauseIndex,
        state: &mut SearchState<S>,
    ) {
        if state.is_active(clause) {
            state.deactivate(clause);
            debug_assert!(!self.unconstrained_clauses.contains(&clause));
            self.unconstrained_clauses.push(clause);
        }
    }

    /// The mass of the last propagation, rounded down and up
    pub(crate) fn get_propagation_prob(&self) -> (S, S) {
        self.propagation_prob.clone()
    }

    /// Returns an iterator over the assignments made during the last propagation
    pub(crate) fn assignments_iter(
        &self,
        state: &SearchState<S>,
    ) -> impl Iterator<Item = Literal> + '_ {
        let start = state.trail().get_usize(self.base_assignments);
        self.assignments.iter().skip(start).copied()
    }

    /// The leaves of the circuit that the last propagation gives (see `crate::solver`): the values
    /// it set to true, and the remaining values of each distribution it left in no clause. A value
    /// of label $\bar 1$ is kept too, and so is the sum of the values of a distribution of mass
    /// $\bar 1$: the circuit may be evaluated for other labels, and has a leaf of every
    /// distribution in every model (see the documentation of `ac`).
    pub(crate) fn leaves(
        &self,
        g: &Problem,
        state: &SearchState<S>,
    ) -> (Vec<Leaf>, Vec<Vec<Leaf>>) {
        let forced = self
            .assignments_iter(state)
            .filter(|l| l.is_positive() && g[l.to_variable()].is_probabilitic())
            .map(|l| Leaf::of(g, l.to_variable()))
            .collect();
        let free = self
            .unconstrained_distributions_iter()
            .map(|d| {
                g[d].iter_variables()
                    .filter(|v| !state.is_fixed(*v))
                    .map(|v| Leaf::of(g, v))
                    .collect()
            })
            .collect();
        (forced, free)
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
    /// label is already in the propagated mass.
    fn propagate_unconstrained_distribution(
        &mut self,
        g: &Problem,
        distribution: DistributionIndex,
        state: &SearchState<S>,
    ) {
        if !g[distribution]
            .iter_variables()
            .any(|v| state.value(v) == Some(true))
        {
            self.unconstrained_distributions.push(distribution);
            let (down, up) = &self.propagation_prob;
            self.propagation_prob = (
                down.mul_down(state.remaining_down(distribution)),
                up.mul_up(state.remaining_up(distribution)),
            );
        }
    }

    /// Propagates all the unconstrained clauses in the unconstrained clauses stack. It actually updates the sparse-sets of
    /// parents/children in the problem and, if necessary, computes the unconstrained probability of the distributions.
    /// It returns the overall unconstrained probability of the component after the whole propagation.
    pub(crate) fn propagate_unconstrained_clauses(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
    ) {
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

    pub(crate) fn restore(&mut self, state: &SearchState<S>) {
        let limit = state.trail().get_usize(self.base_assignments);
        self.assignments.truncate(limit);
    }

    /// Propagates all variables in the propagation stack. The component of being currently solved is also passed as parameter to allow the computation of
    /// the {f-t}-reachability.
    pub(crate) fn propagate(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component: ComponentIndex,
        extractor: &mut ComponentExtractor<S>,
    ) -> PropagationResult {
        debug_assert!(self.unconstrained_clauses.is_empty());
        state
            .trail_mut()
            .set_usize(self.base_assignments, self.assignments.len());
        self.unconstrained_distributions.clear();
        self.propagation_prob = (S::one(), S::one());
        let level = self.learning.as_ref().map(|learning| {
            let level = state.trail().get_usize(learning.level) + 1;
            state.trail_mut().set_usize(learning.level, level);
            level
        });
        while let Some((variable, value, reason)) = self.propagation_stack.pop() {
            if let Some(v) = state.value(variable) {
                if v == value {
                    continue;
                }
                if self.learning.is_some() {
                    let conflict = self.reason_clause(g, state, variable, value, reason);
                    self.learn(g, state, conflict);
                }
                self.clear();
                return PropagationResult::Err(Conflict);
            }
            self.assignments
                .push(Literal::from_variable(variable, value));
            state.set_variable(g, variable, value);
            if let (Some(learning), Some(level)) = (&mut self.learning, level) {
                learning.reasons[variable.0] = reason;
                learning.levels[variable.0] = level;
            }

            // Every clause that loses a literal is modified, watched or not: a cache key holds
            // the modified clauses, and two sub-problems must not share one
            state.set_modified_occurrences(variable);
            if value {
                state.deactivate_occurrences(variable, true, &mut self.unconstrained_clauses);
            } else {
                state.deactivate_occurrences(variable, false, &mut self.unconstrained_clauses);
                state.set_head_f_reachable_of_positive_occurrences(variable);
            }

            for i in (0..state.number_watchers(variable)).rev() {
                let clause = state.watched_clause(variable, i);
                if state.is_active(clause) {
                    state.notify_variable_value(g, clause, variable, i);
                    if state.is_unit(g, clause) {
                        let l = state.unit_literal(g, clause);
                        self.propagation_stack.push((
                            l.to_variable(),
                            l.is_positive(),
                            Reason::Clause(clause),
                        ));
                    }
                }
            }
            if self.learning.is_some() {
                // A literal of another component is not propagated: its label would count in
                // this one (Sang et al., section 5)
                let stack = &mut self.propagation_stack;
                let propagated = state.propagate_learned(variable, |l, clause| {
                    if extractor.contains(g, component, l.to_variable()) {
                        stack.push((l.to_variable(), l.is_positive(), Reason::Learned(clause)));
                    }
                });
                if let Err(clause) = propagated {
                    let conflict = state.learned_literals(clause).to_vec();
                    self.learn(g, state, conflict);
                    self.clear();
                    return PropagationResult::Err(Conflict);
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
                    let (down, up) = &self.propagation_prob;
                    self.propagation_prob = (
                        down.mul_down(state.label_down(variable)),
                        up.mul_up(state.label_up(variable)),
                    );
                    for v in g[distribution]
                        .iter_variables()
                        .filter(|va| !state.is_fixed(*va) && *va != variable)
                    {
                        self.propagation_stack
                            .push((v, false, Reason::Excluded(variable)));
                    }
                } else if state.size(distribution) == 1
                    && let Some(v) = g[distribution]
                        .iter_variables()
                        .find(|v| !state.is_fixed(*v))
                {
                    self.propagation_stack.push((v, true, Reason::LastValue));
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

    /// The clause of `reason`, which forces `variable` to `value`: the literal of `variable` and
    /// literals that are false (see the module documentation)
    fn reason_clause(
        &self,
        g: &Problem,
        state: &SearchState<S>,
        variable: VariableIndex,
        value: bool,
        reason: Reason,
    ) -> Vec<Literal> {
        match reason {
            Reason::Decision => vec![Literal::from_variable(variable, value)],
            Reason::Clause(clause) => g[clause].literals().to_vec(),
            Reason::Learned(clause) => state.learned_literals(clause).to_vec(),
            Reason::Excluded(other) => vec![
                Literal::from_variable(other, false),
                Literal::from_variable(variable, false),
            ],
            Reason::LastValue => g[g[variable].distribution().unwrap()]
                .iter_variables()
                .map(|v| Literal::from_variable(v, true))
                .collect(),
        }
    }

    /// Learns the clause of the first unique implication point of the conflict `conflict`, a
    /// clause whose literals are all false, and adds it to `state` (see the module
    /// documentation). Nothing is learned if no literal of the conflict is of the current level.
    fn learn(&mut self, g: &Problem, state: &mut SearchState<S>, conflict: Vec<Literal>) {
        let level = state
            .trail()
            .get_usize(self.learning.as_ref().unwrap().level);
        let mut analysis = Analysis {
            level,
            current: 0,
            kept: vec![],
            met: vec![],
        };
        analysis.meet(&conflict, None, self.learning.as_mut().unwrap(), state);
        let mut uip = None;
        if analysis.current > 0 {
            for literal in self.assignments.iter().rev() {
                let v = literal.to_variable();
                let learning = self.learning.as_ref().unwrap();
                if !learning.seen[v.0] || learning.levels[v.0] != level {
                    continue;
                }
                analysis.current -= 1;
                if analysis.current == 0 {
                    uip = Some(*literal);
                    break;
                }
                let reason = learning.reasons[v.0];
                let antecedents = self.reason_clause(g, state, v, literal.is_positive(), reason);
                analysis.meet(
                    &antecedents,
                    Some(v),
                    self.learning.as_mut().unwrap(),
                    state,
                );
            }
        }
        let learning = self.learning.as_mut().unwrap();
        for v in analysis.met {
            learning.seen[v.0] = false;
        }
        let Some(uip) = uip else {
            return;
        };
        let kept = analysis.kept;
        // The literal of the unique implication point, false, then the others; the second watch
        // is the literal of the highest level among them
        let mut literals = vec![Literal::from_variable(
            uip.to_variable(),
            !uip.is_positive(),
        )];
        literals.extend(kept);
        let second = (1..literals.len())
            .max_by_key(|p| learning.levels[literals[*p].to_variable().0])
            .unwrap_or(0);
        let clause = state.add_learned(literals, [0, second]);
        if second == 0 {
            learning.units.push(clause);
        } else {
            learning.recent = Some(clause);
        }
    }

    /// Sets the clause to be t-reachable and recursively sets its children to be t-reachable. Notice
    /// that we will never sets a clause that is not in the current components. Since the current components
    /// contains all the constrained clauses reachable from the current clause, it contains all the children of the
    /// clause. Since we juste unit-propagated the components, we only have to check for unconstrained clause to avoid unncessary
    /// computations.
    fn set_t_reachability(&mut self, state: &SearchState<S>, clause: ClauseIndex) {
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
    fn set_f_reachability(&mut self, state: &SearchState<S>, clause: ClauseIndex) {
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
        state: &mut SearchState<S>,
        component: ComponentIndex,
        extractor: &ComponentExtractor<S>,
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
    use crate::modelling::problem::examples::labels;
    use search_trail::SaveAndRestore;

    /// A = {1: 0.2, 2: 0.3, 3: 0.5}, B = {4: 0.6, 5: 0.4}, and the clauses 6 <- 1, not 6, and the
    /// fact 4. The variable `v` is the index `v - 1`.
    fn problem() -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(3).unwrap();
        builder.add_distribution(2).unwrap();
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
        let labels = labels(&problem, &[vec![0.2, 0.3, 0.5], vec![0.6, 0.4]]);
        let mut state = SearchState::new(&problem, &labels);
        let mut propagator = Propagator::new(&mut state);
        let mut extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        propagator.init(problem.number_clauses());
        propagator.add_to_propagation_stack(VariableIndex(5), false);
        propagator.add_to_propagation_stack(VariableIndex(3), true);
        let result = propagator.propagate(&problem, &mut state, ComponentIndex(0), &mut extractor);
        assert!(result.is_ok());
        assert_eq!(Some(false), state.value(VariableIndex(0)));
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

    /// A = {1, 2}, B = {3, 4}, C = {5, 6}, the deterministic 7 and 8, and the clauses 7 <- 1,
    /// 8 <- 1 and not (7 and 8 and 3): 1 and 3 together have no model. The variable `v` is the
    /// index `v - 1`.
    fn conflicting() -> (
        Problem,
        crate::modelling::labels::Labels<crate::semiring::LogProbability>,
    ) {
        let mut builder = ProblemBuilder::new();
        for _ in 0..3 {
            builder.add_distribution(2).unwrap();
        }
        for clause in [vec![7, -1], vec![8, -1], vec![-7, -8, -3]] {
            builder.add_clause(clause).unwrap();
        }
        let problem = builder.build();
        let labels = labels(&problem, &[vec![0.5, 0.5], vec![0.5, 0.5], vec![0.5, 0.5]]);
        (problem, labels)
    }

    #[test]
    fn a_conflict_learns_the_first_unique_implication_point_and_the_clause_propagates_later() {
        let (problem, labels) = conflicting();
        let mut state = SearchState::new(&problem, &labels);
        let mut propagator = Propagator::new(&mut state);
        propagator.init(problem.number_clauses());
        propagator.enable_learning(&mut state, problem.number_variables());
        let mut extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        let v = |i: usize| VariableIndex(i - 1);
        let mut decide = |state: &mut SearchState<_>, propagator: &mut Propagator<_>, i| {
            state.save_state();
            propagator.propagate_variable(
                v(i),
                true,
                &problem,
                state,
                ComponentIndex(0),
                &mut extractor,
            )
        };
        // Level 1: 3. Level 2: 1, which sets 7 and 8, and falsifies not (7 and 8 and 3). The
        // decision 1 is the unique implication point, and 3 the literal of level 1.
        assert!(decide(&mut state, &mut propagator, 3).is_ok());
        assert!(decide(&mut state, &mut propagator, 1).is_err());
        assert_eq!(1, state.number_learned());
        let mut learned = state.learned_literals(0).to_vec();
        learned.sort_by_key(|l| l.to_variable());
        assert_eq!(
            vec![
                Literal::from_variable(v(1), false),
                Literal::from_variable(v(3), false)
            ],
            learned
        );
        // Back at level 1, with 3 true, the next propagation (the decision 5) starts with the
        // learned clause, which forces 1 to false, and so 2, the last value of A, to true
        propagator.restore(&state);
        state.restore_state();
        assert!(decide(&mut state, &mut propagator, 5).is_ok());
        assert_eq!(Some(false), state.value(v(1)));
        assert_eq!(Some(true), state.value(v(2)));
        // Without learning, the same propagation leaves A alone
        let mut state = SearchState::new(&problem, &labels);
        let mut propagator = Propagator::new(&mut state);
        propagator.init(problem.number_clauses());
        let mut extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(Caching::Hybrid), &mut state);
        for i in [3, 5] {
            state.save_state();
            let result = propagator.propagate_variable(
                v(i),
                true,
                &problem,
                &mut state,
                ComponentIndex(0),
                &mut extractor,
            );
            assert!(result.is_ok());
        }
        assert_eq!(None, state.value(v(1)));
        assert_eq!(0, state.number_learned());
    }
}
