//! The active occurrences of the variables: for each variable and polarity, the active clauses in
//! which it appears with that polarity, as reversible incidence lists (`crate::incidence`). A
//! deactivated clause leaves all its lists at once, in $O(\ell)$ for $\ell$ literals.
//!
//! A literal written twice in a clause is one occurrence.

use crate::incidence::Incidence;
use crate::modelling::index::{ClauseIndex, VariableIndex};
use crate::modelling::problem::Problem;
use search_trail::StateManager;

pub(crate) struct Occurrences(Incidence);

/// The list of the occurrences of `variable` with the polarity `positive`
fn list(variable: VariableIndex, positive: bool) -> usize {
    2 * variable.0 + usize::from(positive)
}

impl Occurrences {
    /// The occurrences of the variables of `problem`, all active, in the order of the problem
    pub(crate) fn new(problem: &Problem, trail: &mut StateManager) -> Self {
        Self(Incidence::new(
            2 * problem.number_variables(),
            problem.number_clauses(),
            |clause| {
                problem[clause]
                    .iter()
                    .map(|l| list(l.to_variable(), l.is_positive()))
            },
            trail,
        ))
    }

    /// The active clauses in which `variable` appears with the polarity `positive`
    pub(crate) fn iter<'a>(
        &'a self,
        trail: &StateManager,
        variable: VariableIndex,
        positive: bool,
    ) -> impl Iterator<Item = ClauseIndex> + 'a {
        self.0.iter(trail, list(variable, positive))
    }

    /// The `i`-th active clause in which `variable` appears with the polarity `positive`, for `i`
    /// below `len`
    pub(crate) fn get(
        &self,
        trail: &StateManager,
        variable: VariableIndex,
        positive: bool,
        i: usize,
    ) -> ClauseIndex {
        self.0.get(trail, list(variable, positive), i)
    }

    /// The number of active clauses in which `variable` appears with the polarity `positive`
    pub(crate) fn len(
        &self,
        trail: &StateManager,
        variable: VariableIndex,
        positive: bool,
    ) -> usize {
        self.0.len(trail, list(variable, positive))
    }

    /// Removes the active `clause` from the lists of its literals, until the trail is restored
    pub(crate) fn remove(&mut self, trail: &mut StateManager, clause: ClauseIndex) {
        self.0.remove(trail, clause);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{two_paths, two_paths_with};
    use search_trail::SaveAndRestore;

    // `two_paths`: C0 = 5 <- 1, C1 = 6 <- 5, 3, C2 = 5 <- 2, 4, C3 = not 6, variables 1..6 of the
    // input at 0..5
    const V5: VariableIndex = VariableIndex(4);

    fn clauses(iter: impl Iterator<Item = ClauseIndex>) -> Vec<usize> {
        iter.map(|c| c.0).collect()
    }

    #[test]
    fn the_lists_start_with_every_clause_in_the_order_of_the_problem() {
        let problem = two_paths();
        let mut trail = StateManager::default();
        let occurrences = Occurrences::new(&problem, &mut trail);
        assert_eq!(vec![0, 2], clauses(occurrences.iter(&trail, V5, true)));
        assert_eq!(vec![1], clauses(occurrences.iter(&trail, V5, false)));
        assert_eq!(2, occurrences.len(&trail, V5, true));
        assert_eq!(ClauseIndex(2), occurrences.get(&trail, V5, true, 1));
    }

    #[test]
    fn a_removed_clause_leaves_all_its_lists_until_the_trail_is_restored() {
        let problem = two_paths();
        let mut trail = StateManager::default();
        let mut occurrences = Occurrences::new(&problem, &mut trail);
        trail.save_state();
        // C0 is swapped behind C2 in the list of 5, and leaves the list of not 1
        occurrences.remove(&mut trail, ClauseIndex(0));
        assert_eq!(vec![2], clauses(occurrences.iter(&trail, V5, true)));
        assert_eq!(0, occurrences.len(&trail, VariableIndex(0), false));
        trail.save_state();
        // C2 is now first: its position was updated by the swap
        occurrences.remove(&mut trail, ClauseIndex(2));
        assert_eq!(0, occurrences.len(&trail, V5, true));
        trail.restore_state();
        assert_eq!(vec![2], clauses(occurrences.iter(&trail, V5, true)));
        trail.restore_state();
        assert_eq!(vec![2, 0], clauses(occurrences.iter(&trail, V5, true)));
        // The positions are those of the new order: C0 can be removed again
        trail.save_state();
        occurrences.remove(&mut trail, ClauseIndex(0));
        assert_eq!(vec![2], clauses(occurrences.iter(&trail, V5, true)));
        occurrences.remove(&mut trail, ClauseIndex(2));
        occurrences.remove(&mut trail, ClauseIndex(1));
        assert_eq!(0, occurrences.len(&trail, V5, true));
        assert_eq!(0, occurrences.len(&trail, V5, false));
        trail.restore_state();
        assert_eq!(2, occurrences.len(&trail, V5, true));
        assert_eq!(1, occurrences.len(&trail, V5, false));
    }

    #[test]
    fn a_repeated_literal_is_one_occurrence() {
        // C4 = 6 <- 5, 5
        let problem = two_paths_with(&[vec![6, -5, -5]]);
        let mut trail = StateManager::default();
        let mut occurrences = Occurrences::new(&problem, &mut trail);
        assert_eq!(vec![1, 4], clauses(occurrences.iter(&trail, V5, false)));
        occurrences.remove(&mut trail, ClauseIndex(4));
        assert_eq!(vec![1], clauses(occurrences.iter(&trail, V5, false)));
    }
}
