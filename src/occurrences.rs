//! The active occurrences of the variables: for each variable and polarity, the active clauses in
//! which it appears with that polarity, as a reversible list.
//!
//! Every list is a reversible sparse set (see `crate::sparse_set`): its active clauses come first,
//! and a deactivated clause is swapped behind them, so that restoring the trail, which restores the
//! sizes, puts it back. The position of each clause in each of its lists is kept by literal, which
//! makes the removal of a clause from all its lists $O(\ell)$, for $\ell$ literals, without a hash
//! map: the entry of a list holds its clause and the literal, so that the position of the entry
//! moved by a swap is updated too.
//!
//! A literal written twice in a clause is one occurrence: only its first copy has an entry.

use crate::modelling::index::{ClauseIndex, VariableIndex};
use crate::modelling::problem::Problem;
use search_trail::{ReversibleUsize, StateManager, UsizeManager};

/// The position of a repeated literal, which has no entry
const REPEATED: u32 = u32::MAX;

pub(crate) struct Occurrences {
    /// The entries of all the lists, one list after the other: a clause, and the literal of the
    /// clause (its index in `positions`) that the entry stands for
    entries: Vec<(ClauseIndex, u32)>,
    /// The first entry of each list, and the end of the entries last. The list of variable $v$
    /// and polarity $p$ is the list $2 v + p$.
    starts: Vec<usize>,
    /// The number of active clauses of each list
    sizes: Vec<ReversibleUsize>,
    /// For each literal of each clause, the clauses one after the other, the position of its
    /// entry; `REPEATED` for the second copy of a literal
    positions: Vec<u32>,
    /// The index in `positions` of the first literal of each clause
    clause_starts: Vec<usize>,
}

/// The list of the occurrences of `variable` with the polarity `positive`
fn list(variable: VariableIndex, positive: bool) -> usize {
    2 * variable.0 + usize::from(positive)
}

impl Occurrences {
    /// The occurrences of the variables of `problem`, all active, in the order of the problem
    pub(crate) fn new(problem: &Problem, trail: &mut StateManager) -> Self {
        let mut clause_starts = Vec::with_capacity(problem.number_clauses());
        let mut number_literals = 0;
        for clause in problem.clauses_iter() {
            clause_starts.push(number_literals);
            number_literals += problem[clause].literals().len();
        }
        let mut positions = vec![REPEATED; number_literals];
        let mut entries = Vec::with_capacity(number_literals);
        let mut starts = Vec::with_capacity(2 * problem.number_variables() + 1);
        let mut sizes = Vec::with_capacity(2 * problem.number_variables());
        for variable in problem.variables_iter() {
            for positive in [false, true] {
                debug_assert_eq!(list(variable, positive), starts.len());
                starts.push(entries.len());
                let clauses = if positive {
                    problem[variable].clauses_positive()
                } else {
                    problem[variable].clauses_negative()
                };
                for clause in clauses.iter().copied() {
                    let literal = problem[clause]
                        .iter()
                        .position(|l| l.to_variable() == variable && l.is_positive() == positive)
                        .unwrap();
                    let slot = clause_starts[clause.0] + literal;
                    positions[slot] = entries.len() as u32;
                    entries.push((clause, slot as u32));
                }
                sizes.push(trail.manage_usize(clauses.len()));
            }
        }
        starts.push(entries.len());
        Self {
            entries,
            starts,
            sizes,
            positions,
            clause_starts,
        }
    }

    /// The positions in `entries` of the active clauses of the list of `variable` and `positive`
    fn range(
        &self,
        trail: &StateManager,
        variable: VariableIndex,
        positive: bool,
    ) -> std::ops::Range<usize> {
        let l = list(variable, positive);
        self.starts[l]..self.starts[l] + trail.get_usize(self.sizes[l])
    }

    /// The active clauses in which `variable` appears with the polarity `positive`
    pub(crate) fn iter<'a>(
        &'a self,
        trail: &StateManager,
        variable: VariableIndex,
        positive: bool,
    ) -> impl Iterator<Item = ClauseIndex> + 'a {
        self.entries[self.range(trail, variable, positive)]
            .iter()
            .map(|(clause, _)| *clause)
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
        let range = self.range(trail, variable, positive);
        debug_assert!(i < range.len());
        self.entries[range.start + i].0
    }

    /// The number of active clauses in which `variable` appears with the polarity `positive`
    pub(crate) fn len(
        &self,
        trail: &StateManager,
        variable: VariableIndex,
        positive: bool,
    ) -> usize {
        trail.get_usize(self.sizes[list(variable, positive)])
    }

    /// Removes the active `clause` from the lists of its literals, until the trail is restored
    pub(crate) fn remove(
        &mut self,
        trail: &mut StateManager,
        problem: &Problem,
        clause: ClauseIndex,
    ) {
        let first = self.clause_starts[clause.0];
        for (i, literal) in problem[clause].iter().enumerate() {
            let slot = first + i;
            let position = self.positions[slot];
            if position == REPEATED {
                continue;
            }
            let position = position as usize;
            let l = list(literal.to_variable(), literal.is_positive());
            let size = trail.get_usize(self.sizes[l]);
            let last = self.starts[l] + size - 1;
            debug_assert!(self.starts[l] <= position && position <= last);
            if position != last {
                self.entries.swap(position, last);
                self.positions[self.entries[position].1 as usize] = position as u32;
                self.positions[slot] = last as u32;
            }
            trail.set_usize(self.sizes[l], size - 1);
        }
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
        occurrences.remove(&mut trail, &problem, ClauseIndex(0));
        assert_eq!(vec![2], clauses(occurrences.iter(&trail, V5, true)));
        assert_eq!(0, occurrences.len(&trail, VariableIndex(0), false));
        trail.save_state();
        // C2 is now first: its position was updated by the swap
        occurrences.remove(&mut trail, &problem, ClauseIndex(2));
        assert_eq!(0, occurrences.len(&trail, V5, true));
        trail.restore_state();
        assert_eq!(vec![2], clauses(occurrences.iter(&trail, V5, true)));
        trail.restore_state();
        assert_eq!(vec![2, 0], clauses(occurrences.iter(&trail, V5, true)));
        // The positions are those of the new order: C0 can be removed again
        trail.save_state();
        occurrences.remove(&mut trail, &problem, ClauseIndex(0));
        assert_eq!(vec![2], clauses(occurrences.iter(&trail, V5, true)));
        occurrences.remove(&mut trail, &problem, ClauseIndex(2));
        occurrences.remove(&mut trail, &problem, ClauseIndex(1));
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
        occurrences.remove(&mut trail, &problem, ClauseIndex(4));
        assert_eq!(vec![1], clauses(occurrences.iter(&trail, V5, false)));
    }
}
