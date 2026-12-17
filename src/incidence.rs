//! Reversible incidence lists: lists of clauses, in which each clause appears in a few lists, and
//! from which clauses are removed during the search and put back by the trail. The active
//! occurrences of the variables (`crate::occurrences`) and the clauses that still constrain each
//! distribution (`crate::search_state`) are such lists.
//!
//! Every list is a reversible sparse set: its clauses come first, and a removed clause is swapped
//! behind them, so that restoring the trail, which restores the sizes, puts it back (the
//! representation of domains in constraint solvers: Briggs and Torczon, "An Efficient
//! Representation for Sparse Sets", ACM LOPLAS 1993). The position of each clause in each of its
//! lists is kept by membership, the lists of a clause one after the other, which makes the
//! removal of a clause $O(1)$ per list without a hash map: the entry of a list holds its clause and
//! the membership, so that the position of the entry moved by a swap is updated too. Only the sizes
//! are on the trail, one value per list.

use crate::modelling::index::ClauseIndex;
use search_trail::{ReversibleUsize, StateManager, UsizeManager};

pub(crate) struct Incidence {
    /// The entries of all the lists, one list after the other: a clause, and the membership (its
    /// index in `lists` and `positions`) that the entry stands for
    entries: Vec<(ClauseIndex, u32)>,
    /// The first entry of each list, and the end of the entries last
    starts: Vec<usize>,
    /// The number of clauses of each list
    sizes: Vec<ReversibleUsize>,
    /// For each membership, the clauses one after the other, its list
    lists: Vec<u32>,
    /// For each membership, the position of its entry
    positions: Vec<u32>,
    /// The first membership of each clause, and the end of the memberships last
    clause_starts: Vec<usize>,
}

impl Incidence {
    /// The `number_lists` lists in which each of the `number_clauses` clauses `c` appears as
    /// `lists_of(c)` says (a list given twice is one membership), all clauses present. A list
    /// holds its clauses in increasing index.
    pub(crate) fn new<I: Iterator<Item = usize>>(
        number_lists: usize,
        number_clauses: usize,
        lists_of: impl Fn(ClauseIndex) -> I,
        trail: &mut StateManager,
    ) -> Self {
        let mut lists = vec![];
        let mut clause_starts = Vec::with_capacity(number_clauses + 1);
        let mut counts = vec![0usize; number_lists];
        for clause in (0..number_clauses).map(ClauseIndex) {
            let start = lists.len();
            clause_starts.push(start);
            for list in lists_of(clause) {
                let list = list as u32;
                if !lists[start..].contains(&list) {
                    lists.push(list);
                    counts[list as usize] += 1;
                }
            }
        }
        clause_starts.push(lists.len());
        assert!(lists.len() < u32::MAX as usize, "too many memberships");
        let mut starts = Vec::with_capacity(number_lists + 1);
        let mut end = 0;
        for count in counts.iter() {
            starts.push(end);
            end += count;
        }
        starts.push(end);
        // Filled clause after clause, so every list is in increasing clause index
        let mut next = starts[..number_lists].to_vec();
        let mut entries = vec![(ClauseIndex(0), 0u32); lists.len()];
        let mut positions = vec![0u32; lists.len()];
        for clause in 0..number_clauses {
            for membership in clause_starts[clause]..clause_starts[clause + 1] {
                let list = lists[membership] as usize;
                entries[next[list]] = (ClauseIndex(clause), membership as u32);
                positions[membership] = next[list] as u32;
                next[list] += 1;
            }
        }
        let sizes = counts.iter().map(|c| trail.manage_usize(*c)).collect();
        Self {
            entries,
            starts,
            sizes,
            lists,
            positions,
            clause_starts,
        }
    }

    /// The positions in `entries` of the clauses of `list`
    fn range(&self, trail: &StateManager, list: usize) -> std::ops::Range<usize> {
        self.starts[list]..self.starts[list] + trail.get_usize(self.sizes[list])
    }

    /// The clauses of `list`
    pub(crate) fn iter<'a>(
        &'a self,
        trail: &StateManager,
        list: usize,
    ) -> impl Iterator<Item = ClauseIndex> + 'a {
        self.entries[self.range(trail, list)]
            .iter()
            .map(|(clause, _)| *clause)
    }

    /// The `i`-th clause of `list`, for `i` below `len`
    pub(crate) fn get(&self, trail: &StateManager, list: usize, i: usize) -> ClauseIndex {
        let range = self.range(trail, list);
        debug_assert!(i < range.len());
        self.entries[range.start + i].0
    }

    /// The number of clauses of `list`
    pub(crate) fn len(&self, trail: &StateManager, list: usize) -> usize {
        trail.get_usize(self.sizes[list])
    }

    /// Removes the membership `membership` from its list if it is still there, until the trail is
    /// restored
    fn remove_membership(&mut self, trail: &mut StateManager, membership: usize) {
        let list = self.lists[membership] as usize;
        let position = self.positions[membership] as usize;
        let size = trail.get_usize(self.sizes[list]);
        let last = self.starts[list] + size;
        if position >= last {
            return;
        }
        let last = last - 1;
        if position != last {
            self.entries.swap(position, last);
            self.positions[self.entries[position].1 as usize] = position as u32;
            self.positions[membership] = last as u32;
        }
        trail.set_usize(self.sizes[list], size - 1);
    }

    /// Removes `clause` from all its lists, until the trail is restored
    pub(crate) fn remove(&mut self, trail: &mut StateManager, clause: ClauseIndex) {
        for membership in self.clause_starts[clause.0]..self.clause_starts[clause.0 + 1] {
            self.remove_membership(trail, membership);
        }
    }

    /// Removes `clause` from `list` if it is there, until the trail is restored
    pub(crate) fn remove_from(
        &mut self,
        trail: &mut StateManager,
        list: usize,
        clause: ClauseIndex,
    ) {
        let memberships = self.clause_starts[clause.0]..self.clause_starts[clause.0 + 1];
        if let Some(membership) = memberships
            .into_iter()
            .find(|m| self.lists[*m] as usize == list)
        {
            self.remove_membership(trail, membership);
        }
    }

    /// Removes all the clauses of `list`, until the trail is restored
    pub(crate) fn clear(&mut self, trail: &mut StateManager, list: usize) {
        trail.set_usize(self.sizes[list], 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use search_trail::SaveAndRestore;

    /// Three lists; clause 0 in lists 0 and 2, clause 1 in 0 and 1 (given twice), clause 2 in 0
    fn incidence(trail: &mut StateManager) -> Incidence {
        let lists: [&[usize]; 3] = [&[0, 2], &[1, 0, 1], &[0]];
        Incidence::new(3, 3, |c| lists[c.0].iter().copied(), trail)
    }

    fn clauses(iter: impl Iterator<Item = ClauseIndex>) -> Vec<usize> {
        iter.map(|c| c.0).collect()
    }

    #[test]
    fn the_lists_start_with_their_clauses_in_increasing_index() {
        let mut trail = StateManager::default();
        let incidence = incidence(&mut trail);
        assert_eq!(vec![0, 1, 2], clauses(incidence.iter(&trail, 0)));
        // A list given twice is one membership
        assert_eq!(vec![1], clauses(incidence.iter(&trail, 1)));
        assert_eq!(vec![0], clauses(incidence.iter(&trail, 2)));
        assert_eq!(ClauseIndex(2), incidence.get(&trail, 0, 2));
        assert_eq!(1, incidence.len(&trail, 1));
    }

    #[test]
    fn a_removed_clause_leaves_its_lists_until_the_trail_is_restored() {
        let mut trail = StateManager::default();
        let mut incidence = incidence(&mut trail);
        trail.save_state();
        // Clause 0 is swapped behind clause 2 in list 0, and leaves list 2
        incidence.remove(&mut trail, ClauseIndex(0));
        assert_eq!(vec![2, 1], clauses(incidence.iter(&trail, 0)));
        assert_eq!(0, incidence.len(&trail, 2));
        trail.save_state();
        // Clause 2 moved: its position was updated by the swap
        incidence.remove(&mut trail, ClauseIndex(2));
        assert_eq!(vec![1], clauses(incidence.iter(&trail, 0)));
        // The restored clauses keep the order of the swaps
        trail.restore_state();
        assert_eq!(vec![1, 2], clauses(incidence.iter(&trail, 0)));
        trail.restore_state();
        assert_eq!(vec![1, 2, 0], clauses(incidence.iter(&trail, 0)));
        assert_eq!(vec![0], clauses(incidence.iter(&trail, 2)));
        // The positions are those of the new order
        incidence.remove(&mut trail, ClauseIndex(1));
        assert_eq!(vec![0, 2], clauses(incidence.iter(&trail, 0)));
        assert_eq!(0, incidence.len(&trail, 1));
    }

    #[test]
    fn a_clause_is_removed_from_one_list_once_and_not_after_the_list_is_cleared() {
        let mut trail = StateManager::default();
        let mut incidence = incidence(&mut trail);
        trail.save_state();
        incidence.remove_from(&mut trail, 0, ClauseIndex(1));
        incidence.remove_from(&mut trail, 0, ClauseIndex(1));
        assert_eq!(vec![0, 2], clauses(incidence.iter(&trail, 0)));
        // Clause 1 is still in list 1
        assert_eq!(1, incidence.len(&trail, 1));
        // Clause 2 is in no list 1: nothing happens
        incidence.remove_from(&mut trail, 1, ClauseIndex(2));
        assert_eq!(1, incidence.len(&trail, 1));
        trail.save_state();
        incidence.clear(&mut trail, 0);
        incidence.remove_from(&mut trail, 0, ClauseIndex(0));
        incidence.remove(&mut trail, ClauseIndex(2));
        assert_eq!(0, incidence.len(&trail, 0));
        trail.restore_state();
        assert_eq!(vec![0, 2], clauses(incidence.iter(&trail, 0)));
        trail.restore_state();
        assert_eq!(3, incidence.len(&trail, 0));
    }
}
