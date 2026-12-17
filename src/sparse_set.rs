//! This module implements a reversible sparse-set for efficient domain iterations.
//! A sparse-set is a data structure composed of three elements:
//!     1. A plain vector, containing the elements of the set
//!     2. A map of index, mapping the elements to their index in the plain vector
//!     3. The current size of the sparse set
//!
//! For example, the representation of the set {30, 5, 12, 45} might be
//!     1. [30, 5, 12, 45]
//!     2. [30 -> 0, 5 -> 1, 12 -> 2, 45 -> 3]
//!     3. 4
//!
//! To remove an element from the set, it can be swapped at the end of the plain vector and
//! the size decremented. For example, if we remove 5 from the above set, we have the following
//! representation (using | as a delimiter for the size)
//!     1. [30, 45, 12, | 5]
//!     2. [30 -> 0, 5 -> 3, 12 -> 2, 45 -> 1]
//!     3. 3
//!
//! It can be seen that by doing so, the removal is in O(1) and iterating over the remaining elements
//! can be done in efficiently (not visiting removed elements).
//! To make it reversible, the size is stored as a RervsibleUsize from the search_trail crate.
//! If we have the set {30, 5, 12, 45} and we do the following operations (in that order):
//!     - state.save_state();
//!     - set.remove(5);
//!     - state.restore_state();
//!
//! Then the reversible sparse set is in the following state
//!     1. [30, 45, 12, 5]
//!     2. [30 -> 0, 5 -> 3, 12 -> 2, 45 -> 1]
//!     3. 4
//!     
//! In short, to reverse the set to its previous state, only reverting the size of the set is needed.
//! Hence this is a O(1) operation.

use rustc_hash::FxHashMap;
use search_trail::{ReversibleUsize, StateManager, UsizeManager};
use std::hash::Hash;

#[derive(Debug)]
/// Structure that implements a generic reversible sparse-set over elements of type T.
/// We require that the type T can be used as key in a hashmap for storing the indexes.
/// The set is created with all its elements (`from_distinct`); the search then removes elements
/// and restores them by restoring the trail.
pub(crate) struct SparseSet<T>
where
    T: Hash + Eq + Copy,
{
    /// Vectors containing the elements in the set
    plain: Vec<T>,
    /// Map each elements of the set to its index in the plain vector
    indexes: FxHashMap<T, usize>,
    /// Size of the set
    removed: ReversibleUsize,
}

#[allow(clippy::len_without_is_empty)]
impl<T> SparseSet<T>
where
    T: Hash + Eq + Copy,
{
    /// Creates a reversible sparse-set holding the given elements, in their order. The elements
    /// must be distinct.
    pub(crate) fn from_distinct(elements: &[T], state: &mut StateManager) -> Self {
        let mut indexes = FxHashMap::<T, usize>::default();
        indexes.reserve(elements.len());
        for (i, elem) in elements.iter().copied().enumerate() {
            indexes.insert(elem, i);
        }
        debug_assert_eq!(indexes.len(), elements.len());
        Self {
            plain: elements.to_vec(),
            indexes,
            removed: state.manage_usize(0),
        }
    }

    /// Removes element `elem` from the sparse-set
    pub(crate) fn remove(&mut self, elem: T, state: &mut StateManager) {
        let cur_idx = *self.indexes.get(&elem).unwrap();
        if cur_idx >= self.len(state) {
            return;
        }
        let last_idx = self.plain.len() - 1 - state.get_usize(self.removed);
        self.plain.swap(cur_idx, last_idx);
        self.indexes.insert(self.plain[cur_idx], cur_idx);
        self.indexes.insert(self.plain[last_idx], last_idx);
        state.increment_usize(self.removed);
    }

    pub(crate) fn remove_all(&self, state: &mut StateManager) {
        state.set_usize(self.removed, self.plain.len());
    }

    /// Iterates over the current elements of the sparse-set
    #[cfg(test)]
    pub(crate) fn iter(&self, state: &StateManager) -> impl Iterator<Item = T> + '_ {
        self.plain[0..self.len(state)].iter().copied()
    }

    /// Returns the current size of the sparse-set
    pub(crate) fn len(&self, state: &StateManager) -> usize {
        self.plain.len() - state.get_usize(self.removed)
    }
}

#[cfg(test)]
mod test_sparse_set {
    use crate::sparse_set::*;
    use search_trail::{SaveAndRestore, StateManager};

    fn check_map(set: &SparseSet<usize>, expected: Vec<(usize, usize)>) {
        assert_eq!(expected.len(), set.indexes.len());
        for (k, v) in expected {
            let in_map = set.indexes.get(&k);
            assert!(in_map.is_some());
            assert_eq!(v, *in_map.unwrap());
        }
    }

    #[test]
    pub(crate) fn an_empty_set() {
        let mut state = StateManager::default();
        let set = SparseSet::<usize>::from_distinct(&[], &mut state);
        assert!(set.plain.is_empty());
        assert_eq!(0, set.len(&state));
        check_map(&set, vec![]);
    }

    #[test]
    pub(crate) fn the_elements_keep_their_order() {
        let mut state = StateManager::default();
        let set = SparseSet::<usize>::from_distinct(&[10, 5, 43, 55], &mut state);
        assert_eq!(4, set.len(&state));
        assert_eq!(vec![10, 5, 43, 55], set.plain);
        assert_eq!(
            vec![10, 5, 43, 55],
            set.iter(&state).collect::<Vec<usize>>()
        );
        check_map(&set, vec![(10, 0), (5, 1), (43, 2), (55, 3)]);
    }

    #[test]
    pub(crate) fn a_removed_element_is_swapped_with_the_last_one() {
        let mut state = StateManager::default();
        let mut set = SparseSet::<usize>::from_distinct(&[10, 5, 43, 55], &mut state);
        set.remove(5, &mut state);
        assert_eq!(3, set.len(&state));
        assert_eq!(vec![10, 55, 43, 5], set.plain);
        check_map(&set, vec![(10, 0), (55, 1), (43, 2), (5, 3)]);
        // Removing it again changes nothing.
        set.remove(5, &mut state);
        assert_eq!(3, set.len(&state));
    }

    #[test]
    pub(crate) fn restoring_the_trail_restores_the_removed_elements() {
        let mut state = StateManager::default();
        let mut set = SparseSet::<usize>::from_distinct(&[10, 5, 43, 55], &mut state);
        state.save_state();
        set.remove(5, &mut state);
        state.restore_state();
        assert_eq!(4, set.len(&state));
        assert_eq!(vec![10, 55, 43, 5], set.plain);
        check_map(&set, vec![(10, 0), (55, 1), (43, 2), (5, 3)]);
    }

    #[test]
    pub(crate) fn remove_all_empties_the_set_until_the_trail_is_restored() {
        let mut state = StateManager::default();
        let set = SparseSet::<usize>::from_distinct(&[10, 5, 43], &mut state);
        state.save_state();
        set.remove_all(&mut state);
        assert_eq!(0, set.len(&state));
        state.restore_state();
        assert_eq!(3, set.len(&state));
    }
}
