//! Typed indexes of the variables, clauses and distributions of a `Problem`. They are plain
//! integers wrapped in a type so that a clause index cannot be used where a variable index is
//! expected. This file depends on nothing else in `modelling`, so that every entity can name the others
//! without import cycles.

/// Abstraction used as a typesafe way of retrieving a `Variable` in the `Problem` structure
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct VariableIndex(pub(crate) usize);

/// Abstraction used as a typesafe way of retrieving a `Clause` in the `Problem` structure
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct ClauseIndex(pub(crate) usize);

/// Abstraction used as a typesafe way of retrieving a `Distribution` in the `Problem` structure
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub(crate) struct DistributionIndex(pub(crate) usize);

// --- Operator on the indexes for the vectors --- //

impl std::ops::Add<usize> for VariableIndex {
    type Output = VariableIndex;

    fn add(self, rhs: usize) -> Self::Output {
        VariableIndex(self.0 + rhs)
    }
}

impl std::ops::AddAssign<usize> for VariableIndex {
    fn add_assign(&mut self, rhs: usize) {
        self.0 += rhs;
    }
}

impl std::ops::Sub<usize> for VariableIndex {
    type Output = VariableIndex;

    fn sub(self, rhs: usize) -> Self::Output {
        VariableIndex(self.0 - rhs)
    }
}

impl std::ops::SubAssign<usize> for VariableIndex {
    fn sub_assign(&mut self, rhs: usize) {
        self.0 -= rhs;
    }
}

// --- Lists of clauses --- //

/// Appends a clause to a list of clauses unless it is already its last element. While a clause is
/// being added to the problem, it is the only clause appended to the lists of the others, so this
/// is enough to keep each list free of duplicates.
pub(crate) fn push_if_not_last(list: &mut Vec<ClauseIndex>, clause: ClauseIndex) {
    if list.last() != Some(&clause) {
        list.push(clause);
    }
}

/// Renames the clauses of a list with the given map, keeping their order and dropping the clauses
/// that are not in the map.
pub(crate) fn rename_clauses(
    list: &mut Vec<ClauseIndex>,
    map: &rustc_hash::FxHashMap<ClauseIndex, ClauseIndex>,
) {
    list.retain(|c| map.contains_key(c));
    for c in list.iter_mut() {
        *c = map[c];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustc_hash::FxHashMap;

    #[test]
    fn variable_indexes_can_be_shifted() {
        let mut v = VariableIndex(4);
        assert_eq!(VariableIndex(6), v + 2);
        assert_eq!(VariableIndex(1), v - 3);
        v += 1;
        assert_eq!(VariableIndex(5), v);
        v -= 5;
        assert_eq!(VariableIndex(0), v);
    }

    #[test]
    fn push_if_not_last_skips_only_a_repeated_last_element() {
        let mut list = vec![];
        push_if_not_last(&mut list, ClauseIndex(1));
        push_if_not_last(&mut list, ClauseIndex(1));
        push_if_not_last(&mut list, ClauseIndex(2));
        push_if_not_last(&mut list, ClauseIndex(1));
        assert_eq!(vec![ClauseIndex(1), ClauseIndex(2), ClauseIndex(1)], list);
    }

    #[test]
    fn renaming_keeps_the_order_and_drops_unmapped_clauses() {
        let mut list = vec![
            ClauseIndex(4),
            ClauseIndex(0),
            ClauseIndex(2),
            ClauseIndex(3),
        ];
        let map: FxHashMap<ClauseIndex, ClauseIndex> = [
            (ClauseIndex(0), ClauseIndex(0)),
            (ClauseIndex(3), ClauseIndex(1)),
            (ClauseIndex(4), ClauseIndex(2)),
        ]
        .into_iter()
        .collect();
        rename_clauses(&mut list, &map);
        assert_eq!(vec![ClauseIndex(2), ClauseIndex(0), ClauseIndex(1)], list);
    }
}
