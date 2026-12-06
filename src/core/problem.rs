//! The problem: the variables, clauses and distributions of the input, and what does not
//! change during the search. What the search changes (values, active clauses, remaining mass,
//! reversible sets) is in `crate::search_state::SearchState`. The order of the literals inside a
//! clause and the watcher lists are still updated by the propagation.

use super::clause::*;
use super::distribution::*;
use super::index::*;
use super::literal::*;
use super::variable::*;
use crate::common::rational_to_f64;
use malachite::rational::Rational;

use rustc_hash::FxHashMap;

/// Data structure representing the Problem.
#[derive(Debug)]
pub struct Problem {
    /// Vector containing the nodes of the problem
    variables: Vec<Variable>,
    /// Vector containing the clauses of the problem
    clauses: Vec<Clause>,
    /// Vector containing the distributions of the problem
    distributions: Vec<Distribution>,
    /// Store for each variables the clauses it watches
    watchers: Vec<Vec<ClauseIndex>>,
    /// Number of clauses in the problem
    number_clauses_problem: usize,
    /// Used by `add_clause` to link each existing clause at most once as a child (first) and as a
    /// parent (second) of the new clause: holds the index of the last new clause it was linked to,
    /// plus one.
    link_marks: Vec<(usize, usize)>,
}

/// Moves the elements of `v` for which `keep` holds (given their index) to the front, in their
/// order, and drops the others.
pub(crate) fn compact<T>(v: &mut Vec<T>, keep: impl Fn(usize) -> bool) {
    let mut new_index = 0;
    for i in 0..v.len() {
        if keep(i) {
            v.swap(i, new_index);
            new_index += 1;
        }
    }
    v.truncate(new_index);
    v.shrink_to_fit();
}

impl Problem {
    // --- PROBLEM CREATION --- //

    /// Creates a new empty implication problem
    pub fn new(n_var: usize, n_clause: usize) -> Self {
        let variables = (0..n_var)
            .map(|i| Variable::new(i, None, None, None))
            .collect();
        let watchers = (0..n_var).map(|_| vec![]).collect();
        Self {
            variables,
            clauses: vec![],
            watchers,
            distributions: vec![],
            number_clauses_problem: n_clause,
            link_marks: vec![],
        }
    }

    /// Add a distribution to the problem. In this case, a distribution is a set of probabilistic
    /// variable such that
    ///     - The sum of their weights sum up to 1.0
    ///     - Exatctly one of these variable is true in a model of the input formula
    ///     - None of the variable in the distribution is part of another distribution
    ///
    /// Each probabilstic variable should be part of one distribution.
    /// This functions adds the variable in the vector of variables. They are in a contiguous part of
    /// the vector.
    /// Moreover, the variables are stored by decreasing probability. The mapping from the old
    /// variables index (the ones used in the encoding) and the new one (in the vector) is
    /// returned.
    pub fn add_distributions(
        &mut self,
        distributions: &[Vec<Rational>],
    ) -> FxHashMap<usize, usize> {
        let mut mapping: FxHashMap<usize, usize> = FxHashMap::default();
        let mut current_start = 0;
        for (d_id, weights) in distributions.iter().enumerate() {
            let total_mass = weights.iter().map(rational_to_f64).sum::<f64>();
            let distribution = Distribution::new(
                d_id,
                VariableIndex(current_start),
                weights.len(),
                total_mass,
            );
            let distribution_id = DistributionIndex(self.distributions.len());
            self.distributions.push(distribution);
            let mut weight_with_ids = weights
                .iter()
                .enumerate()
                .map(|(i, w)| (w.clone(), i))
                .collect::<Vec<(Rational, usize)>>();
            weight_with_ids.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
            // j is the new index while i is the initial index
            // So the variable will be store at current_start + j instead of current_start + i (+ 1
            // for the mapping because in the input file indexes start at 1)
            for (j, (w, i)) in weight_with_ids.iter().enumerate() {
                let new_index = current_start + j;
                let initial_index = current_start + i;
                self.variables[new_index].set_distribution(distribution_id);
                self.variables[new_index].set_weight(w.clone());
                self.variables[new_index].set_distribution_index(*i);
                mapping.insert(initial_index + 1, new_index + 1);
            }
            current_start += weights.len();
        }
        mapping
    }

    pub fn add_clause(&mut self, literals: Vec<Literal>) -> ClauseIndex {
        let cid = ClauseIndex(self.clauses.len());
        for variable in literals.iter().take(2).map(|l| l.to_variable()) {
            self.watchers[variable.0].push(cid);
        }

        let number_deterministic_in_body = literals
            .iter()
            .copied()
            .filter(|l| !l.is_positive() && !self[l.to_variable()].is_probabilitic())
            .count();
        let has_probabilistic_head = literals
            .iter()
            .any(|l| l.is_positive() && self[l.to_variable()].is_probabilitic());
        let mut clause = Clause::new(
            cid.0,
            literals,
            number_deterministic_in_body,
            has_probabilistic_head,
        );
        for literal in clause.iter().collect::<Vec<Literal>>() {
            let variable = literal.to_variable();
            if literal.is_positive() {
                self[variable].add_clause_positive_occurence(cid);
            } else {
                self[variable].add_clause_negative_occurence(cid);
            }
            if let Some(distribution) = self[literal.to_variable()].distribution() {
                self[distribution].add_clause(cid);
            }
        }
        // Link the clause to the others for the {f,t}-reachability propagation.
        self.link_marks.resize(cid.0, (0, 0));
        let mark = cid.0 + 1;
        for literal in clause.iter().collect::<Vec<Literal>>() {
            let variable = literal.to_variable();
            if literal.is_positive() {
                for child in self[variable]
                    .clauses_negative()
                    .iter()
                    .copied()
                    .filter(|c| c.0 != self.clauses.len())
                    .collect::<Vec<ClauseIndex>>()
                {
                    if self.link_marks[child.0].0 != mark {
                        self.link_marks[child.0].0 = mark;
                        clause.add_child(child);
                    }
                    self[child].link_new_parent(cid);
                }
            } else {
                for parent in self[variable]
                    .clauses_positive()
                    .iter()
                    .copied()
                    .filter(|c| c.0 != self.clauses.len())
                    .collect::<Vec<ClauseIndex>>()
                {
                    if self.link_marks[parent.0].1 != mark {
                        self.link_marks[parent.0].1 = mark;
                        clause.add_parent(parent);
                    }
                    self[parent].link_new_child(cid);
                }
            }
        }
        self.clauses.push(clause);
        cid
    }

    /// Releases the memory reserved while the problem was built. Call it once every clause is
    /// added.
    pub fn shrink_to_fit(&mut self) {
        for variable in self.variables.iter_mut() {
            variable.shrink_to_fit();
        }
        for clause in self.clauses.iter_mut() {
            clause.shrink_to_fit();
        }
        for distribution in self.distributions.iter_mut() {
            distribution.shrink_to_fit();
        }
        self.link_marks = vec![];
    }

    // --- COMPACTION AFTER PREPROCESSING --- //
    // These are the steps of `SearchState::clear_after_preprocess`, which decides what is kept.

    /// Keeps the clauses in the map, in their order. Returns false if no clause is left.
    pub(crate) fn compact_clauses(
        &mut self,
        clauses_map: &FxHashMap<ClauseIndex, ClauseIndex>,
    ) -> bool {
        compact(&mut self.clauses, |i| {
            clauses_map.contains_key(&ClauseIndex(i))
        });
        if self.clauses.is_empty() {
            return false;
        }
        self.number_clauses_problem = self.clauses.len();
        for clause in self.clauses.iter_mut() {
            clause.rename_clauses(clauses_map);
        }
        true
    }

    /// Keeps the distributions in the map, in their order.
    pub(crate) fn compact_distributions(
        &mut self,
        distributions_map: &FxHashMap<DistributionIndex, DistributionIndex>,
    ) {
        compact(&mut self.distributions, |i| {
            distributions_map.contains_key(&DistributionIndex(i))
        });
    }

    /// Keeps the variables in the map, in their order, and renames their distribution and
    /// clauses. The watchers are emptied (see `rebuild_after_compaction`).
    pub(crate) fn compact_variables(
        &mut self,
        variables_map: &FxHashMap<VariableIndex, VariableIndex>,
        distributions_map: &FxHashMap<DistributionIndex, DistributionIndex>,
        clauses_map: &FxHashMap<ClauseIndex, ClauseIndex>,
    ) {
        for (i, variable) in self.variables.iter_mut().enumerate() {
            if !variables_map.contains_key(&VariableIndex(i)) {
                continue;
            }
            if let Some(old_distribution) = variable.distribution() {
                variable.set_distribution(distributions_map[&old_distribution]);
            }
            variable.rename_clauses(clauses_map);
        }
        compact(&mut self.variables, |i| {
            variables_map.contains_key(&VariableIndex(i))
        });
        self.watchers = (0..self.variables.len()).map(|_| vec![]).collect();
    }

    /// After the compaction, recomputes the first variable of each distribution, renames the
    /// literals of the clauses and rebuilds the watchers.
    pub(crate) fn rebuild_after_compaction(
        &mut self,
        variables_map: &FxHashMap<VariableIndex, VariableIndex>,
        clauses_map: &FxHashMap<ClauseIndex, ClauseIndex>,
    ) {
        let mut current_distribution = self.variables[0].distribution().unwrap();
        self[current_distribution].set_start(VariableIndex(0));
        for variable in self.variables_iter() {
            if let Some(distribution) = self[variable].distribution()
                && distribution != current_distribution
            {
                self[distribution].set_start(variable);
                current_distribution = distribution;
            }
        }

        for clause in self.clauses_iter() {
            self[clause].clear_literals(variables_map);
            for v in self[clause].get_watchers() {
                self.watchers[v.0].push(clause);
            }
        }

        for distribution in self.distributions.iter_mut() {
            distribution.rename_clauses(clauses_map);
        }
    }

    /// Returns the number of clauses watched by the variable
    pub fn number_watchers(&self, variable: VariableIndex) -> usize {
        self.watchers[variable.0].len()
    }

    /// Returns the clause watched by the variable at id watcher_id
    pub fn get_clause_watched(&self, variable: VariableIndex, watcher_id: usize) -> ClauseIndex {
        self.watchers[variable.0][watcher_id]
    }

    pub fn remove_watcher(&mut self, variable: VariableIndex, watcher_id: usize) {
        self.watchers[variable.0].swap_remove(watcher_id);
    }

    pub fn add_watcher(&mut self, variable: VariableIndex, clause: ClauseIndex) {
        self.watchers[variable.0].push(clause);
    }

    // --- GETTERS --- //

    /// Returns the number of clause in the problem
    pub fn number_clauses(&self) -> usize {
        self.clauses.len()
    }

    pub fn last_clause_subproblem(&self) -> ClauseIndex {
        ClauseIndex(self.clauses.len() - 1)
    }

    /// Returns the number of unlearned clauses (i.e., the number of clauses in the initial problem
    pub fn number_clauses_problem(&self) -> usize {
        self.number_clauses_problem
    }

    /// Returns the number of variable in the problem
    pub fn number_variables(&self) -> usize {
        self.variables.len()
    }

    /// Returns the number of distribution in the problem
    pub fn number_distributions(&self) -> usize {
        self.distributions.len()
    }

    // --- ITERATORS --- //

    /// Returns an iterator on all (constrained and unconstrained) the clauses of the problem
    pub fn clauses_iter(&self) -> impl Iterator<Item = ClauseIndex> + use<> {
        (0..self.clauses.len()).map(ClauseIndex)
    }

    /// Returns an iterator on the distributions of the problem
    pub fn distributions_iter(&self) -> impl Iterator<Item = DistributionIndex> + use<> {
        (0..self.distributions.len()).map(DistributionIndex)
    }

    pub fn variables_iter(&self) -> impl Iterator<Item = VariableIndex> + use<> {
        (0..self.variables.len()).map(VariableIndex)
    }
}

// --- Indexing the problem with the various indexes --- //

impl std::ops::Index<VariableIndex> for Problem {
    type Output = Variable;

    fn index(&self, index: VariableIndex) -> &Self::Output {
        &self.variables[index.0]
    }
}

impl std::ops::IndexMut<VariableIndex> for Problem {
    fn index_mut(&mut self, index: VariableIndex) -> &mut Self::Output {
        &mut self.variables[index.0]
    }
}

impl std::ops::Index<ClauseIndex> for Problem {
    type Output = Clause;

    fn index(&self, index: ClauseIndex) -> &Self::Output {
        &self.clauses[index.0]
    }
}

impl std::ops::IndexMut<ClauseIndex> for Problem {
    fn index_mut(&mut self, index: ClauseIndex) -> &mut Self::Output {
        &mut self.clauses[index.0]
    }
}

impl std::ops::Index<DistributionIndex> for Problem {
    type Output = Distribution;

    fn index(&self, index: DistributionIndex) -> &Self::Output {
        &self.distributions[index.0]
    }
}

impl std::ops::IndexMut<DistributionIndex> for Problem {
    fn index_mut(&mut self, index: DistributionIndex) -> &mut Self::Output {
        &mut self.distributions[index.0]
    }
}

/// Small problems shared by the unit tests of the problem and of the search state.
#[cfg(test)]
pub(crate) mod examples {
    use super::*;
    use crate::common::rational;

    /// Literal on a variable numbered from 1, as in the input files
    pub(crate) fn lit(v: isize) -> Literal {
        Literal::from_variable(VariableIndex(v.unsigned_abs() - 1), v > 0)
    }

    /// Two distributions, {1: 0.6, 2: 0.4} and {3: 0.7, 4: 0.3}, two deterministic variables 5 and
    /// 6, and the clauses
    ///     C0: 5 <- 1
    ///     C1: 6 <- 5, 3
    ///     C2: 5 <- 2, 4
    ///     C3: not 6
    /// The weights are sorted, so the variables keep the numbers of the input.
    pub(crate) fn two_paths() -> Problem {
        let mut problem = Problem::new(6, 4);
        let mapping = problem.add_distributions(&[
            vec![rational(0.6), rational(0.4)],
            vec![rational(0.7), rational(0.3)],
        ]);
        assert!(mapping.iter().all(|(old, new)| old == new));
        for clause in [vec![5, -1], vec![6, -5, -3], vec![5, -2, -4], vec![-6]] {
            problem.add_clause(clause.into_iter().map(lit).collect());
        }
        problem.shrink_to_fit();
        problem
    }
}

#[cfg(test)]
mod tests {
    use super::examples::*;
    use super::*;
    use crate::common::rational;

    fn clauses(indexes: &[usize]) -> Vec<ClauseIndex> {
        indexes.iter().copied().map(ClauseIndex).collect()
    }

    #[test]
    fn variables_of_a_distribution_are_sorted_by_decreasing_weight() {
        let mut problem = Problem::new(3, 0);
        let mapping =
            problem.add_distributions(&[vec![rational(0.2), rational(0.5), rational(0.3)]]);
        // Input variable 2 (weight 0.5) comes first, then 3 (0.3), then 1 (0.2).
        assert_eq!(1, mapping[&2]);
        assert_eq!(2, mapping[&3]);
        assert_eq!(3, mapping[&1]);
        assert_eq!(Some(rational(0.5)), problem[VariableIndex(0)].weight());
        assert_eq!(Some(1), problem[VariableIndex(0)].index_in_distribution());
        assert!((problem[DistributionIndex(0)].total_mass() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_clause_is_watched_by_its_first_two_literals() {
        let problem = two_paths();
        let watched = |v: usize| -> Vec<ClauseIndex> {
            (0..problem.number_watchers(VariableIndex(v)))
                .map(|i| problem.get_clause_watched(VariableIndex(v), i))
                .collect()
        };
        assert_eq!(clauses(&[0, 1, 2]), watched(4)); // variable 5
        assert_eq!(clauses(&[1, 3]), watched(5)); // variable 6
        assert_eq!(clauses(&[0]), watched(0)); // variable 1
        assert_eq!(clauses(&[]), watched(2)); // variable 3 is the third literal of C1
    }

    #[test]
    fn occurrences_and_distribution_clauses_follow_the_clauses() {
        let problem = two_paths();
        assert_eq!(
            &clauses(&[0, 2])[..],
            problem[VariableIndex(4)].clauses_positive()
        );
        assert_eq!(
            &clauses(&[1])[..],
            problem[VariableIndex(4)].clauses_negative()
        );
        assert_eq!(
            &clauses(&[3])[..],
            problem[VariableIndex(5)].clauses_negative()
        );
        assert_eq!(
            &clauses(&[0, 2])[..],
            problem[DistributionIndex(0)].clauses()
        );
        assert_eq!(
            &clauses(&[1, 2])[..],
            problem[DistributionIndex(1)].clauses()
        );
    }

    #[test]
    fn a_clause_is_linked_to_the_clauses_that_produce_and_use_its_head() {
        let problem = two_paths();
        // C1 uses 5, produced by C0 and C2; C3 uses 6, produced by C1.
        assert_eq!(&clauses(&[0, 2])[..], problem[ClauseIndex(1)].parents());
        assert_eq!(&clauses(&[3])[..], problem[ClauseIndex(1)].children());
        assert_eq!(&clauses(&[1])[..], problem[ClauseIndex(0)].children());
        assert_eq!(&clauses(&[1])[..], problem[ClauseIndex(2)].children());
        assert_eq!(&clauses(&[1])[..], problem[ClauseIndex(3)].parents());
        assert!(problem[ClauseIndex(0)].parents().is_empty());
    }

    #[test]
    fn a_repeated_literal_does_not_repeat_the_links() {
        let mut problem = two_paths();
        let c = problem.add_clause(vec![lit(6), lit(-5), lit(-5)]);
        assert_eq!(&clauses(&[0, 2])[..], problem[c].parents());
        assert_eq!(&[c][..], &problem[ClauseIndex(0)].children()[1..]);
        assert_eq!(2, problem[ClauseIndex(0)].children().len());
    }

    #[test]
    fn the_initial_counters_of_a_clause_come_from_its_literals() {
        let problem = two_paths();
        let det: Vec<usize> = problem
            .clauses_iter()
            .map(|c| problem[c].initial_number_deterministic_in_body())
            .collect();
        assert_eq!(vec![0, 1, 0, 1], det);
        assert!(
            problem
                .clauses_iter()
                .all(|c| !problem[c].has_probabilistic_head())
        );

        let mut with_probabilistic_head = two_paths();
        let c = with_probabilistic_head.add_clause(vec![lit(1), lit(-5)]);
        assert!(with_probabilistic_head[c].has_probabilistic_head());
    }

    #[test]
    fn compact_keeps_the_selected_elements_in_order() {
        let mut v = vec!['a', 'b', 'c', 'd', 'e'];
        compact(&mut v, |i| i % 2 == 0);
        assert_eq!(vec!['a', 'c', 'e'], v);
        compact(&mut v, |_| false);
        assert!(v.is_empty());
    }
}
