//! The problem: the variables, clauses and distributions of the input, and what does not
//! change during the search. What the search changes (values, active clauses, remaining mass,
//! reversible sets, watched literals) is in `crate::search_state::SearchState`.
//!
//! A problem is built with `crate::modelling::builder::ProblemBuilder` and does not change afterwards;
//! preprocessing returns a new, reduced problem (`Problem::reduced`).

use super::clause::*;
use super::distribution::*;
use super::hashing::HashGenerator;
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
    /// Number of clauses in the problem
    number_clauses_problem: usize,
    /// Used by `add_clause` to link each existing clause at most once as a child (first) and as a
    /// parent (second) of the new clause: holds the index of the last new clause it was linked to,
    /// plus one.
    link_marks: Vec<(usize, usize)>,
}

impl Problem {
    // --- PROBLEM CREATION --- //

    /// Creates a new empty implication problem
    pub(super) fn new(n_var: usize, n_clause: usize, hashes: &mut HashGenerator) -> Self {
        let variables = (0..n_var)
            .map(|i| Variable::new(i, None, None, None, hashes.next()))
            .collect();
        Self {
            variables,
            clauses: vec![],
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
    pub(super) fn add_distributions(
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

    pub(super) fn add_clause(
        &mut self,
        literals: Vec<Literal>,
        hashes: &mut HashGenerator,
    ) -> ClauseIndex {
        let cid = ClauseIndex(self.clauses.len());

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
            hashes.next(),
        );
        for literal in clause.iter().collect::<Vec<Literal>>() {
            let variable = literal.to_variable();
            if literal.is_positive() {
                self.variables[variable.0].add_clause_positive_occurence(cid);
            } else {
                self.variables[variable.0].add_clause_negative_occurence(cid);
            }
            if let Some(distribution) = self[literal.to_variable()].distribution() {
                self.distributions[distribution.0].add_clause(cid);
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
                    self.clauses[child.0].link_new_parent(cid);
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
                    self.clauses[parent.0].link_new_child(cid);
                }
            }
        }
        self.clauses.push(clause);
        cid
    }

    /// Releases the memory reserved while the problem was built. Call it once every clause is
    /// added.
    pub(super) fn shrink_to_fit(&mut self) {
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

    // --- REDUCTION AFTER PREPROCESSING --- //

    /// Returns the problem restricted to the variables, distributions and clauses of the maps,
    /// renamed by them (`crate::preprocess::reduce` decides what is kept). The kept variables of
    /// a distribution must stay contiguous; they become its values. The entities keep their ids
    /// in the input.
    pub fn reduced(
        &self,
        variables_map: &FxHashMap<VariableIndex, VariableIndex>,
        distributions_map: &FxHashMap<DistributionIndex, DistributionIndex>,
        clauses_map: &FxHashMap<ClauseIndex, ClauseIndex>,
    ) -> Problem {
        fn kept<I: Copy + Eq + std::hash::Hash>(
            all: impl Iterator<Item = I>,
            map: &FxHashMap<I, I>,
        ) -> Vec<I> {
            all.filter(|i| map.contains_key(i)).collect()
        }
        let variables: Vec<Variable> = kept(self.variables_iter(), variables_map)
            .into_iter()
            .map(|v| self[v].reduced(distributions_map, clauses_map))
            .collect();
        let mut distributions: Vec<Distribution> =
            kept(self.distributions_iter(), distributions_map)
                .into_iter()
                .map(|d| self[d].reduced(clauses_map))
                .collect();
        for distribution in distributions.iter_mut() {
            distribution.set_domain_size(0);
        }
        for (i, variable) in variables.iter().enumerate() {
            if let Some(d) = variable.distribution() {
                let distribution = &mut distributions[d.0];
                if distribution.domain_size == 0 {
                    distribution.set_start(VariableIndex(i));
                }
                distribution.domain_size += 1;
            }
        }
        let clauses: Vec<Clause> = kept(self.clauses_iter(), clauses_map)
            .into_iter()
            .map(|c| {
                self[c].reduced(variables_map, clauses_map, |v| {
                    variables[v.0].is_probabilitic()
                })
            })
            .collect();
        Problem {
            number_clauses_problem: clauses.len(),
            variables,
            clauses,
            distributions,
            link_marks: vec![],
        }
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

    /// The weights of each distribution, in the order of the input: entry `d` holds the weights
    /// of the values of distribution `d`, in the order in which they were given (the problem
    /// stores them by decreasing weight). Only meaningful for a problem built by a
    /// [`ProblemBuilder`](super::ProblemBuilder) or read from a file, not for a reduced one.
    pub fn weights(&self) -> Vec<Vec<f64>> {
        self.distributions
            .iter()
            .map(|distribution| {
                let mut weights = vec![0.0; distribution.iter_variables().count()];
                for v in distribution.iter_variables() {
                    let value = self[v].index_in_distribution().unwrap();
                    weights[value] = rational_to_f64(&self[v].weight().unwrap());
                }
                weights
            })
            .collect()
    }

    /// The clauses, written as in the input: signed variable numbers from 1, the values of the
    /// distributions numbered in the order in which they were given. As `weights`, only for a
    /// problem that is not reduced.
    pub(crate) fn input_clauses(&self) -> Vec<Vec<isize>> {
        self.clauses
            .iter()
            .map(|clause| {
                clause
                    .iter()
                    .map(|literal| {
                        let variable = literal.to_variable();
                        let number = match self[variable].distribution() {
                            Some(d) => {
                                self[d].start().0
                                    + self[variable].index_in_distribution().unwrap()
                                    + 1
                            }
                            None => variable.0 + 1,
                        } as isize;
                        if literal.is_positive() {
                            number
                        } else {
                            -number
                        }
                    })
                    .collect()
            })
            .collect()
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

impl std::ops::Index<ClauseIndex> for Problem {
    type Output = Clause;

    fn index(&self, index: ClauseIndex) -> &Self::Output {
        &self.clauses[index.0]
    }
}

impl std::ops::Index<DistributionIndex> for Problem {
    type Output = Distribution;

    fn index(&self, index: DistributionIndex) -> &Self::Output {
        &self.distributions[index.0]
    }
}

/// Small problems shared by the unit tests of the problem and of the search state.
#[cfg(test)]
pub(crate) mod examples {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;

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
        two_paths_with(&[])
    }

    /// `two_paths` with more clauses after C3
    pub(crate) fn two_paths_with(more: &[Vec<isize>]) -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.6, 0.4]).unwrap();
        builder.add_distribution(vec![0.7, 0.3]).unwrap();
        let clauses = [vec![5, -1], vec![6, -5, -3], vec![5, -2, -4], vec![-6]];
        for clause in clauses.iter().chain(more) {
            builder.add_clause(clause.clone()).unwrap();
        }
        builder.build()
    }
}

#[cfg(test)]
mod tests {
    use super::examples::*;
    use super::*;
    use crate::modelling::builder::ProblemBuilder;

    #[test]
    fn the_weights_and_clauses_are_given_back_in_the_order_of_the_input() {
        // The second distribution is given by increasing weight, so the problem stores its values
        // in the other order; the input order must come back.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.6, 0.4]).unwrap();
        builder.add_distribution(vec![0.3, 0.7]).unwrap();
        let clauses = vec![vec![5, -1], vec![6, -5, -3], vec![5, -2, -4], vec![-6]];
        for clause in clauses.iter() {
            builder.add_clause(clause.clone()).unwrap();
        }
        let problem = builder.build();
        assert_eq!(vec![vec![0.6, 0.4], vec![0.3, 0.7]], problem.weights());
        let mut got = problem.input_clauses();
        let mut expected = clauses;
        for clause in got.iter_mut().chain(expected.iter_mut()) {
            clause.sort();
        }
        assert_eq!(expected, got);
    }

    fn clauses(indexes: &[usize]) -> Vec<ClauseIndex> {
        indexes.iter().copied().map(ClauseIndex).collect()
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
        let problem = two_paths_with(&[vec![6, -5, -5]]);
        let c = ClauseIndex(4);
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

        let with_probabilistic_head = two_paths_with(&[vec![1, -5]]);
        let c = ClauseIndex(4);
        assert!(with_probabilistic_head[c].has_probabilistic_head());
    }
}
