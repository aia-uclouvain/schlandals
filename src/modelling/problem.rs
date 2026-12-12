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

use rustc_hash::FxHashMap;

/// A problem: distributions, and Horn clauses over their values and deterministic variables. See
/// the [module documentation](super).
#[derive(Debug)]
pub struct Problem {
    /// Vector containing the nodes of the problem
    variables: Vec<Variable>,
    /// Vector containing the clauses of the problem
    clauses: Vec<Clause>,
    /// Vector containing the distributions of the problem
    distributions: Vec<Distribution>,
    /// Used by `add_clause` to link each existing clause at most once as a child (first) and as a
    /// parent (second) of the new clause: holds the index of the last new clause it was linked to,
    /// plus one.
    link_marks: Vec<(usize, usize)>,
    /// The seed of the hash values of the variables and clauses (see `ProblemBuilder::with_seed`)
    seed: u64,
}

impl Problem {
    // --- PROBLEM CREATION --- //

    /// Creates a new empty implication problem, whose hash values `hashes` draws from `seed`
    pub(super) fn new(n_var: usize, hashes: &mut HashGenerator, seed: u64) -> Self {
        let variables = (0..n_var).map(|_| Variable::new(hashes.next())).collect();
        Self {
            variables,
            clauses: vec![],
            distributions: vec![],
            link_marks: vec![],
            seed,
        }
    }

    /// The seed of the hash values of the variables and clauses
    #[cfg(test)]
    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }

    /// Adds the distributions, of the given numbers of values: each takes the next variables,
    /// in the order of the input, as its values
    pub(super) fn add_distributions(&mut self, distributions: &[usize]) {
        let mut start = 0;
        for (d_id, values) in distributions.iter().enumerate() {
            let distribution_id = DistributionIndex(self.distributions.len());
            self.distributions
                .push(Distribution::new(d_id, VariableIndex(start), *values));
            for value in 0..*values {
                let variable = &mut self.variables[start + value];
                variable.set_distribution(distribution_id);
                variable.set_distribution_index(value);
            }
            start += values;
        }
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
    /// renamed by them (`crate::preprocess::reduce` decides what is kept and the new order). The
    /// new indexes of the kept variables of a distribution must be contiguous; they become its
    /// values. The entities keep their ids in the input.
    pub(crate) fn reduced(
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
        // The variables are placed at their new index, which need not follow their order here
        let mut kept_variables = kept(self.variables_iter(), variables_map);
        kept_variables.sort_by_key(|v| variables_map[v].0);
        let variables: Vec<Variable> = kept_variables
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
            variables,
            clauses,
            distributions,
            link_marks: vec![],
            seed: self.seed,
        }
    }

    // --- GETTERS --- //

    /// Returns the number of clause in the problem
    pub fn number_clauses(&self) -> usize {
        self.clauses.len()
    }

    /// Returns the number of variable in the problem
    pub fn number_variables(&self) -> usize {
        self.variables.len()
    }

    /// Returns the number of distribution in the problem
    pub fn number_distributions(&self) -> usize {
        self.distributions.len()
    }

    /// The number of values of each distribution, in the order of the input
    pub fn domain_sizes(&self) -> Vec<usize> {
        self.distributions.iter().map(|d| d.domain_size).collect()
    }

    // --- ITERATORS --- //

    /// Returns an iterator on all (constrained and unconstrained) the clauses of the problem
    pub(crate) fn clauses_iter(&self) -> impl Iterator<Item = ClauseIndex> + use<> {
        (0..self.clauses.len()).map(ClauseIndex)
    }

    /// Returns an iterator on the distributions of the problem
    pub(crate) fn distributions_iter(&self) -> impl Iterator<Item = DistributionIndex> + use<> {
        (0..self.distributions.len()).map(DistributionIndex)
    }

    pub(crate) fn variables_iter(&self) -> impl Iterator<Item = VariableIndex> + use<> {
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
    use crate::modelling::labels::Labels;
    use crate::semiring::LogProbability;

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
    /// Its labels are `two_paths_labels`.
    pub(crate) fn two_paths() -> Problem {
        two_paths_with(&[])
    }

    /// The weights of `two_paths`
    pub(crate) const TWO_PATHS_WEIGHTS: [[f64; 2]; 2] = [[0.6, 0.4], [0.7, 0.3]];

    /// The labels of `two_paths`, from `TWO_PATHS_WEIGHTS`
    pub(crate) fn two_paths_labels() -> Labels<LogProbability> {
        labels(&two_paths(), &TWO_PATHS_WEIGHTS.map(|w| w.to_vec()))
    }

    /// The log-probability labels of `weights`, for `problem`
    pub(crate) fn labels(problem: &Problem, weights: &[Vec<f64>]) -> Labels<LogProbability> {
        Labels::from_weights(problem, weights).unwrap()
    }

    /// A problem and its labels, for the tests
    pub(crate) struct Weighted {
        pub(crate) problem: std::sync::Arc<Problem>,
        pub(crate) labels: Labels<LogProbability>,
        pub(crate) weights: Vec<Vec<f64>>,
    }

    /// The problem with a distribution for each entry of `weights` and the clauses `clauses`
    /// (variables numbered from 1, as in the input), labelled by `weights`
    pub(crate) fn weighted(weights: &[Vec<f64>], clauses: &[Vec<isize>]) -> Weighted {
        let mut builder = ProblemBuilder::new();
        for w in weights {
            builder.add_distribution(w.len()).unwrap();
        }
        for clause in clauses {
            builder.add_clause(clause.clone()).unwrap();
        }
        let problem = builder.build();
        Weighted {
            labels: labels(&problem, weights),
            problem: std::sync::Arc::new(problem),
            weights: weights.to_vec(),
        }
    }

    /// The labels in `T` of `weights`, for a problem with distributions of their sizes
    pub(crate) fn labels_of_shape<T: crate::semiring::FromWeight>(
        weights: &[Vec<f64>],
    ) -> Labels<T> {
        let mut builder = ProblemBuilder::new();
        for w in weights {
            builder.add_distribution(w.len()).unwrap();
        }
        Labels::from_weights(&builder.build(), weights).unwrap()
    }

    /// `two_paths_with(more)` and its labels
    pub(crate) fn two_paths_weighted(more: &[Vec<isize>]) -> Weighted {
        let problem = two_paths_with(more);
        Weighted {
            labels: two_paths_labels(),
            problem: std::sync::Arc::new(problem),
            weights: TWO_PATHS_WEIGHTS.map(|w| w.to_vec()).to_vec(),
        }
    }

    /// `two_paths` with more clauses after C3
    pub(crate) fn two_paths_with(more: &[Vec<isize>]) -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_distribution(2).unwrap();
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
    fn the_domain_sizes_are_those_of_the_input() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(3).unwrap();
        builder.add_distribution(2).unwrap();
        assert_eq!(vec![3, 2], builder.build().domain_sizes());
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
