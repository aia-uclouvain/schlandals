//! Building a `Problem` from its distributions and clauses, with the input checked first.
//!
//! The input follows the encodings of the papers: the distributions come first, and their values
//! are the variables 1, 2, ... in order (a distribution with three values after one with two uses
//! variables 3, 4 and 5); the clauses are Horn clauses over these variables and the existential
//! ones, written as signed variable numbers. [`ProblemBuilder::add_distribution`] returns the
//! variables of the values of the distribution, and [`ProblemBuilder::add_existential_variable`]
//! a new existential variable, so that the numbers need not be computed by hand; the
//! distributions are then added before the existential variables, since an existential variable
//! numbered before a distribution would become one of its values. Each `add_*` call checks what the solver assumes about
//! one distribution or clause and returns an [`Error::InvalidProblem`]
//! naming it (distributions and clauses are numbered from 0 in the order in which they were
//! added), so that `build` cannot fail.
//!
//! A problem has no weights: the labels of its values are given apart, in a semiring
//! ([`super::Labels`]), so that one problem is counted with any labels.
//!
//! # Example
//!
//! ```
//! use schlandals::modelling::ProblemBuilder;
//!
//! // Two distributions a and b of two values (variables 1-2 and 3-4), an existential variable
//! // x (5), the clauses x <- a0, b0 and x <- a1, b1, and the query "x is false".
//! let mut builder = ProblemBuilder::new();
//! let a: Vec<isize> = builder.add_distribution(2)?.collect();
//! let b: Vec<isize> = builder.add_distribution(2)?.collect();
//! let x = builder.add_existential_variable();
//! assert_eq!((vec![1, 2], vec![3, 4], 5), (a.clone(), b.clone(), x));
//! builder.add_clause(vec![x, -a[0], -b[0]])?;
//! builder.add_clause(vec![x, -a[1], -b[1]])?;
//! builder.add_clause(vec![-x])?;
//! let problem = builder.build();
//! assert_eq!(5, problem.number_variables());
//! # Ok::<(), schlandals::Error>(())
//! ```
//!
//! Each variable and clause gets a pseudo-random 64-bit value used to hash the components for the
//! cache. They are drawn from a fixed generator (splitmix64) seeded by the builder, so two builds
//! with the same seed give the same cache keys.

use super::hashing::HashGenerator;
use super::index::VariableIndex;
use super::literal::Literal;
use super::problem::Problem;
use crate::error::{Error, Result};
use std::ops::Range;

/// The seed used when none is given
pub const DEFAULT_SEED: u64 = 0x5c41_a4da_15ba_d5ee;

/// Collects the distributions and clauses of a problem, checking each one, and builds the
/// `Problem`.
#[derive(Debug, Clone)]
pub struct ProblemBuilder {
    /// The number of values of each distribution
    distributions: Vec<usize>,
    clauses: Vec<Vec<isize>>,
    seed: u64,
    /// The number of values of the distributions, the probabilistic variables
    number_probabilistic: usize,
    /// The largest variable named so far: by a distribution, a clause, or
    /// `add_existential_variable`
    last_variable: usize,
    /// Whether `add_existential_variable` was called
    has_existential: bool,
}

impl Default for ProblemBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ProblemBuilder {
    /// A builder without distribution or clause, with the default seed
    pub fn new() -> Self {
        Self {
            distributions: vec![],
            clauses: vec![],
            seed: DEFAULT_SEED,
            number_probabilistic: 0,
            last_variable: 0,
            has_existential: false,
        }
    }

    /// Sets the seed of the hash values of the variables and clauses
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Adds a distribution of `values` values and returns their variables. They are the next
    /// variables, after the values of the distributions already added.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidProblem`] if the distribution has no value, or if an existential variable
    /// was added before it (with [`Self::add_existential_variable`]).
    pub fn add_distribution(&mut self, values: usize) -> Result<Range<isize>> {
        let distribution = self.distributions.len();
        if values == 0 {
            return Err(Error::invalid_problem(format!(
                "distribution {distribution} has no value"
            )));
        }
        if self.has_existential {
            return Err(Error::invalid_problem(format!(
                "distribution {distribution} is added after an existential variable: add the \
                 distributions first"
            )));
        }
        let first = self.number_probabilistic + 1;
        self.distributions.push(values);
        self.number_probabilistic += values;
        self.last_variable = self.last_variable.max(self.number_probabilistic);
        Ok(first as isize..(self.number_probabilistic + 1) as isize)
    }

    /// Adds an existential variable and returns it: the variable after the largest one named so
    /// far, by a distribution or a clause, so it is a new variable. A variable that appears in no
    /// clause is not in the problem built.
    pub fn add_existential_variable(&mut self) -> isize {
        self.has_existential = true;
        self.last_variable += 1;
        self.last_variable as isize
    }

    /// Adds a clause, given as signed variable numbers (variables are numbered from 1)
    ///
    /// # Errors
    ///
    /// [`Error::InvalidProblem`] if the clause is empty, contains 0, or has more than one
    /// positive literal (it is not a Horn clause).
    pub fn add_clause(&mut self, literals: Vec<isize>) -> Result<()> {
        let clause = self.clauses.len();
        if literals.is_empty() {
            return Err(Error::invalid_problem(format!(
                "clause {clause} has no literal"
            )));
        }
        if literals.contains(&0) {
            return Err(Error::invalid_problem(format!(
                "clause {clause} contains 0, which is not a variable"
            )));
        }
        if literals.iter().filter(|l| **l > 0).count() > 1 {
            return Err(Error::invalid_problem(format!(
                "clause {clause} has more than one positive literal (only Horn clauses are supported)"
            )));
        }
        let largest = literals.iter().map(|l| l.unsigned_abs()).max();
        self.last_variable = self.last_variable.max(largest.unwrap_or(0));
        self.clauses.push(literals);
        Ok(())
    }

    /// Builds the problem. The values of each distribution are its variables, in the order of
    /// the input.
    pub fn build(self) -> Problem {
        let number_probabilistic: usize = self.distributions.iter().sum();
        let number_variables = self
            .clauses
            .iter()
            .flatten()
            .map(|l| l.unsigned_abs())
            .max()
            .unwrap_or(0)
            .max(number_probabilistic);
        let mut hashes = HashGenerator::new(self.seed);
        let mut problem = Problem::new(number_variables, &mut hashes, self.seed);
        problem.add_distributions(&self.distributions);
        for clause in self.clauses.iter() {
            let literals = clause
                .iter()
                .map(|l| Literal::from_variable(VariableIndex(l.unsigned_abs() - 1), *l > 0))
                .collect();
            problem.add_clause(literals, &mut hashes);
        }
        problem.shrink_to_fit();
        problem
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::index::DistributionIndex;

    /// The message of an `InvalidProblem` error, or "ok"
    fn outcome(result: Result<()>) -> String {
        match result {
            Ok(()) => "ok".to_string(),
            Err(Error::InvalidProblem(message)) => message,
            Err(e) => panic!("unexpected error {e}"),
        }
    }

    #[test]
    fn distributions_return_their_consecutive_variables() {
        let mut builder = ProblemBuilder::new();
        assert_eq!(1..3, builder.add_distribution(2).unwrap());
        assert_eq!(3..6, builder.add_distribution(3).unwrap());
        let problem = builder.build();
        assert_eq!(5, problem.number_variables());
        // The values 3, 4, 5 are the variables 2, 3, 4 (from 0) of the second distribution
        for (index, v) in (2..5).enumerate() {
            assert_eq!(
                Some(index),
                problem[VariableIndex(v)].index_in_distribution()
            );
            assert_eq!(
                Some(DistributionIndex(1)),
                problem[VariableIndex(v)].distribution()
            );
        }
    }

    #[test]
    fn existential_variables_come_after_every_variable_named() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        assert_eq!(3, builder.add_existential_variable());
        assert_eq!(4, builder.add_existential_variable());
        // A clause that names 7 by its number: the next existential variable is 8
        builder.add_clause(vec![7, -1]).unwrap();
        assert_eq!(8, builder.add_existential_variable());
        builder.add_clause(vec![8, -3, -4]).unwrap();
        let problem = builder.build();
        assert_eq!(8, problem.number_variables());
        assert_eq!(None, problem[VariableIndex(2)].distribution());
    }

    #[test]
    fn a_distribution_after_an_existential_variable_is_rejected() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_existential_variable();
        assert_eq!(
            "distribution 1 is added after an existential variable: add the distributions first",
            outcome(builder.add_distribution(2).map(|_| ()))
        );
    }

    #[test]
    fn distributions_without_value_are_rejected() {
        let mut builder = ProblemBuilder::new();
        assert_eq!("ok", outcome(builder.add_distribution(2).map(|_| ())));
        assert_eq!(
            "distribution 1 has no value",
            outcome(builder.add_distribution(0).map(|_| ()))
        );
        assert_eq!("ok", outcome(builder.add_distribution(3).map(|_| ())));
    }

    #[test]
    fn empty_clauses_zero_literals_and_non_horn_clauses_are_rejected() {
        let mut builder = ProblemBuilder::new();
        assert_eq!("ok", outcome(builder.add_clause(vec![3, -1, -2])));
        assert_eq!("ok", outcome(builder.add_clause(vec![-1, -2])));
        assert_eq!(
            "clause 2 has no literal",
            outcome(builder.add_clause(vec![]))
        );
        assert_eq!(
            "clause 2 contains 0, which is not a variable",
            outcome(builder.add_clause(vec![3, 0]))
        );
        assert_eq!(
            "clause 2 has more than one positive literal (only Horn clauses are supported)",
            outcome(builder.add_clause(vec![3, 4, -1]))
        );
    }

    #[test]
    fn values_are_stored_in_the_order_of_the_input_and_clauses_follow() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(3).unwrap();
        // 4 <- 1: input variable 1 is the first value, at index 0
        builder.add_clause(vec![4, -1]).unwrap();
        let problem = builder.build();
        assert_eq!(4, problem.number_variables());
        for v in 0..3 {
            assert_eq!(Some(v), problem[VariableIndex(v)].index_in_distribution());
        }
        let literals: Vec<Literal> = problem[crate::modelling::index::ClauseIndex(0)]
            .iter()
            .collect();
        assert_eq!(
            vec![
                Literal::from_variable(VariableIndex(3), true),
                Literal::from_variable(VariableIndex(0), false)
            ],
            literals
        );
        assert_eq!(3, problem[DistributionIndex(0)].domain_size);
    }

    #[test]
    fn distributions_count_even_when_no_clause_names_their_last_values() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_clause(vec![3, -1]).unwrap();
        builder.add_distribution(2).unwrap();
        // The second distribution is 3 and 4: 4 appears in no clause.
        assert_eq!(4, builder.build().number_variables());
    }

    #[test]
    fn the_same_seed_gives_the_same_hashes() {
        let build = |seed: u64| {
            let mut builder = ProblemBuilder::new().with_seed(seed);
            builder.add_distribution(2).unwrap();
            builder.add_clause(vec![3, -1]).unwrap();
            builder.add_clause(vec![-3]).unwrap();
            builder.build()
        };
        let hashes = |p: &Problem| -> Vec<u64> {
            p.variables_iter()
                .map(|v| p[v].hash())
                .chain(p.clauses_iter().map(|c| p[c].hash()))
                .collect()
        };
        let (a, b, c) = (build(1), build(1), build(2));
        assert_eq!(hashes(&a), hashes(&b));
        assert_ne!(hashes(&a), hashes(&c));
        assert_eq!(1, a.seed());
        // All the values of one problem differ.
        let mut all = hashes(&a);
        all.sort();
        all.dedup();
        assert_eq!(5, all.len());
    }
}
