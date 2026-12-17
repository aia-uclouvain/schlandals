//! Building a `Problem` from its distributions, existential variables and clauses, with the
//! input checked first.
//!
//! Variables are declared before the clauses name them, and are numbered from 1 in the order of
//! their declaration: [`ProblemBuilder::add_distribution`] declares the values of a distribution
//! and returns their variables, [`ProblemBuilder::add_existential_variable`] (or
//! [`ProblemBuilder::add_existential_variables`]) declares existential ones. Declarations may be
//! interleaved. The clauses are Horn clauses over the declared variables, written as signed
//! variable numbers. When the distributions are declared first, the numbers are those of the
//! encodings of the papers: the values of the distributions are the variables 1, 2, ... in order
//! (a distribution with three values after one with two uses variables 3, 4 and 5), and the
//! existential variables follow.
//!
//! Each `add_*` call checks what the solver assumes about one distribution or clause and returns
//! an [`Error::InvalidProblem`] naming it (distributions and clauses are numbered from 0 in the
//! order in which they were added), so that `build` cannot fail. `build` lays the variables out
//! as the solver needs them, the values of the distributions first, in the order of the
//! distributions, then the existential variables in the order of their declaration; nothing the
//! crate returns names variables by these indexes (a model is given as values of distributions).
//!
//! A problem has no weights: the labels of its values are given apart, in a semiring
//! ([`super::Labels`]), so that one problem is counted with any labels.
//!
//! # Example
//!
//! ```
//! use schlandals::modelling::ProblemBuilder;
//!
//! // Two distributions a and b of two values, an existential variable x declared between them,
//! // the clauses x <- a0, b0 and x <- a1, b1, and the query "x is false".
//! let mut builder = ProblemBuilder::new();
//! let a: Vec<isize> = builder.add_distribution(2)?.collect();
//! let x = builder.add_existential_variable();
//! let b: Vec<isize> = builder.add_distribution(2)?.collect();
//! assert_eq!((vec![1, 2], 3, vec![4, 5]), (a.clone(), x, b.clone()));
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

/// A declared variable, by its rank among the variables of its kind
#[derive(Debug, Clone, Copy)]
enum Declared {
    /// The value of a distribution: its rank among all the values of the distributions
    Probabilistic(usize),
    /// An existential variable: its rank among the existential variables
    Existential(usize),
}

/// Collects the variables and clauses of a problem, checking each one, and builds the
/// `Problem`.
#[derive(Debug, Clone)]
pub struct ProblemBuilder {
    /// The number of values of each distribution
    distributions: Vec<usize>,
    /// The declared variables, in the order of their declaration (variable `v` is at `v - 1`)
    variables: Vec<Declared>,
    /// The number of values of the distributions, the probabilistic variables
    number_probabilistic: usize,
    /// The number of existential variables
    number_existential: usize,
    clauses: Vec<Vec<isize>>,
    seed: u64,
}

impl Default for ProblemBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ProblemBuilder {
    /// A builder without variable or clause, with the default seed
    pub fn new() -> Self {
        Self {
            distributions: vec![],
            variables: vec![],
            number_probabilistic: 0,
            number_existential: 0,
            clauses: vec![],
            seed: DEFAULT_SEED,
        }
    }

    /// Sets the seed of the hash values of the variables and clauses
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Declares a distribution of `values` values and returns their variables, the next ones.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidProblem`] if the distribution has no value.
    pub fn add_distribution(&mut self, values: usize) -> Result<Range<isize>> {
        if values == 0 {
            return Err(Error::invalid_problem(format!(
                "distribution {} has no value",
                self.distributions.len()
            )));
        }
        let first = self.next_variable();
        self.distributions.push(values);
        for rank in self.number_probabilistic..self.number_probabilistic + values {
            self.variables.push(Declared::Probabilistic(rank));
        }
        self.number_probabilistic += values;
        Ok(first..self.next_variable())
    }

    /// Declares an existential variable and returns it, the next variable
    pub fn add_existential_variable(&mut self) -> isize {
        let variable = self.next_variable();
        self.variables
            .push(Declared::Existential(self.number_existential));
        self.number_existential += 1;
        variable
    }

    /// Declares `number` existential variables and returns them, the next variables
    pub fn add_existential_variables(&mut self, number: usize) -> Range<isize> {
        let first = self.next_variable();
        for _ in 0..number {
            self.add_existential_variable();
        }
        first..self.next_variable()
    }

    /// The variable the next declaration gets
    fn next_variable(&self) -> isize {
        self.variables.len() as isize + 1
    }

    /// Declares existential variables up to the largest variable `clauses` name, for the tests
    /// that write their clauses with the numbers of the input
    #[cfg(test)]
    pub(crate) fn declare_existential_variables_of(&mut self, clauses: &[Vec<isize>]) {
        let largest = clauses.iter().flatten().map(|l| l.unsigned_abs()).max();
        let declared = self.variables.len();
        self.add_existential_variables(largest.unwrap_or(0).saturating_sub(declared));
    }

    /// Adds a clause, given as signed numbers of declared variables
    ///
    /// # Errors
    ///
    /// [`Error::InvalidProblem`] if the clause is empty, contains 0, names a variable that is not
    /// declared, or has more than one positive literal (it is not a Horn clause).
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
        if let Some(l) = literals
            .iter()
            .find(|l| l.unsigned_abs() > self.variables.len())
        {
            return Err(Error::invalid_problem(format!(
                "clause {clause} names variable {}, which is not declared ({} variables are)",
                l.unsigned_abs(),
                self.variables.len()
            )));
        }
        if literals.iter().filter(|l| **l > 0).count() > 1 {
            return Err(Error::invalid_problem(format!(
                "clause {clause} has more than one positive literal (only Horn clauses are supported)"
            )));
        }
        self.clauses.push(literals);
        Ok(())
    }

    /// Builds the problem. The values of the distributions are its first variables, in the order
    /// of the distributions and of their values, and the existential variables follow, in the
    /// order of their declaration.
    pub fn build(self) -> Problem {
        let number_variables = self.variables.len();
        let index = |declared: Declared| match declared {
            Declared::Probabilistic(rank) => VariableIndex(rank),
            Declared::Existential(rank) => VariableIndex(self.number_probabilistic + rank),
        };
        let mut hashes = HashGenerator::new(self.seed);
        let mut problem = Problem::new(number_variables, &mut hashes, self.seed);
        problem.add_distributions(&self.distributions);
        for clause in self.clauses.iter() {
            let literals = clause
                .iter()
                .map(|l| {
                    let variable = index(self.variables[l.unsigned_abs() - 1]);
                    Literal::from_variable(variable, *l > 0)
                })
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
    fn variables_are_numbered_in_the_order_of_their_declaration() {
        let mut builder = ProblemBuilder::new();
        assert_eq!(1..3, builder.add_distribution(2).unwrap());
        assert_eq!(3, builder.add_existential_variable());
        assert_eq!(4..6, builder.add_distribution(2).unwrap());
        assert_eq!(6..8, builder.add_existential_variables(2));
        assert_eq!(8..8, builder.add_existential_variables(0));
        assert_eq!(8, builder.add_existential_variable());
    }

    #[test]
    fn build_lays_out_the_values_first_then_the_existential_variables() {
        // a = {1, 2}, x = 3, b = {4, 5}, y = 6: inside, a = {0, 1}, b = {2, 3}, x = 4, y = 5
        let mut builder = ProblemBuilder::new();
        let a = builder.add_distribution(2).unwrap();
        let x = builder.add_existential_variable();
        let b = builder.add_distribution(2).unwrap();
        let y = builder.add_existential_variable();
        builder
            .add_clause(vec![x, -a.start, -(b.start + 1)])
            .unwrap();
        builder.add_clause(vec![y, -x]).unwrap();
        let problem = builder.build();
        assert_eq!(6, problem.number_variables());
        for (v, distribution, value) in [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)] {
            let variable = &problem[VariableIndex(v)];
            assert_eq!(
                Some(DistributionIndex(distribution)),
                variable.distribution()
            );
            assert_eq!(Some(value), variable.index_in_distribution());
        }
        for v in [4, 5] {
            assert_eq!(None, problem[VariableIndex(v)].distribution());
        }
        let clause = |c: usize| -> Vec<Literal> {
            problem[crate::modelling::index::ClauseIndex(c)]
                .iter()
                .collect()
        };
        let literal = |v: usize, positive: bool| Literal::from_variable(VariableIndex(v), positive);
        assert_eq!(
            vec![literal(4, true), literal(0, false), literal(3, false)],
            clause(0)
        );
        assert_eq!(vec![literal(5, true), literal(4, false)], clause(1));
    }

    #[test]
    fn interleaved_declarations_give_the_problem_of_the_declarations_in_order() {
        // The same problem, x declared between the distributions or after them
        let build = |interleaved: bool| {
            let mut builder = ProblemBuilder::new();
            let a = builder.add_distribution(2).unwrap();
            let early = interleaved.then(|| builder.add_existential_variable());
            let b = builder.add_distribution(2).unwrap();
            let x = early.unwrap_or_else(|| builder.add_existential_variable());
            builder.add_clause(vec![x, -a.start, -b.start]).unwrap();
            builder.add_clause(vec![-x]).unwrap();
            builder.build()
        };
        let literals = |p: &Problem| -> Vec<Vec<Literal>> {
            p.clauses_iter().map(|c| p[c].iter().collect()).collect()
        };
        let hashes = |p: &Problem| -> Vec<u64> {
            p.variables_iter()
                .map(|v| p[v].hash())
                .chain(p.clauses_iter().map(|c| p[c].hash()))
                .collect()
        };
        let (interleaved, ordered) = (build(true), build(false));
        assert_eq!(literals(&ordered), literals(&interleaved));
        assert_eq!(hashes(&ordered), hashes(&interleaved));
    }

    #[test]
    fn clauses_on_undeclared_variables_are_rejected() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        assert_eq!(
            "clause 0 names variable 3, which is not declared (2 variables are)",
            outcome(builder.add_clause(vec![3, -1]))
        );
        assert_eq!(
            "clause 0 names variable 4, which is not declared (2 variables are)",
            outcome(builder.add_clause(vec![-4]))
        );
        builder.add_existential_variables(2);
        assert_eq!("ok", outcome(builder.add_clause(vec![3, -1])));
        assert_eq!("ok", outcome(builder.add_clause(vec![-4])));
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
        builder.add_existential_variables(4);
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
        builder.add_existential_variable();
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
    fn declared_variables_count_even_when_no_clause_names_them() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_clause(vec![-1]).unwrap();
        builder.add_distribution(2).unwrap();
        builder.add_existential_variable();
        // Only 1 is in a clause.
        assert_eq!(5, builder.build().number_variables());
    }

    #[test]
    fn the_same_seed_gives_the_same_hashes() {
        let build = |seed: u64| {
            let mut builder = ProblemBuilder::new().with_seed(seed);
            builder.add_distribution(2).unwrap();
            builder.add_existential_variable();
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
