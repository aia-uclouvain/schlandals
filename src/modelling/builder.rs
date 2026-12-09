//! Building a `Problem` from its distributions and clauses, with the input checked first.
//!
//! The input follows the encodings of the papers: the distributions come first, and their values
//! are the variables 1, 2, ... in order (a distribution with three values after one with two uses
//! variables 3, 4 and 5); the clauses are Horn clauses over these variables and the deterministic
//! ones, written as signed variable numbers. Each `add_*` call checks what the solver assumes about
//! one distribution or clause and returns an [`Error::InvalidProblem`]
//! naming it (distributions and clauses are numbered from 0 in the order in which they were
//! added), so that `build` cannot fail.
//!
//! The weights of a distribution may have any non-negative, finite total: the solver works with the
//! mass of each distribution, so non-probabilistic weights are accepted.
//!
//! A weight of 0 means that the value is impossible: preprocessing sets it to false, so it is in
//! neither the search nor a compiled circuit, which keeps them smaller. A circuit evaluated or
//! trained with other weights still excludes it.
//!
//! # Example
//!
//! ```
//! use schlandals::modelling::ProblemBuilder;
//!
//! // Two distributions (variables 1-2 and 3-4), a deterministic variable 5, the clauses
//! // 5 <- 1, 3 and 5 <- 2, 4, and the query "5 is false".
//! let mut builder = ProblemBuilder::new();
//! builder.add_distribution(vec![0.2, 0.8])?;
//! builder.add_distribution(vec![0.3, 0.7])?;
//! builder.add_clause(vec![5, -1, -3])?;
//! builder.add_clause(vec![5, -2, -4])?;
//! builder.add_clause(vec![-5])?;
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

/// The seed used when none is given
pub const DEFAULT_SEED: u64 = 0x5c41_a4da_15ba_d5ee;

/// Collects the distributions and clauses of a problem, checking each one, and builds the
/// `Problem`.
pub struct ProblemBuilder {
    distributions: Vec<Vec<f64>>,
    clauses: Vec<Vec<isize>>,
    seed: u64,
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
        }
    }

    /// Sets the seed of the hash values of the variables and clauses
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Adds a distribution with the given weights. Its values are the next variables, after the
    /// values of the distributions already added.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidProblem`] if there is no weight, or if a weight is negative or not finite.
    pub fn add_distribution(&mut self, weights: Vec<f64>) -> Result<()> {
        let distribution = self.distributions.len();
        if let Some(w) = weights.iter().find(|w| !w.is_finite()) {
            return Err(Error::invalid_problem(format!(
                "distribution {distribution} has a weight that is not finite ({w})"
            )));
        }
        if weights.is_empty() {
            return Err(Error::invalid_problem(format!(
                "distribution {distribution} has no value"
            )));
        }
        if let Some(w) = weights.iter().find(|w| **w < 0.0) {
            return Err(Error::invalid_problem(format!(
                "distribution {distribution} has a negative weight ({w})"
            )));
        }
        self.distributions.push(weights);
        Ok(())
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
        self.clauses.push(literals);
        Ok(())
    }

    /// Builds the problem. The values of each distribution are stored by decreasing weight, so
    /// the variables are renumbered inside each distribution; their number in the input is kept
    /// as their id.
    pub fn build(self) -> Problem {
        let number_probabilistic: usize = self.distributions.iter().map(|d| d.len()).sum();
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
        let variable_mapping = problem.add_distributions(&self.distributions);
        for clause in self.clauses.iter() {
            let literals = clause
                .iter()
                .map(|l| {
                    let variable = l.unsigned_abs();
                    let variable = variable_mapping.get(&variable).copied().unwrap_or(variable);
                    Literal::from_variable(VariableIndex(variable - 1), *l > 0)
                })
                .collect();
            problem.add_clause(literals, &mut hashes);
        }
        problem.shrink_to_fit();
        problem
    }
}

impl Problem {
    /// The same problem with other weights: `weights[d]` gives the weights of the values of
    /// distribution `d`, in the order of the input (as [`Problem::weights`] returns them). The
    /// problem is built again, with the seed it was built with (see
    /// [`ProblemBuilder::with_seed`]): it is the problem that the builder gives for these weights.
    /// It must not be a reduced one.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `weights` does not give one weight per value of each
    /// distribution, and [`Error::InvalidProblem`] if a weight is negative or not finite, as
    /// [`ProblemBuilder::add_distribution`] checks.
    pub fn with_weights(&self, weights: &[Vec<f64>]) -> Result<Problem> {
        let current = self.weights();
        if weights.len() != current.len() {
            return Err(Error::invalid_argument(format!(
                "weights: the problem has {} distributions, {} were given",
                current.len(),
                weights.len()
            )));
        }
        for (d, (given, expected)) in weights.iter().zip(current.iter()).enumerate() {
            if given.len() != expected.len() {
                return Err(Error::invalid_argument(format!(
                    "weights: distribution {d} has {} values, {} weights were given",
                    expected.len(),
                    given.len()
                )));
            }
        }
        let mut builder = ProblemBuilder::new().with_seed(self.seed());
        for distribution in weights {
            builder.add_distribution(distribution.clone())?;
        }
        for clause in self.input_clauses() {
            builder.add_clause(clause)?;
        }
        Ok(builder.build())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::index::DistributionIndex;

    fn weights(w: &[f64]) -> Vec<f64> {
        w.to_vec()
    }

    /// The message of an `InvalidProblem` error, or "ok"
    fn outcome(result: Result<()>) -> String {
        match result {
            Ok(()) => "ok".to_string(),
            Err(Error::InvalidProblem(message)) => message,
            Err(e) => panic!("unexpected error {e}"),
        }
    }

    #[test]
    fn distributions_without_value_or_with_invalid_weights_are_rejected() {
        let mut builder = ProblemBuilder::new();
        assert_eq!(
            "ok",
            outcome(builder.add_distribution(weights(&[0.5, 0.5])))
        );
        assert_eq!(
            "distribution 1 has no value",
            outcome(builder.add_distribution(vec![]))
        );
        assert_eq!(
            "distribution 1 has a negative weight (-0.5)",
            outcome(builder.add_distribution(weights(&[1.5, -0.5])))
        );
        assert_eq!(
            "distribution 1 has a weight that is not finite (NaN)",
            outcome(builder.add_distribution(weights(&[f64::NAN, 0.5])))
        );
        assert_eq!(
            "distribution 1 has a weight that is not finite (inf)",
            outcome(builder.add_distribution(weights(&[f64::INFINITY])))
        );
        // Any non-negative total is accepted.
        assert_eq!(
            "ok",
            outcome(builder.add_distribution(weights(&[2.0, 0.0])))
        );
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
    fn weights_are_kept_exactly() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.1, 0.9]).unwrap();
        builder.add_clause(vec![3, -1]).unwrap();
        let problem = builder.build();
        assert_eq!(Some(0.9), problem[VariableIndex(0)].weight());
    }

    #[test]
    fn values_are_stored_by_decreasing_weight_and_clauses_follow() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(weights(&[0.2, 0.5, 0.3])).unwrap();
        // 4 <- 1: input variable 1 (weight 0.2) is stored last, at index 2.
        builder.add_clause(vec![4, -1]).unwrap();
        let problem = builder.build();
        assert_eq!(4, problem.number_variables());
        assert_eq!(Some(0.5), problem[VariableIndex(0)].weight());
        assert_eq!(Some(0), problem[VariableIndex(2)].index_in_distribution());
        let literals: Vec<Literal> = problem[crate::modelling::index::ClauseIndex(0)]
            .iter()
            .collect();
        assert_eq!(
            vec![
                Literal::from_variable(VariableIndex(3), true),
                Literal::from_variable(VariableIndex(2), false)
            ],
            literals
        );
        assert_eq!(3, problem[DistributionIndex(0)].domain_size);
    }

    #[test]
    fn distributions_count_even_when_no_clause_names_their_last_values() {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(weights(&[0.5, 0.5])).unwrap();
        builder.add_clause(vec![3, -1]).unwrap();
        builder.add_distribution(weights(&[0.1, 0.9])).unwrap();
        // The second distribution is 3 and 4: 4 appears in no clause.
        assert_eq!(4, builder.build().number_variables());
    }

    #[test]
    fn the_same_seed_gives_the_same_hashes() {
        let build = |seed: u64| {
            let mut builder = ProblemBuilder::new().with_seed(seed);
            builder.add_distribution(weights(&[0.5, 0.5])).unwrap();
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
        // All the values of one problem differ.
        let mut all = hashes(&a);
        all.sort();
        all.dedup();
        assert_eq!(5, all.len());
    }

    #[test]
    fn with_weights_changes_only_the_weights() {
        let problem = crate::modelling::problem::examples::two_paths();
        let reweighted = problem
            .with_weights(&[vec![0.3, 0.7], vec![0.1, 0.9]])
            .unwrap();
        assert_eq!(vec![vec![0.3, 0.7], vec![0.1, 0.9]], reweighted.weights());
        let sorted = |p: &Problem| {
            let mut clauses = p.input_clauses();
            clauses.iter_mut().for_each(|c| c.sort());
            clauses.sort();
            clauses
        };
        assert_eq!(sorted(&problem), sorted(&reweighted));
        assert_eq!(problem.number_variables(), reweighted.number_variables());
    }

    #[test]
    fn with_weights_keeps_the_seed() {
        // Reweighting a problem built with seed 7 gives the problem that the builder gives with
        // seed 7 and the new weights, hash values included (they were those of the default seed)
        let build = |weights: [f64; 2], seed: u64| {
            let mut builder = ProblemBuilder::new().with_seed(seed);
            builder.add_distribution(weights.to_vec()).unwrap();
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
        let reweighted = build([0.5, 0.5], 7)
            .with_weights(&[vec![0.2, 0.8]])
            .unwrap();
        assert_eq!(7, reweighted.seed());
        assert_eq!(hashes(&build([0.2, 0.8], 7)), hashes(&reweighted));
        assert_ne!(
            hashes(&build([0.2, 0.8], DEFAULT_SEED)),
            hashes(&reweighted)
        );
    }

    #[test]
    fn with_weights_needs_one_weight_per_value() {
        let problem = crate::modelling::problem::examples::two_paths();
        for weights in [
            vec![vec![0.5, 0.5]],
            vec![vec![0.5, 0.5], vec![1.0]],
            vec![vec![0.5, 0.5], vec![0.5, 0.5], vec![1.0]],
        ] {
            assert!(matches!(
                problem.with_weights(&weights),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            problem.with_weights(&[vec![0.5, 0.5], vec![-0.5, 1.5]]),
            Err(Error::InvalidProblem(_))
        ));
    }
}
