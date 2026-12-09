//! Readers of the input formats of [`schlandals`]: a DIMACS file with distributions (`p cnf`), a
//! Bayesian network in the UAI format (`BAYES`), and a probabilistic graph (`DIRECTED` or
//! `UNDIRECTED`).
//!
//! The core crate knows no file: [`read_problem`] gives the [`Problem`] of a file and the weights
//! it gives to the values, from which [`Labels::from_weights`](schlandals::modelling::Labels::from_weights)
//! makes the labels of a semiring.
//!
//! ```no_run
//! use schlandals::modelling::Labels;
//! use schlandals::search::{self, SearchConfig};
//! use schlandals::semiring::LogProbability;
//! use std::sync::Arc;
//!
//! let (problem, weights) = schlandals_io::read_problem("asia.cnf", None)?;
//! let labels = Labels::<LogProbability>::from_weights(&problem, &weights)?;
//! let solution = search::solve(&Arc::new(problem), &labels, &SearchConfig::default())?;
//! println!("{}", solution.estimate());
//! # Ok::<(), schlandals::Error>(())
//! ```

mod cnf;
mod pg;
mod uai;

use schlandals::error::{Error, Result};
use schlandals::modelling::{Problem, ProblemBuilder};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use cnf::*;
use pg::*;
use uai::*;

/// The weights of the values of each distribution, in the order of the input
pub type Weights = Vec<Vec<f64>>;

trait Parser {
    fn problem_from_file(&self) -> Result<(Problem, Weights)>;
    fn distributions_from_file(&self) -> Weights;
}

fn parser_from_input(filepath: PathBuf, evidence: Option<OsString>) -> Box<dyn Parser + 'static> {
    let mut header = String::new();
    {
        let file = File::open(&filepath).unwrap();
        let mut reader = BufReader::new(&file);
        match reader.read_line(&mut header) {
            Ok(_) => {}
            Err(e) => panic!("Error while getting the header: {}", e),
        };
    }
    if header.starts_with("p cnf") {
        Box::new(CnfParser::new(filepath, evidence.unwrap_or_default()))
    } else if header.starts_with("BAYES") {
        Box::new(UaiParser::new(filepath, evidence.unwrap()))
    } else if header.starts_with("DIRECTED") || header.starts_with("UNDIRECTED") {
        Box::new(PgParser::new(filepath, evidence.unwrap()))
    } else {
        panic!(
            "Unexpected file format to read from. Header does not match .cnf or .fdac file: {}",
            header
        );
    }
}

fn evidence_from_os_string(evidence: &OsString) -> String {
    match Path::new(evidence).try_exists() {
        Ok(v) => {
            if v {
                let file = File::open(evidence).unwrap();
                let reader = BufReader::new(&file);
                reader
                    .lines()
                    .map(|l| l.unwrap())
                    .collect::<Vec<String>>()
                    .join(" ")
            } else {
                evidence.to_str().unwrap().to_string()
            }
        }
        Err(e) => panic!("Error while checking if evidence file exists or not: {}", e),
    }
}

/// Reads the problem in `path`, and the weights of its values (`weights[d][v]` for the value `v`
/// of the distribution `d`, in the order of the file). The format is recognised from the first
/// line: DIMACS for `p cnf`, UAI for `BAYES` and a probabilistic graph for `DIRECTED` or
/// `UNDIRECTED`. `query` is the evidence of a DIMACS or UAI file, or the source and target of a
/// probabilistic graph; it is either the query itself or the path of a file holding it.
///
/// # Errors
///
/// [`Error::Io`] if the file cannot be opened, and [`Error::InvalidProblem`] if the problem it
/// describes is not one the solver can handle: a distribution without value, a clause that is not
/// Horn, or a weight that is negative or not finite. A malformed file panics for now.
pub fn read_problem(path: impl AsRef<Path>, query: Option<&str>) -> Result<(Problem, Weights)> {
    let path = path.as_ref();
    File::open(path).map_err(|e| Error::io("read the problem", path, e))?;
    parser_from_input(path.to_path_buf(), query.map(OsString::from)).problem_from_file()
}

/// Builds the problem with the given distributions and clauses (see [`ProblemBuilder`] for the
/// encoding), and checks the weights of the distributions
fn create_problem(
    distributions: &[Vec<f64>],
    clauses: &[Vec<isize>],
) -> Result<(Problem, Weights)> {
    let mut builder = ProblemBuilder::new();
    for (d, weights) in distributions.iter().enumerate() {
        if let Some(w) = weights.iter().find(|w| !w.is_finite()) {
            return Err(Error::invalid_problem(format!(
                "distribution {d} has a weight that is not finite ({w})"
            )));
        }
        if let Some(w) = weights.iter().find(|w| **w < 0.0) {
            return Err(Error::invalid_problem(format!(
                "distribution {d} has a negative weight ({w})"
            )));
        }
        builder.add_distribution(weights.len())?;
    }
    for clause in clauses.iter() {
        builder.add_clause(clause.clone())?;
    }
    Ok((builder.build(), distributions.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(result: Result<(Problem, Weights)>) -> String {
        match result {
            Err(Error::InvalidProblem(message)) => message,
            other => panic!("unexpected result {other:?}"),
        }
    }

    #[test]
    fn invalid_weights_are_refused_with_their_distribution() {
        let clauses = [vec![-1]];
        assert_eq!(
            "distribution 1 has a negative weight (-0.5)",
            message(create_problem(&[vec![1.0], vec![1.5, -0.5]], &clauses))
        );
        assert_eq!(
            "distribution 0 has a weight that is not finite (NaN)",
            message(create_problem(&[vec![f64::NAN, 0.5]], &clauses))
        );
        assert_eq!(
            "distribution 0 has a weight that is not finite (inf)",
            message(create_problem(&[vec![f64::INFINITY]], &clauses))
        );
    }

    #[test]
    fn the_weights_are_given_back_in_the_order_of_the_file() {
        let (problem, weights) =
            create_problem(&[vec![0.2, 0.8], vec![0.0, 1.0]], &[vec![3, -1]]).unwrap();
        assert_eq!(vec![2, 2], problem.domain_sizes());
        assert_eq!(vec![vec![0.2, 0.8], vec![0.0, 1.0]], weights);
    }

    #[test]
    fn a_dimacs_file_gives_its_problem_and_weights() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/instances/bayesian_networks/asia_xray_true.cnf"
        );
        let (problem, weights) = read_problem(path, None).unwrap();
        assert_eq!(
            problem.domain_sizes(),
            weights.iter().map(Vec::len).collect::<Vec<_>>()
        );
        assert_eq!(problem.number_distributions(), weights.len());
    }
}
