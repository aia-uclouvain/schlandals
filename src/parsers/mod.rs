pub mod cnf;
pub mod pg;
pub mod uai;

use crate::modelling::builder::{ModelError, ProblemBuilder};
use crate::modelling::problem::Problem;
use malachite::rational::Rational;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use cnf::*;
use pg::*;
use uai::*;

pub trait Parser {
    fn problem_from_file(&self) -> Problem;
    fn distributions_from_file(&self) -> Vec<Vec<Rational>>;
    fn clauses_from_file(&self) -> Vec<Vec<isize>>;
}

pub fn parser_from_input(
    filepath: PathBuf,
    evidence: Option<OsString>,
) -> Box<dyn Parser + 'static> {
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

pub fn evidence_from_os_string(evidence: &OsString) -> String {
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

/// Builds the problem with the given distributions and clauses (see
/// `crate::modelling::builder::ProblemBuilder` for the encoding).
pub fn create_problem(
    distributions: &[Vec<Rational>],
    clauses: &[Vec<isize>],
) -> Result<Problem, ModelError> {
    let mut builder = ProblemBuilder::new();
    for distribution in distributions.iter() {
        builder.add_distribution(distribution.clone())?;
    }
    for clause in clauses.iter() {
        builder.add_clause(clause.clone())?;
    }
    Ok(builder.build())
}
