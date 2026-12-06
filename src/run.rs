//! The entry points used by the binary and the Python bindings: solve a problem read from a file,
//! solve a problem given as distributions and clauses, and learn distributions from queries.

use crate::args::Args;
use crate::caching::CachingScheme;
use crate::common::rational;
use crate::components::ComponentExtractor;
use crate::learner::Learner;
use crate::parsers::{create_problem, parser_from_input};
use crate::propagator::Propagator;
use crate::search_state::SearchState;
use crate::solver::{GenericSolver, SolverParameters, generic_solver};
use malachite::rational::Rational;
use std::fs::File;
use std::io::Write;

pub fn solve(args: Args) -> f64 {
    let parser = parser_from_input(args.input().clone(), args.query().clone());
    let problem = parser.problem_from_file();
    let mut state = SearchState::new(&problem);
    let propagator = Propagator::new(&mut state);
    let caching_scheme = CachingScheme::new(args.caching());
    let component_extractor = ComponentExtractor::new(&problem, caching_scheme, &mut state);
    let solver = generic_solver(problem, state, component_extractor, propagator, &args);
    let parameters = SolverParameters::new(&args);
    let solution = if !args.compile() {
        match solver {
            GenericSolver::Search(mut solver) => solver.search(&parameters),
            GenericSolver::LogSearch(mut solver) => solver.search(&parameters),
            _ => panic!("Non-search solver used in search"),
        }
    } else {
        let mut ac = match solver {
            GenericSolver::Compiler(mut solver) => solver.compile(&parameters),
            GenericSolver::LogCompiler(mut solver) => solver.compile(&parameters),
            _ => panic!("Non compile solver used in compilation"),
        };
        ac.evaluate();
        if let Some(f) = args.dotfile() {
            let out = ac.as_graphviz();
            let mut outfile = File::create(f).unwrap();
            match outfile.write_all(out.as_bytes()) {
                Ok(_) => (),
                Err(e) => println!("Could not write the circuit into the dot file: {:?}", e),
            }
        }
        ac.solution()
    };
    if !args.statistics() {
        solution.print();
    }
    solution.to_f64()
}

pub fn pysearch(args: Args, distributions: &[Vec<f64>], clauses: &[Vec<isize>]) -> (f64, f64) {
    let distributions_rational = distributions
        .iter()
        .map(|d| d.iter().map(|f| rational(*f)).collect::<Vec<Rational>>())
        .collect::<Vec<Vec<Rational>>>();
    let problem = create_problem(&distributions_rational, clauses)
        .unwrap_or_else(|e| panic!("invalid problem: {e}"));
    let mut state = SearchState::new(&problem);
    let propagator = Propagator::new(&mut state);
    let caching_scheme = CachingScheme::new(args.caching());
    let component_extractor = ComponentExtractor::new(&problem, caching_scheme, &mut state);
    let solver = generic_solver(problem, state, component_extractor, propagator, &args);
    let parameters = SolverParameters::new(&args);
    let solution = match solver {
        GenericSolver::Search(mut solver) => solver.search(&parameters),
        GenericSolver::LogSearch(mut solver) => solver.search(&parameters),
        _ => panic!("Non search solver used in search"),
    };
    if !args.statistics() {
        solution.print();
    }
    solution.bounds()
}

pub fn learn(args: Args) {
    let input = args.input().clone();
    if args.statistics() {
        let mut learner = Learner::<true>::new(input, &args);
        learner.train(&args);
    } else {
        let mut learner = Learner::<false>::new(input, &args);
        learner.train(&args);
    };
}
