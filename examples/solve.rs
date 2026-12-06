//! Command line for solving one problem, for development: the baseline and perf scripts run it.
//!
//! ```text
//! cargo run --release --example solve -- -i tests/instances/bayesian_networks/asia_xray_true.cnf
//! cargo run --release --example solve -- -i net.graph --query "58 61" -e 0.1 --data-log run.jsonl
//! ```
//!
//! Prints the bounds and the estimate on one line; the statistics of the run go to the data log.

use clap::Parser;
use schlandals::search::{self, Branching, Caching, SearchConfig};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(about = "Solve one problem with schlandals")]
struct Cli {
    /// The problem: a .cnf, .uai or .graph file
    #[arg(short, long)]
    input: PathBuf,
    /// The query, for the formats that need one (a file, or the query itself)
    #[arg(long)]
    query: Option<String>,
    /// The branching heuristic
    #[arg(short, long, value_enum, default_value_t = Branching::MinInDegree)]
    branching: Branching,
    /// How the sub-problems are identified in the cache
    #[arg(short, long, value_enum, default_value_t = Caching::Hybrid)]
    caching: Caching,
    /// Stop when the estimate is within a factor 1 + epsilon of the probability
    #[arg(short, long, default_value_t = 0.0)]
    epsilon: f64,
    /// Time limit, in seconds
    #[arg(short, long)]
    timeout: Option<u64>,
    /// Memory limit, in megabytes
    #[arg(short, long)]
    memory: Option<u64>,
    /// Use limited discrepancy search
    #[arg(long)]
    lds: bool,
    /// Approximate the sub-problems
    #[arg(long)]
    approx_subproblems: bool,
    /// Compile an arithmetic circuit during the search
    #[arg(long)]
    compile: bool,
    /// Record the statistics of the run to this file, as JSON lines
    #[arg(long)]
    data_log: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if let Some(path) = &cli.data_log {
        schlandals::diagnostics::enable(path)?;
    }
    let problem = Arc::new(schlandals::read_problem(&cli.input, cli.query.as_deref())?);
    let mut config = SearchConfig::default()
        .with_branching(cli.branching)
        .with_caching(cli.caching)
        .with_epsilon(cli.epsilon)
        .with_lds(cli.lds)
        .with_approximate_subproblems(cli.approx_subproblems)
        .with_compilation(cli.compile);
    if let Some(seconds) = cli.timeout {
        config = config.with_time_limit(seconds);
    }
    if let Some(megabytes) = cli.memory {
        config = config.with_memory_limit(megabytes);
    }
    let solution = search::solve(&problem, &config)?;
    schlandals::diagnostics::disable();
    println!(
        "lower bound {} | upper bound {} | estimate {}",
        solution.lower_bound(),
        solution.upper_bound(),
        solution.estimate()
    );
    Ok(())
}
