//! Command line for solving one problem, for development: the baseline and perf scripts run it.
//!
//! ```text
//! cargo run --release -p schlandals-io --example solve -- -i tests/instances/bayesian_networks/asia_xray_true.cnf
//! cargo run --release -p schlandals-io --example solve -- -i net.graph --query "58 61" -e 0.1 --data-log run.jsonl
//! ```
//!
//! Prints the bounds and the estimate on one line; the statistics of the run go to the data log.

use clap::{Parser, ValueEnum};
use schlandals::compilation::{self, Compilation, CompilationConfig};
use schlandals::modelling::Labels;
use schlandals::search::{self, Branching, Caching, SearchConfig};
use schlandals::semiring::LogProbability;
use std::path::PathBuf;
use std::sync::Arc;

/// The branching heuristics, named on the command line
#[derive(Clone, Copy, ValueEnum)]
// The variants give the names on the command line, which are those of `Branching`.
#[allow(clippy::enum_variant_names)]
enum BranchingArg {
    MinInDegree,
    MinOutDegree,
    MinDomain,
    MinMaxOccurrences,
}

impl From<BranchingArg> for Branching {
    fn from(arg: BranchingArg) -> Self {
        match arg {
            BranchingArg::MinInDegree => Branching::MinInDegree,
            BranchingArg::MinOutDegree => Branching::MinOutDegree,
            BranchingArg::MinDomain => Branching::MinDomain,
            BranchingArg::MinMaxOccurrences => Branching::MinMaxOccurrences,
        }
    }
}

/// The caching strategies, named on the command line
#[derive(Clone, Copy, ValueEnum)]
enum CachingArg {
    Hybrid,
    OmitBinary,
    OmitImplicit,
}

impl From<CachingArg> for Caching {
    fn from(arg: CachingArg) -> Self {
        match arg {
            CachingArg::Hybrid => Caching::Hybrid,
            CachingArg::OmitBinary => Caching::OmitBinary,
            CachingArg::OmitImplicit => Caching::OmitImplicit,
        }
    }
}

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
    #[arg(short, long, value_enum, default_value_t = BranchingArg::MinInDegree)]
    branching: BranchingArg,
    /// How the sub-problems are identified in the cache
    #[arg(short, long, value_enum, default_value_t = CachingArg::Hybrid)]
    caching: CachingArg,
    /// Stop when the estimate is within a factor 1 + epsilon of the probability
    #[arg(short, long, default_value_t = 0.0)]
    epsilon: f64,
    /// Time limit, in seconds
    #[arg(short, long)]
    timeout: Option<u64>,
    /// Memory limit, in megabytes (not applied when compiling)
    #[arg(short, long)]
    memory: Option<u64>,
    /// Use limited discrepancy search
    #[arg(long)]
    lds: bool,
    /// Approximate the sub-problems
    #[arg(long)]
    approx_subproblems: bool,
    /// Compile arithmetic circuits and evaluate them, instead of searching: the exact circuit, or
    /// those of a lower and an upper bound when the compilation is stopped before the end
    #[arg(long)]
    compile: bool,
    /// With --compile, write the circuit to this file in the DOT language of Graphviz (with
    /// bounds, the lower one; the upper one goes to the same name with the extension upper.dot)
    #[arg(long)]
    dot: Option<PathBuf>,
    /// Record the statistics of the run to this file, as JSON lines
    #[arg(long)]
    data_log: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if let Some(path) = &cli.data_log {
        schlandals::diagnostics::enable(path)?;
    }
    let (problem, weights) = schlandals_io::read_problem(&cli.input, cli.query.as_deref())?;
    let labels = Labels::<LogProbability>::from_weights(&problem, &weights)?;
    let problem = Arc::new(problem);
    if cli.compile {
        let mut config = CompilationConfig::default()
            .with_branching(cli.branching.into())
            .with_caching(cli.caching.into())
            .with_epsilon(cli.epsilon)
            .with_lds(cli.lds)
            .with_approximate_subproblems(cli.approx_subproblems);
        if let Some(seconds) = cli.timeout {
            config = config.with_time_limit(seconds);
        }
        let compilation = compilation::compile(&problem, &labels, &config)?;
        schlandals::diagnostics::disable();
        match &compilation {
            Compilation::Exact(circuit) => {
                if let Some(path) = &cli.dot {
                    std::fs::write(path, circuit.to_dot())?;
                }
                println!(
                    "value {} | nodes {}",
                    circuit.value().to_linear(),
                    circuit.number_nodes()
                );
            }
            Compilation::Bounds { lower, upper } => {
                if let Some(path) = &cli.dot {
                    std::fs::write(path, lower.to_dot())?;
                    std::fs::write(path.with_extension("upper.dot"), upper.to_dot())?;
                }
                println!(
                    "lower bound {} | upper bound {} | nodes {} and {}",
                    lower.value().to_linear_down(),
                    upper.value().to_linear_up(),
                    lower.number_nodes(),
                    upper.number_nodes()
                );
            }
            _ => unreachable!("a compilation is exact or bounded"),
        }
        return Ok(());
    }
    let solution = {
        let mut config = SearchConfig::default()
            .with_branching(cli.branching.into())
            .with_caching(cli.caching.into())
            .with_epsilon(cli.epsilon)
            .with_lds(cli.lds)
            .with_approximate_subproblems(cli.approx_subproblems);
        if let Some(seconds) = cli.timeout {
            config = config.with_time_limit(seconds);
        }
        if let Some(megabytes) = cli.memory {
            config = config.with_memory_limit(megabytes);
        }
        search::solve(&problem, &labels, &config)?
    };
    schlandals::diagnostics::disable();
    println!(
        "lower bound {} | upper bound {} | estimate {}",
        solution.lower_bound(),
        solution.upper_bound(),
        solution.estimate()
    );
    Ok(())
}
