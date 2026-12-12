//! Command line for solving one problem, for development: the baseline and perf scripts run it.
//!
//! ```text
//! cargo run --release -p schlandals-io --example solve -- -i tests/instances/bayesian_networks/asia_xray_true.cnf
//! cargo run --release -p schlandals-io --example solve -- -i net.graph --query "58 61" -e 0.1 --data-log run.jsonl
//! cargo run --release -p schlandals-io --example solve -- -i net.graph --query "58 61" --semiring max --compile
//! ```
//!
//! Prints the bounds and the estimate on one line; the statistics of the run go to the data log.
//! With `--semiring max`, the bounds are on the weight of the most probable model, and a
//! compilation also prints the model decoded from its lower circuit (the value of each
//! distribution, numbered from 0). With `--compile --circuit-repeat N`, the circuit is also
//! evaluated and its outside values computed N times, for the perf script, and the mean time of
//! each is printed.

use clap::{Parser, ValueEnum};
use schlandals::compilation::{self, ArithmeticCircuit, Compilation, CompilationConfig};
use schlandals::modelling::{Labels, Problem};
use schlandals::search::{self, Branching, Caching, SearchConfig};
use schlandals::semiring::{LogProbability, MaxLogProbability, Semiring};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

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

/// The semiring the problem is counted in
#[derive(Clone, Copy, ValueEnum)]
enum SemiringArg {
    /// The probability of the query
    Probability,
    /// The weight of the most probable model of the query
    Max,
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
    /// The semiring the problem is counted in
    #[arg(long, value_enum, default_value_t = SemiringArg::Probability)]
    semiring: SemiringArg,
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
    /// Learn a clause at each conflict of the propagation
    #[arg(long)]
    clause_learning: bool,
    /// Compile arithmetic circuits and evaluate them, instead of searching: the exact circuit, or
    /// those of a lower and an upper bound when the compilation is stopped before the end
    #[arg(long)]
    compile: bool,
    /// With --compile, write the circuit to this file in the DOT language of Graphviz (with
    /// bounds, the lower one; the upper one goes to the same name with the extension upper.dot)
    #[arg(long)]
    dot: Option<PathBuf>,
    /// With --compile, evaluate the circuit and compute its outside values this many times
    /// (with bounds, those of the lower one), and print the mean time of each: a benchmark of the
    /// circuits for the perf script
    #[arg(long, default_value_t = 0)]
    circuit_repeat: u32,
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
    let problem = Arc::new(problem);
    match cli.semiring {
        SemiringArg::Probability => probability(&cli, &problem, &weights),
        SemiringArg::Max => most_probable_model(&cli, &problem, &weights),
    }
}

/// The settings of a compilation given on the command line
fn compilation_config(cli: &Cli) -> CompilationConfig {
    let mut config = CompilationConfig::default()
        .with_branching(cli.branching.into())
        .with_caching(cli.caching.into())
        .with_epsilon(cli.epsilon)
        .with_lds(cli.lds)
        .with_approximate_subproblems(cli.approx_subproblems)
        .with_clause_learning(cli.clause_learning);
    if let Some(seconds) = cli.timeout {
        config = config.with_time_limit(seconds);
    }
    config
}

/// The settings of a search given on the command line
fn search_config(cli: &Cli) -> SearchConfig {
    let mut config = SearchConfig::default()
        .with_branching(cli.branching.into())
        .with_caching(cli.caching.into())
        .with_epsilon(cli.epsilon)
        .with_lds(cli.lds)
        .with_approximate_subproblems(cli.approx_subproblems)
        .with_clause_learning(cli.clause_learning);
    if let Some(seconds) = cli.timeout {
        config = config.with_time_limit(seconds);
    }
    if let Some(megabytes) = cli.memory {
        config = config.with_memory_limit(megabytes);
    }
    config
}

/// Writes the circuits of `compilation` to the DOT file of the command line, if any
fn write_dot<S: Semiring>(cli: &Cli, compilation: &Compilation<S>) -> std::io::Result<()> {
    if let Some(path) = &cli.dot {
        std::fs::write(path, compilation.lower().to_dot())?;
        if let Compilation::Bounds { upper, .. } = compilation {
            std::fs::write(path.with_extension("upper.dot"), upper.to_dot())?;
        }
    }
    Ok(())
}

/// Evaluates `circuit` and computes its outside values `repeat` times each, and prints the mean
/// time of each
fn benchmark_circuit(
    circuit: &ArithmeticCircuit<LogProbability>,
    labels: &Labels<LogProbability>,
    repeat: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    repeat_evaluate(circuit, labels, repeat)?;
    let evaluate = start.elapsed() / repeat;
    let start = Instant::now();
    repeat_outside(circuit, labels, repeat)?;
    let outside = start.elapsed() / repeat;
    println!(
        "evaluate {:.6}s | outside {:.6}s",
        evaluate.as_secs_f64(),
        outside.as_secs_f64()
    );
    Ok(())
}

// Not inlined, so that the perf script finds their instruction counts under these names

#[inline(never)]
fn repeat_evaluate(
    circuit: &ArithmeticCircuit<LogProbability>,
    labels: &Labels<LogProbability>,
    repeat: u32,
) -> schlandals::Result<()> {
    for _ in 0..repeat {
        std::hint::black_box(circuit.evaluate(labels)?);
    }
    Ok(())
}

#[inline(never)]
fn repeat_outside(
    circuit: &ArithmeticCircuit<LogProbability>,
    labels: &Labels<LogProbability>,
    repeat: u32,
) -> schlandals::Result<()> {
    for _ in 0..repeat {
        std::hint::black_box(circuit.outside(labels)?);
    }
    Ok(())
}

/// Bounds on the probability of the problem
fn probability(
    cli: &Cli,
    problem: &Arc<Problem>,
    weights: &[Vec<f64>],
) -> Result<(), Box<dyn std::error::Error>> {
    let labels = Labels::<LogProbability>::from_weights(problem, weights)?;
    if cli.compile {
        let compilation = compilation::compile(problem, &labels, &compilation_config(cli))?;
        schlandals::diagnostics::disable();
        write_dot(cli, &compilation)?;
        match &compilation {
            Compilation::Exact(circuit) => println!(
                "value {} | nodes {}",
                circuit.value().to_linear(),
                circuit.number_nodes()
            ),
            Compilation::Bounds { lower, upper } => println!(
                "lower bound {} | upper bound {} | nodes {} and {}",
                lower.value().to_linear_down(),
                upper.value().to_linear_up(),
                lower.number_nodes(),
                upper.number_nodes()
            ),
            _ => unreachable!("a compilation is exact or bounded"),
        }
        if cli.circuit_repeat > 0 {
            benchmark_circuit(compilation.lower(), &labels, cli.circuit_repeat)?;
        }
        return Ok(());
    }
    let solution = search::solve(problem, &labels, &search_config(cli))?;
    schlandals::diagnostics::disable();
    println!(
        "lower bound {} | upper bound {} | estimate {}",
        solution.lower_bound(),
        solution.upper_bound(),
        solution.estimate()
    );
    Ok(())
}

/// Bounds on the weight of the most probable model, and, when compiling, a model of the lower
/// bound
fn most_probable_model(
    cli: &Cli,
    problem: &Arc<Problem>,
    weights: &[Vec<f64>],
) -> Result<(), Box<dyn std::error::Error>> {
    let labels = Labels::<MaxLogProbability>::from_weights(problem, weights)?;
    let weight = |x: &MaxLogProbability| x.ln().exp();
    if cli.compile {
        let compilation = compilation::compile(problem, &labels, &compilation_config(cli))?;
        schlandals::diagnostics::disable();
        write_dot(cli, &compilation)?;
        println!(
            "lower bound {} | upper bound {} | model {:?}",
            weight(compilation.lower().value()),
            weight(compilation.upper().value()),
            compilation.best_model(&labels)?
        );
        return Ok(());
    }
    let solution = search::solve(problem, &labels, &search_config(cli))?;
    schlandals::diagnostics::disable();
    println!(
        "lower bound {} | upper bound {}",
        weight(solution.lower()),
        weight(solution.upper())
    );
    Ok(())
}
