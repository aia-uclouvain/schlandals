//! Command line for learning the weights of a problem from queries, for development.
//!
//! ```text
//! cargo run --release --example learn -- -i net.graph --queries train.csv --epochs 100
//! ```
//!
//! The queries are a CSV file with a header line, then one `query,probability` line per query;
//! each query is read with the problem file, as `read_problem(input, Some(query))` does (for a
//! graph, the query names the source and target nodes; for a .cnf file it may be empty). Prints
//! the learned weights, one distribution per line, and, with `--test`, the probability of each
//! test query with them; the epochs go to the data log.

use clap::{Parser, ValueEnum};
use schlandals::compilation::CompilationConfig;
use schlandals::learning::{self, Initialisation, LearningConfig, Loss};
use schlandals::modelling::Problem;
use schlandals::search::{self, SearchConfig};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The losses, named on the command line
#[derive(Clone, Copy, ValueEnum)]
enum LossArg {
    Mae,
    Mse,
}

#[derive(Parser)]
#[command(about = "Learn the weights of a problem with schlandals")]
struct Cli {
    /// The problem: a .cnf, .uai or .graph file
    #[arg(short, long)]
    input: PathBuf,
    /// The training queries: a CSV file of `query,probability` lines after a header
    #[arg(long)]
    queries: PathBuf,
    /// Test queries, in the same format, solved with the learned weights
    #[arg(long)]
    test: Option<PathBuf>,
    /// Number of epochs
    #[arg(long, default_value_t = 6000)]
    epochs: usize,
    /// Learning rate
    #[arg(long, default_value_t = 0.3)]
    lr: f64,
    /// The factor applied to the learning rate every `--lr-every` epochs
    #[arg(long, default_value_t = 0.75)]
    lr_drop: f64,
    /// The period of the decay of the learning rate, in epochs
    #[arg(long, default_value_t = 100)]
    lr_every: usize,
    /// The loss
    #[arg(long, value_enum, default_value_t = LossArg::Mae)]
    loss: LossArg,
    /// Start from uniform distributions instead of the weights of the problem
    #[arg(long)]
    uniform: bool,
    /// Time limit of the compilation of each query, in seconds: a query stopped by it is
    /// learned from a lower- and an upper-bound circuit
    #[arg(long)]
    compile_timeout: Option<u64>,
    /// Compile the queries with limited discrepancy search, until their bounds are within
    /// `--epsilon`
    #[arg(long)]
    lds: bool,
    /// Compile the queries with approximated sub-problems, within `--epsilon`
    #[arg(long)]
    approx_subproblems: bool,
    /// The precision of the bounds of the compilations, with `--lds` or `--approx-subproblems`
    #[arg(short, long, default_value_t = 0.0)]
    epsilon: f64,
    /// Time limit of the training, in seconds
    #[arg(short, long)]
    timeout: Option<u64>,
    /// Number of threads of the worker pool
    #[arg(short, long)]
    jobs: Option<usize>,
    /// Record the statistics of the run to this file, as JSON lines
    #[arg(long)]
    data_log: Option<PathBuf>,
}

/// The queries of a CSV file, and their probabilities
type Queries = (Vec<Arc<Problem>>, Vec<f64>);

/// The queries of a CSV file and their probabilities, read with the problem file
fn read_queries(input: &Path, csv: &Path) -> Result<Queries, Box<dyn std::error::Error>> {
    let mut queries = vec![];
    let mut targets = vec![];
    let content = std::fs::read_to_string(csv)?;
    for (number, line) in content.lines().enumerate().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let (query, probability) = line.rsplit_once(',').ok_or_else(|| {
            format!(
                "{}:{}: expected `query,probability`",
                csv.display(),
                number + 1
            )
        })?;
        queries.push(Arc::new(schlandals::read_problem(input, Some(query))?));
        targets.push(probability.trim().parse::<f64>()?);
    }
    Ok((queries, targets))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if let Some(jobs) = cli.jobs {
        schlandals::set_num_threads(jobs);
    }
    if let Some(path) = &cli.data_log {
        schlandals::diagnostics::enable(path)?;
    }
    let (queries, targets) = read_queries(&cli.input, &cli.queries)?;
    let mut compilation = CompilationConfig::default()
        .with_epsilon(cli.epsilon)
        .with_lds(cli.lds)
        .with_approximate_subproblems(cli.approx_subproblems);
    if let Some(seconds) = cli.compile_timeout {
        compilation = compilation.with_time_limit(seconds);
    }
    let mut config = LearningConfig::default()
        .with_compilation(compilation)
        .with_epochs(cli.epochs)
        .with_learning_rate(cli.lr)
        .with_learning_rate_decay(cli.lr_drop, cli.lr_every)
        .with_loss(match cli.loss {
            LossArg::Mae => Loss::MAE,
            LossArg::Mse => Loss::MSE,
        });
    if cli.uniform {
        config = config.with_initialisation(Initialisation::Uniform);
    }
    if let Some(seconds) = cli.timeout {
        config = config.with_time_limit(seconds);
    }
    let learned = learning::train(&queries, &targets, &config)?;
    println!(
        "{} epochs ({:?}), loss {}",
        learned.epochs(),
        learned.stop(),
        learned.loss()
    );
    for weights in learned.weights() {
        println!("{weights:?}");
    }
    if let Some(test) = &cli.test {
        let (queries, targets) = read_queries(&cli.input, test)?;
        for (query, target) in queries.iter().zip(targets) {
            let problem = Arc::new(query.with_weights(learned.weights())?);
            let solution = search::solve(&problem, &SearchConfig::default())?;
            println!("test: expected {target}, got {}", solution.estimate());
        }
    }
    schlandals::diagnostics::disable();
    Ok(())
}
