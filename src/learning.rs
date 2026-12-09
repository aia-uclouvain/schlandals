//! Learning the weights of the distributions from queries whose probability is known.
//!
//! # Meaning
//!
//! The queries are problems over the same distributions (the same number of distributions, with
//! the same number of values), each with a target probability. [`train`] looks for the weights
//! that make the probability of each query close to its target:
//!
//! 1. Each query is compiled into an arithmetic circuit ([`crate::compilation`]), whose leaves are
//!    the weights of the distributions; or, when its compilation stops before the end, into a
//!    lower- and an upper-bound circuit (see below). The probability of a query for other weights
//!    is then an evaluation of its circuits, not a new search.
//! 2. The weights $p_{d1}, p_{d2}, \dots$ of distribution $d$ are the softmax of parameters
//!    $\theta_{d1}, \theta_{d2}, \dots$:
//!    $p_{dv} = \exp(\theta_{dv}) / \sum_w \exp(\theta_{dw})$, so they stay a probability
//!    distribution whatever the parameters. The parameters start at the logarithms of the weights of the first query
//!    ([`Initialisation::FromProblem`]), whose softmax is these weights normalised, or at 0
//!    ([`Initialisation::Uniform`]).
//! 3. Each epoch evaluates the circuits, computes the loss of each query and its gradient with
//!    respect to the parameters (back-propagation through the circuit, then through the softmax),
//!    and takes one gradient step on the sum of the losses.
//! 4. The training stops after the number of epochs, when the mean loss is below a threshold,
//!    when it changed by less than a delta for a number of epochs in a row, or at the time limit
//!    ([`Stop`]).
//!
//! The learned weights can be put in a problem with [`Problem::with_weights`], to evaluate other
//! queries with [`crate::search::solve`]. Each epoch is recorded in the data log when one is
//! enabled ([`crate::diagnostics`]): a `train_epoch` event (`epoch`, `learning_rate`, `loss` the
//! mean loss, `losses` and `predictions` per query, the mean of the two bounds for a bounded
//! query, `elapsed_s`) and a `learning_end` event at the
//! end (`epochs`, `reason`, `loss`, `elapsed_s`).
//!
//! The circuits are compiled and evaluated on the worker pool ([`crate::parallel`]). The result
//! does not depend on the number of threads: the circuits are evaluated independently and the
//! gradients are summed in the order of the queries.
//!
//! # Derivation of the gradient
//!
//! For a query $q$ with circuit value $f_q$ and target $t_q$, the loss is
//! $L = \sum_q \ell(f_q, t_q)$, with $\ell^{\prime}$ its derivative in $f_q$: $2 (f_q - t_q)$ for
//! [`Loss::MSE`], the sign of $f_q - t_q$ for [`Loss::MAE`]. The parameters reach $f_q$ only
//! through the leaves $p_{dv}$ of the circuit, and $\theta_{dk}$ only through the weights of its
//! own distribution $d$, so the chain rule gives
//!
//! $$\frac{\partial L}{\partial \theta_{dk}} = \sum_q \ell^{\prime}(f_q, t_q) \sum_v
//! \frac{\partial f_q}{\partial p_{dv}} \frac{\partial p_{dv}}{\partial \theta_{dk}}.$$
//!
//! - $\partial f_q / \partial p_{dv}$ is the gradient of the circuit of the query, computed in
//!   two passes over it ([`crate::ac::ArithmeticCircuit::gradient`], derived in [`crate::ac`]).
//! - $\partial p_{dv} / \partial \theta_{dk} = p_{dv} (\delta_{vk} - p_{dk})$. With
//!   $Z = \sum_w \exp(\theta_{dw})$, so that $p_{dv} = \exp(\theta_{dv}) / Z$ and
//!   $\partial Z / \partial \theta_{dk} = \exp(\theta_{dk})$, the quotient rule gives
//!   $$\frac{\partial p_{dv}}{\partial \theta_{dk}} =
//!   \frac{\delta_{vk} \exp(\theta_{dv}) Z - \exp(\theta_{dv}) \exp(\theta_{dk})}{Z^2} =
//!   p_{dv} \delta_{vk} - p_{dv} p_{dk}.$$
//!
//! Summing over the values $v$ of $d$,
//! $$\sum_v \frac{\partial f_q}{\partial p_{dv}} p_{dv} (\delta_{vk} - p_{dk})
//!   = A_k - p_{dk} \sum_v A_v, \qquad A_v = p_{dv} \frac{\partial f_q}{\partial p_{dv}}.$$
//!
//! **Computed without underflow.** The circuits run in log space (see [`crate::ac`]): $f_q$ and
//! its derivatives may be far below the smallest `f64`, as may $A_v$. Dividing by $f_q$ gives
//! $\mu_v = A_v / f_q$, the share of the models that choose $v$ (at most 1 for an exact
//! circuit), computed from the logarithms as
//! $\mu_v = \exp\big(\ln p_{dv} + \ln \partial f_q / \partial p_{dv} - \ln f_q\big)$. Then
//! $$\frac{\partial L}{\partial \theta_{dk}} = \sum_q \ell^{\prime}(f_q, t_q) \thinspace f_q
//!   \Big(\mu_k - p_{dk} \sum_v \mu_v\Big):$$
//! only the factor $\ell^{\prime} f_q$ can be small, and then the gradient is small too. The
//! leaves are $\ln p_{dv} = \theta_{dv} - \ln \sum_w e^{\theta_{dw}}$ (the log-softmax), so a
//! weight far below the others is tiny rather than 0.
//!
//! # Queries compiled with bounds
//!
//! When the compilation of a query stops before the end (see [`CompilationConfig`]), the query
//! has a lower-bound circuit $f_q^{lb}$ and an upper-bound one $f_q^{ub}$ in place of $f_q$
//! ([`Compilation::Bounds`]). Its loss is the mean of the losses of its two bounds (Eq. 6 of
//! Dierckx, Dubray and Nijssen, "Learning from Logical Constraints with Lower- and Upper-Bound
//! Arithmetic Circuits", IJCAI 2025):
//! $$\tfrac12 \thinspace \ell(f_q^{lb}, t_q) + \tfrac12 \thinspace \ell(f_q^{ub}, t_q).$$
//! So a bounded query counts once, as an exact one does. Its gradient is the mean of the
//! gradients through each circuit, computed as above, and its prediction in the data log is the
//! mean of the two bounds.
//!
//! **The gradients of the bounds bound the gradient** (Theorem 1 of the paper, for distributions
//! with any number of values). For a distribution $d$, write $P_v = \partial f / \partial p_{dv}$
//! for the circuit of the models, and $P_v^{lb}$, $P_v^{ub}$ for the two bound circuits.
//! [`crate::compilation`] shows that $P_v^{lb} \le P_v \le P_v^{ub}$ for every value and any
//! non-negative weights. Through the softmax, as above,
//! $$\frac{\partial f}{\partial \theta_{dk}} = \sum_v P_v \thinspace p_{dv} (\delta_{vk} - p_{dk})
//!   = p_{dk} \Big(P_k - \sum_v p_{dv} P_v\Big)
//!   = p_{dk} \sum_{v \ne k} p_{dv} \big(P_k - P_v\big).$$
//! The last step writes $P_k = \sum_v p_{dv} P_k$, as the weights of $d$ sum to 1, and drops the
//! term $v = k$, which is 0. In each term the coefficient $p_{dk} p_{dv}$ is non-negative, $P_k$
//! comes with a plus and $P_v$ with a minus, so
//! $$p_{dk} \sum_{v \ne k} p_{dv} \big(P_k^{lb} - P_v^{ub}\big)
//!   \le \frac{\partial f}{\partial \theta_{dk}}
//!   \le p_{dk} \sum_{v \ne k} p_{dv} \big(P_k^{ub} - P_v^{lb}\big).$$
//! For a binary distribution with weights $w$ and $1 - w$, dividing by
//! $\partial w / \partial \theta_{d1} = w (1 - w)$ gives the statement of the paper:
//! $P_1^{lb} - P_0^{ub} \le \partial f / \partial w \le P_1^{ub} - P_0^{lb}$.
//!
//! Both bounds are linear in the derivatives, so the middle of the interval is the same
//! expression with $\bar P = (P^{lb} + P^{ub}) / 2$: the mean of the gradients of the two
//! circuits (Corollary 1 of the paper). The gradient of the loss of a bounded query weighs the two
//! circuits by $\ell^{\prime}(f_q^{lb}, t_q)$ and $\ell^{\prime}(f_q^{ub}, t_q)$, which differ, so
//! it is that middle only when the two factors are equal.
//!
//! # Design notes
//!
//! - **The parameters and the gradient are `f64`; the circuits are in log space.** The gradient
//!   with respect to the parameters has both signs, so it cannot be kept as a logarithm; the
//!   scaling by $f_q$ above keeps it from underflowing before the factor $\ell^{\prime} f_q$.
//! - **No test set in [`train`].** The learned weights go into the test queries with
//!   [`Problem::with_weights`] and these are solved like any problem, so a test set needs nothing
//!   specific to learning.
//! - **Plain gradient descent** with a step that decays every few epochs, as the solver had;
//!   other optimisers are in the backlog.
//!
//! # Example
//!
//! ```
//! use schlandals::learning::{self, LearningConfig, Loss};
//! use schlandals::modelling::ProblemBuilder;
//! use std::sync::Arc;
//!
//! // One distribution {1, 2} and the query "1 is false": its probability is P(2).
//! let mut builder = ProblemBuilder::new();
//! builder.add_distribution(vec![0.5, 0.5])?;
//! builder.add_clause(vec![-1])?;
//! let query = Arc::new(builder.build());
//!
//! let config = LearningConfig::default()
//!     .with_loss(Loss::MSE)
//!     .with_learning_rate(2.0)
//!     .with_epochs(500)
//!     .with_early_stopping(1e-8, 0.0, 1);
//! let learned = learning::train(&[query], &[0.8], &config)?;
//! assert!((learned.weights()[0][1] - 0.8).abs() < 1e-2);
//! # Ok::<(), schlandals::Error>(())
//! ```

use crate::compilation::{Compilation, CompilationConfig, compile};
use crate::diagnostics::data_log;
use crate::error::{Error, Result};
use crate::modelling::problem::Problem;
use crate::numeric::LogValue;
use crate::parallel::worker_pool;
use rayon::prelude::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use crate::common::Loss;

/// Where the parameters of the distributions start.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Initialisation {
    /// From the weights of the first query (normalised)
    FromProblem,
    /// From uniform distributions
    Uniform,
}

/// Why the training stopped.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Stop {
    /// All the epochs were run
    Epochs,
    /// The mean loss went below the threshold
    Threshold,
    /// The mean loss changed by less than the delta for `patience` epochs in a row
    Converged,
    /// The time limit was reached
    TimeLimit,
}

impl Stop {
    /// The name recorded in the `learning_end` event
    fn name(self) -> &'static str {
        match self {
            Stop::Epochs => "epochs",
            Stop::Threshold => "threshold",
            Stop::Converged => "converged",
            Stop::TimeLimit => "time_limit",
        }
    }
}

/// The settings of a training. Built from the default with the `with_*` methods:
/// `LearningConfig::default().with_epochs(100).with_loss(Loss::MSE)`. The defaults are those of
/// the solver's command line: 6000 epochs, a learning rate of 0.3 multiplied by 0.75 every 100
/// epochs, the [`Loss::MAE`] loss, early stopping below a mean loss of 1e-4 or after 5 epochs
/// whose mean loss changed by less than 1e-5, no time limit, [`Initialisation::FromProblem`], and
/// the default [`CompilationConfig`].
#[derive(Debug, Clone)]
pub struct LearningConfig {
    compilation: CompilationConfig,
    epochs: usize,
    learning_rate: f64,
    decay: f64,
    decay_every: usize,
    loss: Loss,
    threshold: f64,
    delta: f64,
    patience: usize,
    time_limit: u64,
    initialisation: Initialisation,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            compilation: CompilationConfig::default(),
            epochs: 6000,
            learning_rate: 0.3,
            decay: 0.75,
            decay_every: 100,
            loss: Loss::MAE,
            threshold: 1e-4,
            delta: 1e-5,
            patience: 5,
            time_limit: u64::MAX,
            initialisation: Initialisation::FromProblem,
        }
    }
}

impl LearningConfig {
    /// Compiles the queries with `compilation`. Its time limit applies to each query.
    pub fn with_compilation(mut self, compilation: CompilationConfig) -> Self {
        self.compilation = compilation;
        self
    }

    /// Runs at most `epochs` epochs (at least 1).
    pub fn with_epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// Starts with steps of `learning_rate` times the gradient (positive).
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Multiplies the learning rate by `factor` (positive) every `every` epochs (at least 1): at
    /// epoch $e$, counted from 0, it is
    /// $r \cdot f^{\lfloor (e + 1) / n \rfloor}$, with $r$ = `learning_rate`, $f$ = `factor` and
    /// $n$ = `every`.
    pub fn with_learning_rate_decay(mut self, factor: f64, every: usize) -> Self {
        self.decay = factor;
        self.decay_every = every;
        self
    }

    /// Minimises `loss`.
    pub fn with_loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Stops when the mean loss of an epoch is below `threshold`, or when it changed by less than
    /// `delta` from the previous epoch for `patience` epochs in a row (at least 1).
    pub fn with_early_stopping(mut self, threshold: f64, delta: f64, patience: usize) -> Self {
        self.threshold = threshold;
        self.delta = delta;
        self.patience = patience;
        self
    }

    /// Stops the training after `seconds` seconds, compilation included. Checked after each
    /// epoch.
    pub fn with_time_limit(mut self, seconds: u64) -> Self {
        self.time_limit = seconds;
        self
    }

    /// Starts the parameters as `initialisation` says.
    pub fn with_initialisation(mut self, initialisation: Initialisation) -> Self {
        self.initialisation = initialisation;
        self
    }

    /// Refuses the settings that no training accepts
    fn check(&self) -> Result<()> {
        let invalid = |message: String| Err(Error::invalid_argument(message));
        if self.epochs == 0 {
            return invalid("epochs: must be at least 1, got 0".to_string());
        }
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            return invalid(format!(
                "learning rate: must be a finite number above 0, got {}",
                self.learning_rate
            ));
        }
        if !(self.decay.is_finite() && self.decay > 0.0) || self.decay_every == 0 {
            return invalid(format!(
                "learning rate decay: the factor must be a finite number above 0 and the period \
                 at least 1, got {} every {}",
                self.decay, self.decay_every
            ));
        }
        if !(self.threshold.is_finite() && self.threshold >= 0.0)
            || !(self.delta.is_finite() && self.delta >= 0.0)
            || self.patience == 0
        {
            return invalid(format!(
                "early stopping: the threshold and the delta must be finite numbers at least 0 \
                 and the patience at least 1, got {}, {} and {}",
                self.threshold, self.delta, self.patience
            ));
        }
        self.compilation.check()
    }
}

/// The result of a training, from [`train`].
#[derive(Debug, Clone, PartialEq)]
pub struct Learned {
    weights: Vec<Vec<f64>>,
    epochs: usize,
    loss: f64,
    stop: Stop,
}

impl Learned {
    /// The learned weights: entry `d` holds the weights of the values of distribution `d`, in the
    /// order of the input, as [`Problem::with_weights`] takes them. Each distribution sums to 1.
    pub fn weights(&self) -> &[Vec<f64>] {
        &self.weights
    }

    /// The number of epochs run
    pub fn epochs(&self) -> usize {
        self.epochs
    }

    /// The mean loss of the queries at the last epoch, before its gradient step
    pub fn loss(&self) -> f64 {
        self.loss
    }

    /// Why the training stopped
    pub fn stop(&self) -> Stop {
        self.stop
    }
}

/// Learns the weights of the distributions of `queries` such that the probability of `queries[i]`
/// is close to `targets[i]`. See the [module documentation](self).
///
/// # Errors
///
/// [`Error::InvalidArgument`] if there is no query, if `targets` has not one value per query, if
/// a target is not a probability, if the queries do not all have the distributions of the first
/// one, if [`Initialisation::FromProblem`] is asked and a distribution of the first query has no
/// positive weight, or if a setting of `config` is invalid (see the `with_*` methods, and those
/// of [`CompilationConfig`]).
pub fn train(
    queries: &[Arc<Problem>],
    targets: &[f64],
    config: &LearningConfig,
) -> Result<Learned> {
    config.check()?;
    check_queries(queries, targets, config.initialisation)?;
    let start = Instant::now();
    let time_limit = Duration::from_secs(config.time_limit);
    let mut learner = Learner::new(queries, targets, config)?;

    let mut previous_loss = 1.0;
    let mut epochs_without_change = 0;
    let mut stop = Stop::Epochs;
    let mut loss = f64::NAN;
    let mut epochs = 0;
    for epoch in 0..config.epochs {
        epochs = epoch + 1;
        let learning_rate =
            config.learning_rate * config.decay.powf(((1 + epoch) / config.decay_every) as f64);
        // Forward pass (the value of the circuits of each query and their derivatives with
        // respect to the weights), loss of each query, backward pass and gradient step
        let Forward {
            predictions,
            losses,
            terms,
        } = learner.forward(config.loss);
        loss = losses.iter().sum::<f64>() / losses.len() as f64;
        learner.compute_gradients(&terms);
        learner.update_parameters(learning_rate);
        data_log!(
            "train_epoch",
            epoch = epoch,
            learning_rate = learning_rate,
            loss = loss,
            losses = losses,
            predictions = predictions,
            elapsed_s = start.elapsed().as_secs_f64(),
        );
        // Stopping criteria
        if (loss - previous_loss).abs() < config.delta {
            epochs_without_change += 1;
        } else {
            epochs_without_change = 0;
        }
        if loss < config.threshold {
            stop = Stop::Threshold;
            break;
        }
        if epochs_without_change >= config.patience {
            stop = Stop::Converged;
            break;
        }
        previous_loss = loss;
        if start.elapsed() > time_limit {
            stop = Stop::TimeLimit;
            break;
        }
    }
    data_log!(
        "learning_end",
        epochs = epochs,
        reason = stop.name(),
        loss = loss,
        elapsed_s = start.elapsed().as_secs_f64(),
    );
    Ok(Learned {
        weights: learner.probabilities(),
        epochs,
        loss,
        stop,
    })
}

/// Refuses queries and targets that cannot be learned from
fn check_queries(
    queries: &[Arc<Problem>],
    targets: &[f64],
    initialisation: Initialisation,
) -> Result<()> {
    let invalid = |message: String| Err(Error::invalid_argument(message));
    if queries.is_empty() {
        return invalid("queries: at least one query is needed".to_string());
    }
    if queries.len() != targets.len() {
        return invalid(format!(
            "targets: one per query is needed, got {} for {} queries",
            targets.len(),
            queries.len()
        ));
    }
    if let Some((i, t)) = targets
        .iter()
        .enumerate()
        .find(|(_, t)| !(0.0..=1.0).contains(*t))
    {
        return invalid(format!(
            "targets: target {i} must be a probability, got {t}"
        ));
    }
    let shape = |problem: &Problem| {
        problem
            .weights()
            .iter()
            .map(|d| d.len())
            .collect::<Vec<usize>>()
    };
    let first = shape(&queries[0]);
    if let Some(i) = queries.iter().position(|q| shape(q) != first) {
        return invalid(format!(
            "queries: query {i} does not have the distributions of query 0 (number of values \
             of each distribution: {:?} and {:?})",
            shape(&queries[i]),
            first
        ));
    }
    if initialisation == Initialisation::FromProblem
        && let Some(d) = queries[0]
            .weights()
            .iter()
            .position(|w| w.iter().all(|w| *w <= 0.0))
    {
        return invalid(format!(
            "queries: distribution {d} of query 0 has no positive weight to start the learning \
             from; use the uniform initialisation"
        ));
    }
    Ok(())
}

/// The loss of a query whose circuit gives `predicted` instead of `expected`
fn loss_of(loss: Loss, predicted: f64, expected: f64) -> f64 {
    match loss {
        Loss::MSE => (predicted - expected).powi(2),
        Loss::MAE => (predicted - expected).abs(),
    }
}

/// The derivative of `loss_of` in `predicted`. That of the absolute error at 0 is taken as 0.
fn loss_gradient(loss: Loss, predicted: f64, expected: f64) -> f64 {
    match loss {
        Loss::MSE => 2.0 * (predicted - expected),
        Loss::MAE => {
            if predicted == expected {
                0.0
            } else if predicted > expected {
                1.0
            } else {
                -1.0
            }
        }
    }
}

/// The softmax of $x$: $\exp(x_i) / \sum_j \exp(x_j)$. The maximum $m$ is subtracted from every
/// input first, which does not change the result (the factor $\exp(-m)$ cancels out) but keeps
/// $\exp$ from overflowing.
fn softmax(x: &[f64]) -> Vec<f64> {
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps = x.iter().map(|v| (v - max).exp()).collect::<Vec<f64>>();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// The logarithm of the softmax of $x$, $x_i - \ln \sum_j e^{x_j}$, with the log-sum-exp of
/// [`LogValue::sum`]: the weight of a value whose parameter is far below the others is tiny, not
/// 0.
fn log_softmax(x: &[f64]) -> Vec<LogValue> {
    let log_sum = LogValue::sum(x.iter().map(|v| LogValue::from_ln(*v))).ln();
    x.iter().map(|v| LogValue::from_ln(v - log_sum)).collect()
}

/// The circuits of the queries and the parameters being learned
struct Learner {
    /// The circuits of each query: exact, or of a lower and an upper bound
    circuits: Vec<Compilation>,
    /// The target of each query
    targets: Vec<f64>,
    /// The parameters $\theta$ of each distribution, whose softmax is its weights
    parameters: Vec<Vec<f64>>,
    /// $\partial L / \partial \theta$, for the last call of `compute_gradients`
    gradients: Vec<Vec<f64>>,
}

impl Learner {
    /// Compiles the queries and starts the parameters. The arguments must have been checked.
    fn new(queries: &[Arc<Problem>], targets: &[f64], config: &LearningConfig) -> Result<Self> {
        // ln of the weights, whose softmax is the weights normalised:
        // exp(ln w_v) / Σ_u exp(ln w_u) = w_v / Σ_u w_u; or 0 everywhere, whose softmax is uniform
        let parameters = queries[0]
            .weights()
            .iter()
            .map(|weights| match config.initialisation {
                Initialisation::FromProblem => weights.iter().map(|w| w.ln()).collect(),
                Initialisation::Uniform => vec![0.0; weights.len()],
            })
            .collect::<Vec<Vec<f64>>>();
        let gradients = parameters.iter().map(|p| vec![0.0; p.len()]).collect();
        Ok(Self {
            circuits: compile_all(queries, &config.compilation)?,
            targets: targets.to_vec(),
            parameters,
            gradients,
        })
    }

    /// The current weights of each distribution
    fn probabilities(&self) -> Vec<Vec<f64>> {
        self.parameters.iter().map(|p| softmax(p)).collect()
    }

    /// The current weights of each distribution, in log space: the leaves of the circuits
    fn log_probabilities(&self) -> Vec<Vec<LogValue>> {
        self.parameters.iter().map(|p| log_softmax(p)).collect()
    }

    /// For the current weights, the prediction and the loss of each query, and the terms of the
    /// gradient of the total loss; the circuits are evaluated on the worker pool. A query compiled
    /// with bounds has the mean of the losses of its two bounds (see the module documentation).
    fn forward(&self, loss: Loss) -> Forward {
        let leaves = self.log_probabilities();
        let values: Vec<Vec<(LogValue, Vec<Vec<LogValue>>)>> = worker_pool().install(|| {
            self.circuits
                .par_iter()
                .map(|compilation| {
                    let circuits = match compilation {
                        Compilation::Bounds { lower, upper } => vec![lower, upper],
                        _ => vec![compilation.lower()],
                    };
                    circuits
                        .into_iter()
                        .map(|circuit| circuit.gradient_log(&leaves, true))
                        .collect()
                })
                .collect()
        });
        let mut forward = Forward::default();
        for (circuits, target) in values.into_iter().zip(self.targets.iter()) {
            let number = circuits.len() as f64;
            let mut prediction = 0.0;
            let mut query_loss = 0.0;
            for (value, derivatives) in circuits {
                let linear = value.to_linear();
                query_loss += loss_of(loss, linear, *target);
                let factor = loss_gradient(loss, linear, *target) / number;
                forward.terms.push(Term {
                    value,
                    derivatives,
                    factor,
                });
                prediction += linear;
            }
            forward.predictions.push(prediction / number);
            forward.losses.push(query_loss / number);
        }
        forward
    }

    /// Computes $\partial L / \partial \theta$ into `gradients`, from `terms`: for each circuit,
    /// its value $f$, its derivatives $\partial f / \partial p_{dv}$ and the factor $\ell^{\prime}$
    /// (halved for a bound) that multiplies them (see the derivation in the module documentation).
    fn compute_gradients(&mut self, terms: &[Term]) {
        let probabilities = self.probabilities();
        let leaves = self.log_probabilities();
        for gradient in self.gradients.iter_mut() {
            gradient.iter_mut().for_each(|g| *g = 0.0);
        }
        for term in terms {
            if term.value.is_zero() {
                // f is 0 for these weights, and so are its derivatives
                continue;
            }
            let scale = term.factor * term.value.to_linear();
            for (d, derivatives) in term.derivatives.iter().enumerate() {
                // mu_v = p_v (df/dp_v) / f, from the logarithms: at most 1 for an exact circuit,
                // whatever the size of f
                let mu = derivatives
                    .iter()
                    .zip(leaves[d].iter())
                    .map(|(g, p)| (g.ln() + p.ln() - term.value.ln()).exp())
                    .collect::<Vec<f64>>();
                let total = mu.iter().sum::<f64>();
                for (k, gradient) in self.gradients[d].iter_mut().enumerate() {
                    *gradient += scale * (mu[k] - probabilities[d][k] * total);
                }
            }
        }
    }

    /// Takes one step of `learning_rate` against the gradient
    fn update_parameters(&mut self, learning_rate: f64) {
        for (parameters, gradients) in self.parameters.iter_mut().zip(self.gradients.iter()) {
            for (theta, gradient) in parameters.iter_mut().zip(gradients.iter()) {
                *theta -= gradient * learning_rate;
            }
        }
    }
}

/// The circuits of each query, compiled on the worker pool
fn compile_all(
    queries: &[Arc<Problem>],
    compilation: &CompilationConfig,
) -> Result<Vec<Compilation>> {
    worker_pool().install(|| {
        queries
            .par_iter()
            .map(|q| compile(q, compilation))
            .collect()
    })
}

/// What the forward pass of an epoch computes for a circuit
struct Term {
    /// Its value $f$
    value: LogValue,
    /// Its derivatives $\partial f / \partial p_{dv}$
    derivatives: Vec<Vec<LogValue>>,
    /// The factor that multiplies them in the gradient of the total loss
    factor: f64,
}

/// What the forward pass of an epoch computes
#[derive(Default)]
struct Forward {
    /// The prediction of each query: the value of its circuit, or the mean of its two bounds
    predictions: Vec<f64>,
    /// The loss of each query: of its circuit, or the mean of those of its two bounds
    losses: Vec<f64>,
    /// The terms of the gradient of the total loss, one per circuit
    terms: Vec<Term>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;

    /// Two distributions, {1: 0.6, 2: 0.4} and {3: 0.3, 4: 0.7}, and two queries over them and the
    /// deterministic variables 5 and 6:
    ///     Q0: 5 <- 1, 6 <- 5, 3, 5 <- 2, 4, not 6, whose probability is 1 - P(1) P(3)
    ///     Q1: 5 <- 1, 5 <- 2, 4, not 5, whose probability is P(2) P(3)
    /// The second distribution is given by increasing weight, so the problem reorders its values.
    fn two_queries(weights: [[f64; 2]; 2]) -> Vec<Arc<Problem>> {
        [
            vec![vec![5, -1], vec![6, -5, -3], vec![5, -2, -4], vec![-6]],
            vec![vec![5, -1], vec![5, -2, -4], vec![-5]],
        ]
        .into_iter()
        .map(|clauses| {
            let mut builder = ProblemBuilder::new();
            for w in weights {
                builder.add_distribution(w.to_vec()).unwrap();
            }
            for clause in clauses {
                builder.add_clause(clause).unwrap();
            }
            Arc::new(builder.build())
        })
        .collect()
    }

    const START: [[f64; 2]; 2] = [[0.6, 0.4], [0.3, 0.7]];

    fn learner(targets: &[f64], config: &LearningConfig) -> Learner {
        Learner::new(&two_queries(START), targets, config).unwrap()
    }

    /// The sum over the queries of the squared errors, the loss whose gradient is computed
    fn total_loss(learner: &Learner) -> f64 {
        learner.forward(Loss::MSE).losses.iter().sum()
    }

    fn predictions(learner: &Learner) -> Vec<f64> {
        learner.forward(Loss::MSE).predictions
    }

    /// Compiled with limited discrepancy search stopped at its first iteration: each query has
    /// a lower and an upper bound
    fn bounded() -> LearningConfig {
        LearningConfig::default().with_compilation(
            CompilationConfig::default()
                .with_lds(true)
                .with_epsilon(100.0),
        )
    }

    fn approx(expected: &[f64], got: &[f64], tolerance: f64) -> bool {
        expected.len() == got.len()
            && expected
                .iter()
                .zip(got)
                .all(|(e, g)| (e - g).abs() < tolerance)
    }

    fn no_early_stopping() -> LearningConfig {
        LearningConfig::default()
            .with_loss(Loss::MSE)
            .with_early_stopping(0.0, 0.0, usize::MAX)
    }

    #[test]
    fn softmax_is_a_distribution_unchanged_by_a_shift() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p[0] < p[1] && p[1] < p[2]);
        assert!(approx(&p, &softmax(&[101.0, 102.0, 103.0]), 1e-12));
        // exp(1000) overflows; the shift by the maximum keeps the result finite
        assert!(approx(&[1.0, 0.0], &softmax(&[1000.0, 0.0]), 1e-12));
        // the softmax of the logarithms is the distribution
        assert!(approx(
            &[0.2, 0.8],
            &softmax(&[0.2f64.ln(), 0.8f64.ln()]),
            1e-12
        ));
    }

    #[test]
    fn the_losses_and_their_derivatives() {
        let (p, t) = (0.75, 0.5);
        assert_eq!(0.0625, loss_of(Loss::MSE, p, t));
        assert_eq!(0.5, loss_gradient(Loss::MSE, p, t));
        assert_eq!(0.25, loss_of(Loss::MAE, p, t));
        assert_eq!(1.0, loss_gradient(Loss::MAE, p, t));
        assert_eq!(-1.0, loss_gradient(Loss::MAE, t, p));
        assert_eq!(0.0, loss_gradient(Loss::MAE, p, p));
    }

    #[test]
    fn the_log_softmax_is_the_logarithm_of_the_softmax_without_underflow() {
        let x = [1.0, 2.0, 3.0];
        let log = log_softmax(&x);
        for (l, p) in log.iter().zip(softmax(&x)) {
            assert!((l.ln() - p.ln()).abs() < 1e-12);
        }
        // A parameter 1000 below the others has a weight of about e^-1000: 0 in linear space,
        // not in log space
        let log = log_softmax(&[0.0, -1000.0]);
        assert_eq!(0.0, softmax(&[0.0, -1000.0])[1]);
        assert!((log[1].ln() + 1000.0).abs() < 1e-9);
    }

    #[test]
    fn the_learning_starts_from_the_weights_of_the_first_query_or_from_uniform_ones() {
        let config = LearningConfig::default();
        let start = learner(&[0.5, 0.5], &config).probabilities().concat();
        assert!(approx(&[0.6, 0.4, 0.3, 0.7], &start, 1e-12), "{start:?}");
        let config = config.with_initialisation(Initialisation::Uniform);
        let start = learner(&[0.5, 0.5], &config).probabilities().concat();
        assert!(approx(&[0.5; 4], &start, 1e-12), "{start:?}");
    }

    #[test]
    fn the_circuits_give_the_probability_of_the_queries() {
        // 1 - 0.6 * 0.3 = 0.82 and 0.4 * 0.3 = 0.12
        let learner = learner(&[0.5, 0.5], &LearningConfig::default());
        let predictions = predictions(&learner);
        assert!(approx(&[0.82, 0.12], &predictions, 1e-9), "{predictions:?}");
    }

    #[test]
    fn a_query_compiled_with_bounds_predicts_their_mean() {
        // The loss of a bounded query is the mean of the losses of its bounds, and its prediction
        // the mean of the bounds; each contains the probability of the query. The first
        // iteration explores all of Q1, which is exact, and not all of Q0.
        let learner = learner(&[0.5, 0.5], &bounded());
        assert!(matches!(learner.circuits[0], Compilation::Bounds { .. }));
        assert!(matches!(learner.circuits[1], Compilation::Exact(_)));
        let exact = [0.82, 0.12];
        let weights = learner.probabilities();
        let forward = learner.forward(Loss::MSE);
        for (q, compilation) in learner.circuits.iter().enumerate() {
            let (lower, upper) = (
                compilation.lower().evaluate(&weights).unwrap(),
                compilation.upper().evaluate(&weights).unwrap(),
            );
            assert!(lower <= exact[q] + 1e-9 && exact[q] <= upper + 1e-9);
            let prediction = forward.predictions[q];
            assert!((prediction - (lower + upper) / 2.0).abs() < 1e-9);
            let loss = ((lower - 0.5).powi(2) + (upper - 0.5).powi(2)) / 2.0;
            assert!((forward.losses[q] - loss).abs() < 1e-9);
        }
    }

    #[test]
    fn the_gradient_is_the_derivative_of_the_loss() {
        // Central differences: dL/dθ ≈ (L(θ + h) - L(θ - h)) / 2h, with an error in h². With
        // bounds, the loss is the mean of the losses of the bounds (Eq. 6 of the paper).
        for config in [LearningConfig::default(), bounded()] {
            let mut learner = learner(&[0.3, 0.9], &config);
            let terms = learner.forward(Loss::MSE).terms;
            learner.compute_gradients(&terms);
            let h = 1e-6;
            for d in 0..2 {
                for v in 0..2 {
                    let theta = learner.parameters[d][v];
                    learner.parameters[d][v] = theta + h;
                    let above = total_loss(&learner);
                    learner.parameters[d][v] = theta - h;
                    let below = total_loss(&learner);
                    learner.parameters[d][v] = theta;
                    let numeric = (above - below) / (2.0 * h);
                    let analytic = learner.gradients[d][v];
                    assert!(
                        (numeric - analytic).abs() < 1e-6,
                        "distribution {d}, value {v}: analytic {analytic}, numeric {numeric}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_gradients_of_the_bounds_bound_the_gradient() {
        // The generalised Theorem 1 of the module documentation, for the two queries compiled
        // with bounds, at random weights: with P[v] = ∂f/∂p_v of a circuit,
        // p_k Σ_{v≠k} p_v (P_lb[k] - P_ub[v]) <= ∂f/∂θ_k <= p_k Σ_{v≠k} p_v (P_ub[k] - P_lb[v]),
        // and the gradient of the exact circuit is in the interval
        let exact = learner(&[0.5, 0.5], &LearningConfig::default());
        let mut bounds = learner(&[0.5, 0.5], &bounded());
        let mut seed = 7u64;
        for _ in 0..50 {
            for d in 0..2 {
                for v in 0..2 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    bounds.parameters[d][v] =
                        ((seed >> 33) as f64 / (1u64 << 31) as f64) * 4.0 - 2.0;
                }
            }
            let p = bounds.probabilities();
            for (q, compilation) in bounds.circuits.iter().enumerate() {
                let (_, lb) = compilation.lower().gradient(&p).unwrap();
                let (_, ub) = compilation.upper().gradient(&p).unwrap();
                let (_, df) = exact.circuits[q].lower().gradient(&p).unwrap();
                for d in 0..2 {
                    for k in 0..2 {
                        let theta = |derivative: &[Vec<f64>]| {
                            let mut sum = 0.0;
                            for v in (0..2).filter(|v| *v != k) {
                                sum += p[d][v] * (derivative[d][k] - derivative[d][v]);
                            }
                            sum * p[d][k]
                        };
                        let mut low = 0.0;
                        let mut high = 0.0;
                        for v in (0..2).filter(|v| *v != k) {
                            low += p[d][v] * (lb[d][k] - ub[d][v]);
                            high += p[d][v] * (ub[d][k] - lb[d][v]);
                        }
                        low *= p[d][k];
                        high *= p[d][k];
                        let gradient = theta(&df);
                        // (up to the rounding of the three gradients, to nearest)
                        assert!(
                            low <= gradient + 1e-12 && gradient <= high + 1e-12,
                            "query {q}, {d} {k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_weights_of_the_targets_are_learned() {
        // Targets from P(1) = a = 0.3 and P(3) = b = 0.5: Q0 = 1 - ab = 0.85, Q1 = (1 - a) b =
        // 0.35. They determine a and b: b = Q1 + (1 - Q0) and a = (1 - Q0) / b.
        let config = no_early_stopping()
            .with_learning_rate(5.0)
            .with_learning_rate_decay(1.0, 1)
            .with_epochs(3000);
        let learned = train(&two_queries(START), &[0.85, 0.35], &config).unwrap();
        let weights = learned.weights().concat();
        assert!(approx(&[0.3, 0.7, 0.5, 0.5], &weights, 1e-3), "{weights:?}");
        assert_eq!((3000, Stop::Epochs), (learned.epochs(), learned.stop()));
        assert!(learned.loss() < 1e-6);
    }

    #[test]
    fn the_training_stops_early() {
        // The targets are the probabilities of the starting weights, so the loss is 0 at once
        let config = LearningConfig::default().with_loss(Loss::MSE);
        let learned = train(&two_queries(START), &[0.82, 0.12], &config).unwrap();
        assert_eq!((1, Stop::Threshold), (learned.epochs(), learned.stop()));
        // A delta that every change is below stops after `patience` epochs
        let config = LearningConfig::default()
            .with_learning_rate(1e-9)
            .with_early_stopping(0.0, 1.0, 3);
        let learned = train(&two_queries(START), &[0.3, 0.9], &config).unwrap();
        assert_eq!((3, Stop::Converged), (learned.epochs(), learned.stop()));
    }

    #[test]
    fn the_result_does_not_depend_on_the_number_of_threads() {
        let config = no_early_stopping().with_epochs(5);
        let queries = two_queries(START);
        let before = crate::parallel::num_threads();
        crate::parallel::set_num_threads(1);
        let one = train(&queries, &[0.3, 0.9], &config).unwrap();
        crate::parallel::set_num_threads(2);
        let two = train(&queries, &[0.3, 0.9], &config).unwrap();
        crate::parallel::set_num_threads(before);
        assert_eq!(one, two);
    }

    #[test]
    fn invalid_queries_and_targets_are_refused() {
        let queries = two_queries(START);
        let config = LearningConfig::default();
        let other = {
            let mut builder = ProblemBuilder::new();
            builder.add_distribution(vec![0.2, 0.3, 0.5]).unwrap();
            builder.add_clause(vec![-1]).unwrap();
            Arc::new(builder.build())
        };
        let zero = {
            let mut builder = ProblemBuilder::new();
            builder.add_distribution(vec![0.0, 0.0]).unwrap();
            builder.add_clause(vec![-1]).unwrap();
            Arc::new(builder.build())
        };
        let cases: Vec<(Vec<Arc<Problem>>, Vec<f64>)> = vec![
            (vec![], vec![]),
            (queries.clone(), vec![0.5]),
            (queries.clone(), vec![0.5, 1.5]),
            (queries.clone(), vec![0.5, f64::NAN]),
            (vec![queries[0].clone(), other], vec![0.5, 0.5]),
            (vec![zero], vec![0.5]),
        ];
        for (queries, targets) in cases {
            assert!(
                matches!(
                    train(&queries, &targets, &config),
                    Err(Error::InvalidArgument(_))
                ),
                "{targets:?}"
            );
        }
    }

    #[test]
    fn invalid_settings_are_refused() {
        let queries = two_queries(START);
        let d = LearningConfig::default;
        for config in [
            d().with_epochs(0),
            d().with_learning_rate(0.0),
            d().with_learning_rate(f64::NAN),
            d().with_learning_rate_decay(0.0, 10),
            d().with_learning_rate_decay(0.5, 0),
            d().with_early_stopping(-1.0, 0.0, 1),
            d().with_early_stopping(0.0, f64::INFINITY, 1),
            d().with_early_stopping(0.0, 0.0, 0),
        ] {
            assert!(
                matches!(
                    train(&queries, &[0.5, 0.5], &config),
                    Err(Error::InvalidArgument(_))
                ),
                "{config:?}"
            );
        }
    }
}
