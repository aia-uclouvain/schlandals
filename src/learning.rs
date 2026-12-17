//! Learning with compiled queries: the weighted count of each query, and its derivatives, for
//! weights that a neural network gives.
//!
//! # Meaning
//!
//! In a neuro-symbolic model, a network outputs the weights of (some of) the distributions for
//! each input, and a query on those distributions, whose probability is known, gives the loss.
//! [`Queries`] compiles each query once ([`crate::compilation`]) and then, for the weights of
//! each query, gives the logarithm of its count and the derivatives of that logarithm with
//! respect to the logarithms of the weights. The framework of the network (PyTorch, for
//! instance) owns the parameters, the loss and the optimiser: the queries are a differentiable
//! function in its graph, and take no step themselves.
//!
//! A query is compiled exactly, or, when its compilation stops before the end, into a lower- and
//! an upper-bound circuit ([`Compilation::Bounds`]). Both stay valid for any weights, so a query
//! compiled once serves every input.
//!
//! # The derivatives
//!
//! For the weights $p_{dv}$ of the values $v$ of each distribution $d$, a circuit gives $f$, the
//! weighted count of the models, and [`Queries::forward`] returns $\ln f$ and
//! $$\mu_{dv} = \frac{\partial \ln f}{\partial \ln p_{dv}}.$$
//! Step by step:
//!
//! 1. $\partial \ln f = \partial f / f$, the derivative of the logarithm;
//! 2. $\partial \ln p_{dv} = \partial p_{dv} / p_{dv}$, for the same reason;
//! 3. dividing the first by the second,
//!    $\mu_{dv} = \frac{p_{dv}}{f} \frac{\partial f}{\partial p_{dv}}$: the share of the models
//!    that choose $v$ for $d$ (see the outside values in [`crate::ac`]), between 0 and 1 for an exact
//!    circuit.
//!
//! The circuit computes $\partial f / \partial p_{dv}$ in log space ([`crate::ac`]), and
//! $\mu_{dv} = \exp(\ln p_{dv} + \ln \partial f / \partial p_{dv} - \ln f)$, so neither $\ln f$ nor
//! $\mu$ underflows, however small the count. When $f = 0$ for the given weights, $\ln f$ is
//! $-\infty$ and every $\mu_{dv}$ is 0: no model is reached, and no gradient goes through.
//!
//! **Through a softmax.** A network usually ends with $\ln p_{dv} = z_{dv} - \ln \sum_w e^{z_{dw}}$
//! (a `log_softmax` of its outputs $z$), whose derivative is
//! $\partial \ln p_{dv} / \partial z_{dk} = \delta_{vk} - e^{z_{dk}} / \sum_w e^{z_{dw}}
//! = \delta_{vk} - p_{dk}$. By the chain rule,
//! $$\frac{\partial \ln f}{\partial z_{dk}} = \sum_v \mu_{dv} (\delta_{vk} - p_{dk})
//!   = \mu_{dk} - p_{dk} \sum_v \mu_{dv}.$$
//! The framework computes it itself from $\mu$, as for any layer.
//!
//! # Queries compiled with bounds
//!
//! A query compiled with bounds has a lower-bound circuit $f^{lb}$ and an upper-bound one
//! $f^{ub}$, and [`Queries::forward`] returns both. Dierckx, Dubray and Nijssen ("Learning from
//! Logical Constraints with Lower- and Upper-Bound Arithmetic Circuits", IJCAI 2025, Eq. 6) take
//! the mean of the losses of the two bounds, $\tfrac12 \thinspace \ell(f^{lb}, t) + \tfrac12
//! \thinspace \ell(f^{ub}, t)$ for a target $t$: in the framework, the loss of the two outputs
//! $e^{\ln f^{lb}}$ and $e^{\ln f^{ub}}$, which its automatic differentiation goes through. So a
//! bounded query counts once in the loss, as an exact one does.
//!
//! **The gradients of the bounds bound the gradient** (Theorem 1 of the paper, for distributions
//! with any number of values and a softmax). For a distribution $d$, write
//! $P_v = \partial f / \partial p_{dv}$ for the circuit of the models, and $P_v^{lb}$, $P_v^{ub}$
//! for the two bound circuits. [`crate::compilation`] shows that $P_v^{lb} \le P_v \le P_v^{ub}$
//! for every value and any non-negative weights. Through the softmax,
//! $\partial p_{dv} / \partial z_{dk} = p_{dv} (\delta_{vk} - p_{dk})$ (the derivative above, times
//! $p_{dv}$), so
//! $$\frac{\partial f}{\partial z_{dk}} = \sum_v P_v \thinspace p_{dv} (\delta_{vk} - p_{dk})
//!   = p_{dk} \Big(P_k - \sum_v p_{dv} P_v\Big)
//!   = p_{dk} \sum_{v \ne k} p_{dv} \big(P_k - P_v\big).$$
//! The last step writes $P_k = \sum_v p_{dv} P_k$, as the weights of $d$ sum to 1, and drops the
//! term $v = k$, which is 0. In each term the coefficient $p_{dk} p_{dv}$ is non-negative, $P_k$
//! comes with a plus and $P_v$ with a minus, so
//! $$p_{dk} \sum_{v \ne k} p_{dv} \big(P_k^{lb} - P_v^{ub}\big)
//!   \le \frac{\partial f}{\partial z_{dk}}
//!   \le p_{dk} \sum_{v \ne k} p_{dv} \big(P_k^{ub} - P_v^{lb}\big).$$
//! For a binary distribution with weights $w$ and $1 - w$, dividing by
//! $\partial w / \partial z_{d1} = w (1 - w)$ gives the statement of the paper:
//! $P_1^{lb} - P_0^{ub} \le \partial f / \partial w \le P_1^{ub} - P_0^{lb}$. Both bounds are linear
//! in the derivatives, so the middle of the interval is the same expression with
//! $\bar P = (P^{lb} + P^{ub}) / 2$: the mean of the gradients of the two circuits (Corollary 1 of
//! the paper). The derivatives $P_v$ of each circuit are $f \mu_v / p_{dv}$.
//!
//! # Design notes
//!
//! - **The queries take no step.** The parameters, the loss and the optimiser belong to the
//!   framework of the network, including the parameters of distributions that no network gives
//!   (they are parameters of the framework too): one optimiser steps everything.
//! - **Log-weights in, log-count and shares out**, so that a weight or a count far below the
//!   smallest `f64` is not 0, and the layer sits after a `log_softmax`.
//! - **The derivatives are exact**: with weights given by the framework, a sum of all the values
//!   of a distribution is not assumed to be 1.
//! - The queries are compiled and evaluated on the worker pool ([`crate::parallel`]); the result
//!   does not depend on the number of threads.
//!
//! # Example
//!
//! ```
//! use schlandals::compilation::CompilationConfig;
//! use schlandals::learning::Queries;
//! use schlandals::modelling::{Labels, ProblemBuilder};
//! use std::sync::Arc;
//!
//! // One distribution d and the query "d0 is false": its probability is P(d1).
//! let mut builder = ProblemBuilder::new();
//! let d: Vec<isize> = builder.add_distribution(2)?.collect();
//! builder.add_clause(vec![-d[0]])?;
//! let query = Arc::new(builder.build());
//! // The labels of the compilation only say that no value is impossible
//! let labels = Labels::from_weights(&query, &[vec![0.5, 0.5]])?;
//! let queries = Queries::compile(&[query], &[labels], &CompilationConfig::default())?;
//!
//! // Weights 0.2 and 0.8, as a network would give them after a log_softmax
//! let log_weights = vec![vec![vec![0.2f64.ln(), 0.8f64.ln()]]];
//! let evaluation = &queries.forward(&log_weights)?[0];
//! assert!((evaluation.lower.log_value - 0.8f64.ln()).abs() < 1e-12);
//! // All the models choose the value 2: d ln f / d ln p_2 = 1, and 0 for p_1
//! assert_eq!(vec![vec![0.0, 1.0]], evaluation.lower.shares);
//! # Ok::<(), schlandals::Error>(())
//! ```

use crate::ac::ArithmeticCircuit;
use crate::compilation::{Compilation, CompilationConfig, compile};
use crate::error::{Error, Result};
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::parallel::worker_pool;
use crate::semiring::{LogProbability, Semiring};
use rayon::prelude::*;
use std::sync::Arc;

/// Queries compiled once, evaluated for weights given per query. See the
/// [module documentation](self).
#[derive(Debug, Clone)]
pub struct Queries {
    compilations: Vec<Compilation>,
}

/// The evaluation of a query: of its circuit, or of its two bound circuits
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// The lower bound, or the exact value
    pub lower: CircuitOutput,
    /// The upper bound, or the exact value
    pub upper: CircuitOutput,
}

/// What a circuit gives for the weights of its query
#[derive(Debug, Clone, PartialEq)]
pub struct CircuitOutput {
    /// $\ln f$, the logarithm of the weighted count of the circuit, $-\infty$ for 0. A bound is
    /// rounded in its direction (see [`crate::ac`]).
    pub log_value: f64,
    /// $\partial \ln f / \partial \ln p_{dv}$ for each value $v$ of each distribution $d$, with the
    /// shape of the weights; all 0 when $f = 0$
    pub shares: Vec<Vec<f64>>,
}

impl Queries {
    /// Compiles each query, its values labelled by its entry of `labels`, with the settings of
    /// `config`, on the worker pool. The labels decide the structure of the circuits (the values
    /// labelled $\bar 0$ are not in them, whatever the weights given to
    /// [`forward`](Self::forward)).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `labels` does not have one entry per query, and as
    /// [`crate::compilation::compile`].
    pub fn compile(
        queries: &[Arc<Problem>],
        labels: &[Labels<LogProbability>],
        config: &CompilationConfig,
    ) -> Result<Self> {
        if labels.len() != queries.len() {
            return Err(Error::invalid_argument(format!(
                "labels: one entry per query is needed, got {} for {} queries",
                labels.len(),
                queries.len()
            )));
        }
        let compilations = worker_pool().install(|| {
            queries
                .par_iter()
                .zip(labels.par_iter())
                .map(|(q, l)| compile(q, l, config))
                .collect::<Result<Vec<Compilation>>>()
        })?;
        Ok(Self { compilations })
    }

    /// The number of queries
    pub fn len(&self) -> usize {
        self.compilations.len()
    }

    /// Whether there is no query
    pub fn is_empty(&self) -> bool {
        self.compilations.is_empty()
    }

    /// The circuits of query `query`
    pub fn compilation(&self, query: usize) -> &Compilation {
        &self.compilations[query]
    }

    /// The evaluation of each query for its log-weights, on the worker pool: `log_weights[q][d]`
    /// holds $\ln p_{dv}$ for the values $v$ of distribution $d$ of query $q$, in the order of the
    /// input (with the shape of its labels), $-\infty$ for a weight of 0.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `log_weights` does not have one entry per query, if an entry
    /// does not have the shape of the weights of its query, or if a log-weight is NaN or
    /// $+\infty$.
    pub fn forward(&self, log_weights: &[Vec<Vec<f64>>]) -> Result<Vec<Evaluation>> {
        if log_weights.len() != self.len() {
            return Err(Error::invalid_argument(format!(
                "log_weights: one entry per query is needed, got {} for {} queries",
                log_weights.len(),
                self.len()
            )));
        }
        let all = (0..self.len()).collect::<Vec<usize>>();
        self.forward_queries(&all, log_weights)
    }

    /// As [`forward`](Self::forward), for the queries `queries` only, in their order and with
    /// repetitions: `log_weights[i]` holds the log-weights of the query `queries[i]`. A batch of
    /// examples, each the observation of one of a few queries, is evaluated this way.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `log_weights` does not have one entry per index, if an index
    /// is not that of a query, and as [`forward`](Self::forward).
    pub fn forward_queries(
        &self,
        queries: &[usize],
        log_weights: &[Vec<Vec<f64>>],
    ) -> Result<Vec<Evaluation>> {
        if log_weights.len() != queries.len() {
            return Err(Error::invalid_argument(format!(
                "log_weights: one entry per query index is needed, got {} for {} indexes",
                log_weights.len(),
                queries.len()
            )));
        }
        if let Some(q) = queries.iter().find(|q| **q >= self.len()) {
            return Err(Error::invalid_argument(format!(
                "queries: index {q} is not that of one of the {} queries",
                self.len()
            )));
        }
        for (q, weights) in queries.iter().zip(log_weights) {
            check(*q, self.compilations[*q].lower(), weights)?;
        }
        Ok(worker_pool().install(|| {
            queries
                .par_iter()
                .zip(log_weights.par_iter())
                .map(|(q, weights)| {
                    let compilation = &self.compilations[*q];
                    let leaves = weights
                        .iter()
                        .map(|d| d.iter().map(|w| LogProbability::from_ln(*w)).collect())
                        .collect::<Vec<Vec<LogProbability>>>();
                    match compilation {
                        Compilation::Bounds { lower, upper } => Evaluation {
                            lower: output(lower, &leaves),
                            upper: output(upper, &leaves),
                        },
                        _ => {
                            let exact = output(compilation.lower(), &leaves);
                            Evaluation {
                                lower: exact.clone(),
                                upper: exact,
                            }
                        }
                    }
                })
                .collect()
        }))
    }
}

/// Refuses log-weights of query `query` that do not have the shape of the labels of `circuit`,
/// or are NaN or $+\infty$
fn check(query: usize, circuit: &ArithmeticCircuit, log_weights: &[Vec<f64>]) -> Result<()> {
    let given = log_weights.iter().map(|d| d.len()).collect::<Vec<usize>>();
    if given != circuit.labels().shape() {
        return Err(Error::invalid_argument(format!(
            "log_weights: query {query} has distributions of {:?} values, {given:?} were given",
            circuit.labels().shape(),
        )));
    }
    if let Some(w) = log_weights
        .iter()
        .flatten()
        .find(|w| w.is_nan() || **w == f64::INFINITY)
    {
        return Err(Error::invalid_argument(format!(
            "log_weights: query {query} has the log-weight {w}, which is NaN or infinite"
        )));
    }
    Ok(())
}

/// The log-count of `circuit` for the weights `leaves`, rounded in its direction, and its shares
/// (see the module documentation)
fn output(circuit: &ArithmeticCircuit, leaves: &[Vec<LogProbability>]) -> CircuitOutput {
    let value = circuit.count_bound(leaves);
    let (nearest, derivatives) = circuit.outside_of(leaves);
    let shares = derivatives
        .iter()
        .zip(leaves)
        .map(|(g, w)| {
            g.iter()
                .zip(w)
                .map(|(g, w)| {
                    if nearest.is_zero() {
                        0.0
                    } else {
                        (g.ln() + w.ln() - nearest.ln()).exp()
                    }
                })
                .collect()
        })
        .collect();
    CircuitOutput {
        log_value: value.ln(),
        shares,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{Weighted, weighted};

    /// Two distributions, {1: 0.6, 2: 0.4} and {3: 0.3, 4: 0.7}, and two queries over them and the
    /// existential variables 5 and 6:
    ///     Q0: 5 <- 1, 6 <- 5, 3, 5 <- 2, 4, not 6, whose probability is 1 - P(1) P(3)
    ///     Q1: 5 <- 1, 5 <- 2, 4, not 5, whose probability is P(2) P(3)
    /// The second distribution is given by increasing weight, so the search tries its values in
    /// the other order.
    fn two_queries() -> Vec<Weighted> {
        [
            vec![vec![5, -1], vec![6, -5, -3], vec![5, -2, -4], vec![-6]],
            vec![vec![5, -1], vec![5, -2, -4], vec![-5]],
        ]
        .into_iter()
        .map(|clauses| weighted(&[vec![0.6, 0.4], vec![0.3, 0.7]], &clauses))
        .collect()
    }

    /// The two queries compiled with `config`
    fn compile_two(config: &CompilationConfig) -> Result<Queries> {
        let (problems, labels): (Vec<_>, Vec<_>) = two_queries()
            .into_iter()
            .map(|w| (w.problem, w.labels))
            .unzip();
        Queries::compile(&problems, &labels, config)
    }

    /// The probabilities of the two queries for P(1) = a and P(3) = b
    fn probabilities(a: f64, b: f64) -> [f64; 2] {
        [1.0 - a * b, (1.0 - a) * b]
    }

    /// The log-weights of each of the two queries for P(1) = a and P(3) = b
    fn log_weights(a: f64, b: f64) -> Vec<Vec<Vec<f64>>> {
        let weights = vec![vec![a.ln(), (1.0 - a).ln()], vec![b.ln(), (1.0 - b).ln()]];
        vec![weights.clone(), weights]
    }

    /// Compiled with limited discrepancy search stopped at its first iteration: Q0 has a lower and
    /// an upper bound, and Q1, explored completely, is exact
    fn bounded() -> CompilationConfig {
        CompilationConfig::default()
            .with_lds(true)
            .with_epsilon(100.0)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn the_log_value_is_the_probability_of_each_query() {
        let queries = compile_two(&CompilationConfig::default()).unwrap();
        assert_eq!(2, queries.len());
        for (a, b) in [(0.6, 0.3), (0.1, 0.9)] {
            let evaluations = queries.forward(&log_weights(a, b)).unwrap();
            for (evaluation, p) in evaluations.iter().zip(probabilities(a, b)) {
                assert_eq!(evaluation.lower, evaluation.upper);
                assert!(close(p.ln(), evaluation.lower.log_value), "{a} {b}");
            }
        }
    }

    #[test]
    fn the_shares_are_the_derivatives_of_the_log_value() {
        // Central differences of ln f in ln p: (ln f(ln p + h) - ln f(ln p - h)) / 2h, with an
        // error in h^2, for the exact circuits and for the two bounds of Q0
        let lower = |e: &Evaluation| e.lower.clone();
        let upper = |e: &Evaluation| e.upper.clone();
        for config in [CompilationConfig::default(), bounded()] {
            let queries = compile_two(&config).unwrap();
            let weights = log_weights(0.6, 0.3);
            let evaluations = queries.forward(&weights).unwrap();
            let h = 1e-6;
            for q in 0..2 {
                for d in 0..2 {
                    for v in 0..2 {
                        let mut above = weights.clone();
                        above[q][d][v] += h;
                        let mut below = weights.clone();
                        below[q][d][v] -= h;
                        let above = queries.forward(&above).unwrap();
                        let below = queries.forward(&below).unwrap();
                        for bound in [lower, upper] {
                            let numeric = (bound(&above[q]).log_value - bound(&below[q]).log_value)
                                / (2.0 * h);
                            let share = bound(&evaluations[q]).shares[d][v];
                            assert!(
                                (numeric - share).abs() < 1e-6,
                                "query {q}, distribution {d}, value {v}: {numeric} {share}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_query_compiled_with_bounds_brackets_its_probability() {
        let queries = compile_two(&bounded()).unwrap();
        assert!(matches!(queries.compilation(0), Compilation::Bounds { .. }));
        assert!(matches!(queries.compilation(1), Compilation::Exact(_)));
        for (a, b) in [(0.6, 0.3), (0.2, 0.5), (0.9, 0.9)] {
            let evaluations = queries.forward(&log_weights(a, b)).unwrap();
            for (evaluation, p) in evaluations.iter().zip(probabilities(a, b)) {
                assert!(evaluation.lower.log_value <= p.ln() + 1e-12);
                assert!(p.ln() <= evaluation.upper.log_value + 1e-12);
            }
            assert!(evaluations[0].lower.log_value < evaluations[0].upper.log_value);
        }
    }

    #[test]
    fn counts_far_below_the_smallest_f64_keep_their_logarithm_and_shares() {
        // Every weight times e^-800: each model chooses a value of each of the two distributions,
        // so the counts are multiplied by e^-1600. The log-counts shift by -1600, and the shares
        // do not change.
        let queries = compile_two(&CompilationConfig::default()).unwrap();
        let weights = log_weights(0.6, 0.3);
        let shifted = weights
            .iter()
            .map(|q| {
                q.iter()
                    .map(|d| d.iter().map(|w| w - 800.0).collect())
                    .collect()
            })
            .collect::<Vec<Vec<Vec<f64>>>>();
        let normal = queries.forward(&weights).unwrap();
        let tiny = queries.forward(&shifted).unwrap();
        for q in 0..2 {
            assert!(close(
                normal[q].lower.log_value - 1600.0,
                tiny[q].lower.log_value
            ));
            for d in 0..2 {
                for v in 0..2 {
                    assert!(close(
                        normal[q].lower.shares[d][v],
                        tiny[q].lower.shares[d][v]
                    ));
                }
            }
        }
    }

    #[test]
    fn a_query_without_model_has_no_gradient() {
        // With P(1) = 1 (the log-weight of P(2) is -inf), Q1 = P(2) P(3) is 0, and Q0 = 1 - P(3)
        let queries = compile_two(&CompilationConfig::default()).unwrap();
        let weights = vec![vec![0.0, f64::NEG_INFINITY], vec![0.3f64.ln(), 0.7f64.ln()]];
        let evaluations = queries.forward(&[weights.clone(), weights]).unwrap();
        assert_eq!(f64::NEG_INFINITY, evaluations[1].lower.log_value);
        assert!(
            evaluations[1]
                .lower
                .shares
                .iter()
                .flatten()
                .all(|s| *s == 0.0)
        );
        assert!(close(0.7f64.ln(), evaluations[0].lower.log_value));
    }

    #[test]
    fn the_result_does_not_depend_on_the_number_of_threads() {
        let queries = compile_two(&bounded()).unwrap();
        let before = crate::parallel::num_threads();
        crate::parallel::set_num_threads(1);
        let one = queries.forward(&log_weights(0.6, 0.3)).unwrap();
        crate::parallel::set_num_threads(2);
        let two = queries.forward(&log_weights(0.6, 0.3)).unwrap();
        crate::parallel::set_num_threads(before);
        assert_eq!(one, two);
    }

    #[test]
    fn selected_queries_are_evaluated_in_their_order_with_repetitions() {
        let queries = compile_two(&CompilationConfig::default()).unwrap();
        let [w0, w1] = [log_weights(0.6, 0.3), log_weights(0.2, 0.9)];
        let selected = queries
            .forward_queries(&[1, 0, 1], &[w0[1].clone(), w1[0].clone(), w1[1].clone()])
            .unwrap();
        let all0 = queries.forward(&w0).unwrap();
        let all1 = queries.forward(&w1).unwrap();
        assert_eq!(
            vec![all0[1].clone(), all1[0].clone(), all1[1].clone()],
            selected
        );
        // An index out of range, or a count of weights that is not that of the indexes
        for (indexes, weights) in [
            (vec![2], vec![w0[0].clone()]),
            (vec![0, 1], vec![w0[0].clone()]),
        ] {
            assert!(matches!(
                queries.forward_queries(&indexes, &weights),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(queries.forward_queries(&[], &[]).unwrap().is_empty());
    }

    #[test]
    fn invalid_log_weights_are_refused() {
        let queries = compile_two(&CompilationConfig::default()).unwrap();
        let good = log_weights(0.6, 0.3);
        let mut nan = good.clone();
        nan[1][0][0] = f64::NAN;
        let mut infinite = good.clone();
        infinite[0][1][1] = f64::INFINITY;
        let mut shape = good.clone();
        shape[0][1].pop();
        for weights in [vec![good[0].clone()], nan, infinite, shape] {
            assert!(matches!(
                queries.forward(&weights),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}
