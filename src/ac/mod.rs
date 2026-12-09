//! Arithmetic circuits: the result of a compilation ([`crate::compilation`]).
//!
//! # Meaning
//!
//! An [`ArithmeticCircuit`] computes, for given weights of the distributions, the weighted count
//! $f(w)$ of the models of the problem it was compiled from: the sum, over the models, of the
//! product of the weights of the values they choose. Its leaves are the weights $w_{dv}$ of the
//! values, and its other nodes are sums and products. Once compiled, a circuit is evaluated for
//! any weights in time linear in its size, without searching again; it also gives the gradient
//! of $f$ with respect to the weights, and the marginal probability of each value.
//!
//! A compilation stopped before the end gives two circuits instead, of a lower and an upper bound
//! on $f$ (see [`crate::compilation`]). Each is the weighted count of a set of assignments, some
//! of the models for the lower one, the models and some non-models for the upper one; what
//! follows holds for them with that set in place of the models.
//!
//! The values of weight 0 when the problem was compiled are impossible (see
//! [`crate::modelling::ProblemBuilder`]): they are not in the circuit, whatever the weights it is
//! evaluated with.
//!
//! # Gradient
//!
//! The circuit computes the derivatives of $f$ with respect to every node in two passes (Darwiche,
//! "A differential approach to inference in Bayesian networks", JACM 2003). The first goes up
//! and computes the value of every node. The second goes down from the root, for which
//! $\partial f / \partial \text{root} = 1$, and gives each input $c$ of a node $n$ the
//! contribution $\frac{\partial f}{\partial n} \frac{\partial n}{\partial c}$, which adds up over
//! the parents of $c$ (chain rule):
//!
//! - if $n$ is a sum, $\partial n / \partial c = 1$;
//! - if $n = \prod_{j=1}^k c_j$ is a product, $\partial n / \partial c_i = \prod_{j \ne i} c_j$,
//!   computed as the prefix product $\prod_{j < i} c_j$ times the suffix product
//!   $\prod_{j > i} c_j$: $2k$ products for the $k$ inputs, no division, and inputs of value 0
//!   need no special case.
//!
//! The leaf of value $v$ of distribution $d$ then holds $\partial f / \partial w_{dv}$. Every
//! derivative is a sum of products of non-negative weights, so it is at least 0 and has a
//! logarithm: the whole pass runs in log space, as the values.
//!
//! # Marginals
//!
//! Every model chooses exactly one value of each distribution, and the circuit has, on every
//! product of a model, exactly one leaf or one sum of leaves of each distribution (the
//! distributions that preprocessing left in no clause multiply the whole circuit by the sum of
//! their weights, a sum of leaves shared by all the models). So $f$ is linear in each weight:
//! $f = w_{dv} A + B$, where neither $A$ nor $B$ contains $w_{dv}$. Then:
//!
//! 1. $\partial f / \partial w_{dv} = A$;
//! 2. the terms of $f$ that contain $w_{dv}$ are the models that choose $v$ for $d$, and they weigh
//!    $w_{dv} A$ together;
//! 3. dividing by the weight $f$ of all the models,
//!    $$P(d = v \mid \text{models}) = \frac{w_{dv}}{f} \frac{\partial f}{\partial w_{dv}},$$
//!    computed as $\exp(\ln w_{dv} + \ln \partial f / \partial w_{dv} - \ln f)$: a number between
//!    0 and 1, even when $f$ is below the smallest `f64`.
//!
//! # Rounding
//!
//! The circuit computes in log space, as the search does (see
//! [Rounding](crate::search#rounding)): each node holds the natural logarithm of its value, so the
//! long products of small weights do not underflow, and [`ArithmeticCircuit::log_value`],
//! [`ArithmeticCircuit::log_evaluate`] and [`ArithmeticCircuit::log_gradient`] give the
//! logarithms when the values are below the smallest `f64`. The value of an exact circuit is
//! rounded to nearest. The circuit of a lower bound rounds every operation down, and that of an
//! upper bound every operation up (see [`crate::compilation::Compilation::Bounds`]), so that they
//! stay bounds despite the rounding. The gradient and the marginals are rounded to nearest: they
//! are not bounds.
//!
//! # Design notes
//!
//! - **The weights are an argument, and evaluation does not change the circuit**: each call works
//!   in its own buffer, so one circuit can be evaluated for several weights at once, from several
//!   threads.
//! - **Linear `f64` by default, with `log_*` variants**: the weights are given as they are, and
//!   the logarithms are there for the queries whose counts underflow.

pub(crate) mod circuit;
mod node;

pub use circuit::ArithmeticCircuit;
