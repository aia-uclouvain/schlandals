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
//! - if $n = \prod_j c_j$ is a product, $\partial n / \partial c_i = \prod_{j \ne i} c_j$. When
//!   no input is 0, it is $n / c_i$. When one input $c_z$ is 0, it is 0 for every other input,
//!   and $\prod_{j \ne z} c_j$ for $c_z$; with two inputs or more of value 0, it is 0 for all.
//!
//! The leaf of value $v$ of distribution $d$ then holds $\partial f / \partial w_{dv}$.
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
//!    $$P(d = v \mid \text{models}) = \frac{w_{dv}}{f} \frac{\partial f}{\partial w_{dv}}.$$
//!
//! # Design notes
//!
//! - **The weights are an argument, and evaluation does not change the circuit**: each call works
//!   in its own buffer, so one circuit can be evaluated for several weights at once, from several
//!   threads.
//! - **The arithmetic is exact** (rationals) and the interface is in `f64`, so that the
//!   representation can change (floating point, log space) without changing the interface.

pub(crate) mod circuit;
mod node;

pub use circuit::ArithmeticCircuit;
