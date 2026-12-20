//! Schlandals: a projected weighted model counter for probabilistic inference.
//!
//! A problem is a set of Horn clauses over Boolean variables, some of which are grouped into
//! distributions; its probability is the mass of the assignments of the distributions that
//! satisfy the clauses. The crate computes it, or bounds on it.
//!
//! In the terms of projected weighted model counting (Dubray, Schaus and Nijssen, "Probabilistic
//! Inference by Projected Weighted Model Counting on Horn Clauses", CP 2023), the values of the
//! distributions are the *probabilistic* variables, the projection set, which carry the weights;
//! the other variables are *existential*: they are quantified away, and an assignment of the
//! probabilistic variables counts once if some assignment of the existential ones extends it to
//! a model,
//! $$\sum_{x} w(x) \, [\exists y \, . \, \varphi(x, y)].$$
//!
//! # Module map
//!
//! Public:
//!
//! - [`modelling`]: build a [`Problem`](modelling::Problem) with a
//!   [`ProblemBuilder`](modelling::ProblemBuilder), and label its values with
//!   [`Labels`](modelling::Labels). The crate knows no file format: the Python package
//!   (`schlandals.read`) reads problems and their weights from files.
//! - [`search`]: [`search::solve`] a problem with a [`search::SearchConfig`].
//! - [`compilation`]: [`compilation::compile`] a problem into an arithmetic circuit with a
//!   [`compilation::CompilationConfig`].
//! - [`ac`]: the [`ac::ArithmeticCircuit`], evaluated for labels of any semiring, with the
//!   outside value (the gradient, for probabilities) of each value.
//! - [`learning`]: [`learning::Queries`] compiled once and evaluated, with their derivatives,
//!   for the weights a neural network gives.
//! - [`semiring`]: the semirings the counts are computed in ([`semiring::LogProbability`] for
//!   probabilities, [`semiring::MaxLogProbability`] for the most probable model).
//! - [`diagnostics`]: record statistics of the runs to a JSON-lines file.
//! - [`error`]: the [`Error`] the functions return.
//! - [`parallel`]: the number of threads of the worker pool ([`set_num_threads`]).
//!
//! Internal, from the bottom up: `incidence`, `occurrences` and `search_state` (the reversible state of a
//! search), `caching`, `components`, `propagator`, `branching` and `preprocess`,
//! then `solver`, which `search`, `compilation` and `learning` drive.

#![cfg_attr(not(test), warn(unreachable_pub))]

pub mod ac;
#[cfg(feature = "python")]
mod bindings;
mod branching;
mod caching;
mod common;
pub mod compilation;
mod components;
mod decomposition;
pub mod diagnostics;
pub mod error;
mod incidence;
pub mod learning;
mod logger;
pub mod modelling;
mod occurrences;
pub mod parallel;
mod preprocess;
mod propagator;
pub mod search;
mod search_state;
pub mod semiring;
mod solver;
pub mod structure;

pub use error::{Error, Result};
pub use parallel::{default_num_threads, num_threads, set_num_threads};
