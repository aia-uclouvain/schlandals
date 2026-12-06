//! Schlandals: a projected weighted model counter for probabilistic inference.
//!
//! A problem is a set of Horn clauses over Boolean variables, some of which are grouped into
//! distributions; its probability is the mass of the assignments of the distributions that
//! satisfy the clauses. The crate computes it, or bounds on it.
//!
//! # Module map
//!
//! Public:
//!
//! - [`modelling`]: build a [`Problem`](modelling::Problem) with a
//!   [`ProblemBuilder`](modelling::ProblemBuilder), or read one from a file with
//!   [`read_problem`].
//! - [`search`]: [`search::solve`] a problem with a [`search::SearchConfig`].
//! - [`diagnostics`]: record statistics of the runs to a JSON-lines file.
//! - [`error`]: the [`Error`] the functions return.
//!
//! Internal, from the bottom up: `sparse_set`, `search_state` (the reversible state of a
//! search), `caching`, `components`, `parsers` and `propagator`, `branching` and `preprocess`,
//! `solver`, then `learner`.

pub mod ac;
pub mod args;
mod branching;
mod caching;
pub mod common;
pub mod components;
pub mod diagnostics;
pub mod error;
pub mod learner;
mod logger;
pub mod modelling;
mod parsers;
mod preprocess;
mod propagator;
mod run;
pub mod search;
pub mod search_state;
mod solver;
mod sparse_set;

pub use common::*;
pub use error::{Error, Result};
pub use learner::parse_csv;
pub use logger::PEAK_ALLOC;
pub use parsers::read_problem;
pub use run::learn;
