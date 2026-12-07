//! Modelling a problem: distributions and Horn clauses over their values.
//!
//! A [`Problem`] is built with a [`ProblemBuilder`] (see its documentation for the encoding), or
//! read from a file with [`crate::read_problem`]. It is immutable once built, and shared between
//! searches, compilations and trainings through an `Arc`. [`Problem::weights`] and
//! [`Problem::with_weights`] read and replace the weights of its distributions.

pub(crate) mod builder;
mod clause;
mod distribution;
mod hashing;
pub(crate) mod index;
pub(crate) mod literal;
pub(crate) mod problem;
pub(crate) mod variable;

pub use builder::{DEFAULT_SEED, ProblemBuilder};
pub use problem::Problem;
