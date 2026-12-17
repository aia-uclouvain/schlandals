//! Modelling a problem: distributions and Horn clauses over their values.
//!
//! A [`Problem`] is built with a [`ProblemBuilder`] (see its documentation for the encoding). It
//! holds the structure only: how many values each distribution has, and the clauses. It is
//! immutable once built, and shared between searches, compilations and trainings through an
//! `Arc`.
//!
//! The [`Labels`] of its values are given apart, in a semiring (see [`crate::semiring`]), to each
//! search or compilation: [`Labels::from_weights`] makes them from numbers. The same problem can
//! so be counted for several labellings, and in several semirings. Reading a problem from a file
//! is left to the Python package (`schlandals.read`), which gives the problem and the weights of
//! the file.

pub(crate) mod builder;
mod clause;
mod distribution;
mod hashing;
pub(crate) mod index;
pub(crate) mod labels;
pub(crate) mod literal;
pub(crate) mod problem;
pub(crate) mod variable;

pub use builder::{DEFAULT_SEED, ProblemBuilder};
pub use labels::Labels;
pub use problem::Problem;
