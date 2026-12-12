//! [`Error`], the errors that the functions of the crate return.
//!
//! # Meaning
//!
//! A function that can fail on what it is given returns [`Result<T>`](Result), whose error tells
//! what kind of failure it was and, in its message, which argument, distribution, clause or file
//! is at fault and why. Each kind is a variant of [`Error`], so that a caller can react to one
//! kind and pass the others on; the message is for the person reading it.
//!
//! The mistakes of a caller that a correct program never makes still panic, with a message. A
//! malformed input file also panics for now; it will become an error of its own.
//!
//! # Design notes
//!
//! Taken from aicad, so that the two libraries fail alike.
//!
//! - **One enum for the crate.** The failures are few and of few kinds, and a function such as
//!   the readers of the crate `schlandals-io` can fail in several of them, so one type serves
//!   every function, as `std::io::Error` does for I/O.
//! - **Non-exhaustive.** A new kind of failure is not a breaking change; a `match` on an
//!   [`Error`] needs a wildcard arm.
//! - **Plain data.** The variants hold a message, and the I/O error that caused the failure when
//!   there is one ([`std::error::Error::source`]), so an [`Error`] is `Send + Sync + 'static` and
//!   can cross threads and be boxed into any error type.

use std::fmt;
use std::path::PathBuf;

/// The errors that the functions of the crate return. See the [module documentation](self).
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The problem cannot be handled by the solver (an empty distribution, a clause that is not a
    /// Horn clause, a negative weight in a file, ...). The message names the distribution or the clause
    /// and says what is wrong with it.
    InvalidProblem(String),
    /// An argument is not one the function accepts. The message names the argument and says
    /// what is wrong with it.
    InvalidArgument(String),
    /// A computation stopped before giving the result it was asked for (an exact compilation
    /// stopped by its time limit). The message says what was stopped and by what.
    Incomplete(String),
    /// A file could not be read or written.
    Io {
        /// What was being done, for instance "read the problem".
        action: String,
        /// The file.
        path: PathBuf,
        /// The failure reported by the operating system.
        source: std::io::Error,
    },
}

/// The result of the functions of the crate that can fail.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// An [`Error::InvalidProblem`] with `message`.
    pub fn invalid_problem(message: impl Into<String>) -> Self {
        Self::InvalidProblem(message.into())
    }

    /// An [`Error::InvalidArgument`] with `message`.
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    /// An [`Error::Incomplete`] with `message`.
    pub fn incomplete(message: impl Into<String>) -> Self {
        Self::Incomplete(message.into())
    }

    /// An [`Error::Io`]: `action` on `path` failed with `source`.
    pub fn io(action: impl Into<String>, path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            action: action.into(),
            path: path.into(),
            source,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidProblem(message) => write!(f, "invalid problem: {message}"),
            Error::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Error::Incomplete(message) => write!(f, "incomplete: {message}"),
            Error::Io {
                action,
                path,
                source,
            } => write!(f, "could not {action} {}: {source}", path.display()),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn messages_say_what_failed() {
        assert_eq!(
            "invalid problem: clause 2 has no literal",
            Error::invalid_problem("clause 2 has no literal").to_string()
        );
        assert_eq!(
            "invalid argument: epsilon: must be at least 0, got -1",
            Error::invalid_argument("epsilon: must be at least 0, got -1").to_string()
        );
        assert_eq!(
            "incomplete: the compilation was stopped by its time limit",
            Error::incomplete("the compilation was stopped by its time limit").to_string()
        );
    }

    #[test]
    fn an_io_error_names_the_file_and_keeps_its_cause() {
        let cause = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
        let error = Error::io("read the problem", "a.cnf", cause);
        assert_eq!(
            "could not read the problem a.cnf: no such file",
            error.to_string()
        );
        assert!(error.source().is_some());
    }

    #[test]
    fn errors_can_cross_threads() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Error>();
    }
}
