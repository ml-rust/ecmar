//! Typed error definitions for the ECMAScript engine.

use std::fmt;

/// Convenience result alias returning [`EcmaError`].
pub type EcmaResult<T> = Result<T, EcmaError>;

/// Execution phase in which an [`EcmaError`] occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalPhase {
    /// Lexing, parsing, or static compilation error.
    Parse,
    /// ES module resolution, loading, or linking error.
    Resolution,
    /// Script or module evaluation runtime error.
    Runtime,
}

/// Error returned by lexing, parsing, compiling, or executing ECMAScript code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EcmaError {
    /// Syntax error during lexing or parsing.
    SyntaxError(String),
    /// Reference to an undeclared binding or invalid reference.
    ReferenceError(String),
    /// Operation applied to a value of the wrong type.
    TypeError(String),
    /// Numeric value or argument outside its permitted range.
    RangeError(String),
    /// Allocation would exceed the configured heap limit.
    OutOfMemory,
    /// Execution exhausted the configured cooperative fuel budget.
    FuelExhausted,
    /// Execution was stopped by a cooperative stop signal or timeout.
    Timeout,
    /// Uncaught value thrown by user code.
    Thrown(String),
    /// Named error raised by an embedder, such as a DOM exception.
    ///
    /// Script catches the object that the factory set with
    /// [`Vm::set_host_error_factory`](crate::Vm::set_host_error_factory) builds from it.
    Host {
        /// Value of the `name` property.
        name: String,
        /// Value of the `message` property.
        message: String,
    },
}

impl fmt::Display for EcmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SyntaxError(msg) => write!(f, "SyntaxError: {msg}"),
            Self::ReferenceError(msg) => write!(f, "ReferenceError: {msg}"),
            Self::TypeError(msg) => write!(f, "TypeError: {msg}"),
            Self::RangeError(msg) => write!(f, "RangeError: {msg}"),
            Self::OutOfMemory => write!(f, "OutOfMemory: heap limit exceeded"),
            Self::FuelExhausted => write!(f, "FuelExhausted: instruction budget depleted"),
            Self::Timeout => write!(f, "RangeError: script watchdog timeout"),
            Self::Thrown(msg) => write!(f, "{msg}"),
            Self::Host { name, message } => write!(f, "{name}: {message}"),
        }
    }
}

impl std::error::Error for EcmaError {}
