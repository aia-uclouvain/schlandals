//! An implementation of a literal in Schlandals. That is, a variable and a
//! polarity. This is represented by a signed integer.

use super::index::VariableIndex;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct Literal(isize);

impl Literal {
    /// Returns true iff the literal has a positive polarity
    pub(crate) fn is_positive(&self) -> bool {
        self.0 > 0
    }

    /// Returns the varaible represented by the literal
    pub(crate) fn to_variable(self) -> VariableIndex {
        VariableIndex(self.0.unsigned_abs() - 1)
    }

    /// Returns the literal representing the variable with the given polarity
    pub(crate) fn from_variable(variable: VariableIndex, polarity: bool) -> Self {
        if polarity {
            Literal(variable.0 as isize + 1)
        } else {
            Literal(-(variable.0 as isize + 1))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_literal_knows_its_variable_and_polarity() {
        let positive = Literal::from_variable(VariableIndex(3), true);
        let negative = Literal::from_variable(VariableIndex(3), false);
        assert!(positive.is_positive());
        assert!(!negative.is_positive());
        assert_eq!(VariableIndex(3), positive.to_variable());
        assert_eq!(VariableIndex(3), negative.to_variable());
    }

    #[test]
    fn the_first_variable_is_a_valid_literal() {
        // Variable 0 is written 1 / -1, so that its two polarities differ.
        let positive = Literal::from_variable(VariableIndex(0), true);
        let negative = Literal::from_variable(VariableIndex(0), false);
        assert_ne!(positive, negative);
        assert_eq!(VariableIndex(0), negative.to_variable());
    }
}
