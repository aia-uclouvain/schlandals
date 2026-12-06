//! An implementation of a literal in Schlandals. That is, a variable and a
//! polarity. This is represented by a signed integer.

use super::index::VariableIndex;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Literal(isize);

impl Literal {
    /// Returns true iff the literal has a positive polarity
    pub fn is_positive(&self) -> bool {
        self.0 > 0
    }

    /// Returns the varaible represented by the literal
    pub fn to_variable(&self) -> VariableIndex {
        VariableIndex(self.0.unsigned_abs() - 1)
    }

    /// Returns the literal representing the variable with the given polarity
    pub fn from_variable(variable: VariableIndex, polarity: bool) -> Self {
        if polarity {
            Literal(variable.0 as isize + 1)
        } else {
            Literal(-(variable.0 as isize + 1))
        }
    }

    /// Returns the opposite of the current literal. That is, a literal representing the same
    /// variable but with opposite polarity
    pub fn opposite(&self) -> Literal {
        Literal(-self.0)
    }

    pub fn update_variable(&mut self, v: VariableIndex) {
        if self.is_positive() {
            self.0 = v.0 as isize + 1
        } else {
            self.0 = -(v.0 as isize + 1)
        }
    }
}

impl std::fmt::Display for Literal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)?;
        Ok(())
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

    #[test]
    fn the_opposite_keeps_the_variable_and_flips_the_polarity() {
        let l = Literal::from_variable(VariableIndex(2), true);
        assert_eq!(
            Literal::from_variable(VariableIndex(2), false),
            l.opposite()
        );
        assert_eq!(l, l.opposite().opposite());
    }

    #[test]
    fn renaming_the_variable_keeps_the_polarity() {
        let mut l = Literal::from_variable(VariableIndex(7), false);
        l.update_variable(VariableIndex(1));
        assert_eq!(Literal::from_variable(VariableIndex(1), false), l);
    }
}
