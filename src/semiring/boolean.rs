//! The Boolean semiring (see [`Boolean`]).

use super::{FromWeight, OrderedSemiring, Rounding, SelectiveSemiring, Semiring};
use crate::error::{Error, Result};

/// The Boolean semiring: $\oplus = \vee$, $\otimes = \wedge$, $\bar 0 = \bot$, $\bar 1 = \top$, ordered
/// by $\bot \le \top$.
///
/// Its count says whether the formula has a model whose values all have a non-zero label. The
/// compilation uses it to build the circuits of a semiring without an order: their structure
/// only depends on which branches have a model.
///
/// Its operations are exact, so rounding down or up changes nothing, and bounds are within any
/// epsilon only once they meet ($u \le \ell$): a Boolean count has no precision to trade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Boolean(pub bool);

impl Semiring for Boolean {
    fn zero() -> Self {
        Boolean(false)
    }

    fn one() -> Self {
        Boolean(true)
    }

    fn add(&self, other: &Self) -> Self {
        Boolean(self.0 || other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        Boolean(self.0 && other.0)
    }
}

impl OrderedSemiring for Boolean {
    fn leq(&self, other: &Self) -> bool {
        !self.0 || other.0
    }

    fn add_down(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn add_up(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn mul_down(&self, other: &Self) -> Self {
        self.mul(other)
    }

    fn mul_up(&self, other: &Self) -> Self {
        self.mul(other)
    }

    fn is_within(&self, lower: &Self, _epsilon: f64) -> bool {
        self.leq(lower)
    }

    /// 1 for $\top$ (a model exists), 0 for $\bot$
    fn diagnostic_value(&self) -> Option<f64> {
        Some(if self.0 { 1.0 } else { 0.0 })
    }
}

/// $a \vee b$ is $a$ or $b$
impl SelectiveSemiring for Boolean {}

impl FromWeight for Boolean {
    /// $\top$ for a positive weight, $\bot$ for 0
    fn from_weight(weight: f64, _rounding: Rounding) -> Result<Self> {
        if !(weight.is_finite() && weight >= 0.0) {
            return Err(Error::invalid_argument(format!(
                "weight: a Boolean label needs a finite weight at least 0, got {weight}"
            )));
        }
        Ok(Boolean(weight > 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::laws::{check_ordered, check_semiring, selects};

    #[test]
    fn the_laws_hold() {
        let elements = [Boolean(false), Boolean(true)];
        check_semiring(&elements, |a, b| a == b);
        check_ordered(&elements);
        assert!(selects(&elements));
    }

    #[test]
    fn labels_say_whether_a_weight_is_positive() {
        assert_eq!(
            Boolean(true),
            Boolean::from_weight(0.3, Rounding::Nearest).unwrap()
        );
        assert!(Boolean::from_weight(0.0, Rounding::Down).unwrap().is_zero());
        assert!(Boolean::from_weight(-1.0, Rounding::Up).is_err());
        // Bounds are within any epsilon only once they meet
        assert!(!Boolean(true).is_within(&Boolean(false), 10.0));
        assert!(Boolean(true).is_within(&Boolean(true), 0.0));
    }
}
