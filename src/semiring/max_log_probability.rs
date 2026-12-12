//! The max-product semiring in log space (see [`MaxLogProbability`]).

use super::{FromWeight, LogProbability, OrderedSemiring, Rounding, SelectiveSemiring, Semiring};
use crate::error::Result;

/// The max-product semiring in log space: $\oplus = \max$ and $\otimes = \times$ on non-negative
/// values, kept as their natural logarithms, so that $\otimes$ is the sum of the logarithms.
///
/// Its count is the weight of the most probable model, $\max_m \prod_d \lambda_{d, m(d)}$ (the
/// most probable explanation over the distributions), and the backward pass of a circuit gives,
/// for each value, the weight of the best model that chooses it (max-marginals).
///
/// $\max$ is exact: rounding down or up only steps the products, as [`LogProbability`] does.
/// [`is_within`](OrderedSemiring::is_within) is the test of [`LogProbability`],
/// $u \le \ell (1 + \varepsilon)^2$.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct MaxLogProbability(LogProbability);

impl MaxLogProbability {
    /// The value whose logarithm is `ln`
    pub fn from_ln(ln: f64) -> Self {
        Self(LogProbability::from_ln(ln))
    }

    /// The logarithm of the value
    pub fn ln(self) -> f64 {
        self.0.ln()
    }
}

impl Semiring for MaxLogProbability {
    fn zero() -> Self {
        Self(LogProbability::ZERO)
    }

    fn one() -> Self {
        Self(LogProbability::ONE)
    }

    /// The larger of the two, exactly
    fn add(&self, other: &Self) -> Self {
        if self.0.leq(&other.0) { *other } else { *self }
    }

    fn mul(&self, other: &Self) -> Self {
        Self(self.0.mul(&other.0))
    }
}

impl OrderedSemiring for MaxLogProbability {
    fn leq(&self, other: &Self) -> bool {
        self.0.leq(&other.0)
    }

    fn add_down(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn add_up(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn mul_down(&self, other: &Self) -> Self {
        Self(self.0.mul_down(&other.0))
    }

    fn mul_up(&self, other: &Self) -> Self {
        Self(self.0.mul_up(&other.0))
    }

    fn is_within(&self, lower: &Self, epsilon: f64) -> bool {
        self.0.is_within(&lower.0, epsilon)
    }

    /// The weight of the model, 0 below the smallest `f64`
    fn diagnostic_value(&self) -> Option<f64> {
        Some(self.0.to_linear())
    }
}

/// $\max(a, b)$ is $a$ or $b$, computed exactly
impl SelectiveSemiring for MaxLogProbability {}

impl FromWeight for MaxLogProbability {
    /// The logarithm of `weight`, as for [`LogProbability`]
    fn from_weight(weight: f64, rounding: Rounding) -> Result<Self> {
        LogProbability::from_weight(weight, rounding).map(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::laws::{check_ordered, check_semiring, selects};

    fn elements() -> Vec<MaxLogProbability> {
        [f64::NEG_INFINITY, -800.0, -3.5, -1.0, -0.25, 0.0, 0.5]
            .into_iter()
            .map(MaxLogProbability::from_ln)
            .collect()
    }

    #[test]
    fn the_laws_hold() {
        check_semiring(&elements(), |a, b| {
            (a.ln() - b.ln()).abs() < 1e-12 || a == b
        });
        check_ordered(&elements());
        assert!(selects(&elements()));
    }

    #[test]
    fn the_sum_is_the_maximum_and_the_product_the_product() {
        let w = |x: f64| MaxLogProbability::from_weight(x, Rounding::Nearest).unwrap();
        assert_eq!(w(0.7), w(0.2).add(&w(0.7)));
        assert!((w(0.2).mul(&w(0.5)).ln() - 0.1f64.ln()).abs() < 1e-15);
        // The best of the models {0.2 * 0.5, 0.3 * 0.25}
        let best = MaxLogProbability::sum([w(0.2).mul(&w(0.5)), w(0.3).mul(&w(0.25))]);
        assert!((best.ln() - 0.1f64.ln()).abs() < 1e-15);
        assert!(w(0.0).is_zero());
    }
}
