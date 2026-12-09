//! Non-negative values in log space, with sums and products rounded to nearest, down or up.
//!
//! # Meaning
//!
//! The counts of the solver are sums of products of non-negative weights: the bounds of the
//! search and the values of the circuits. A [`LogValue`] holds such a value $v$ as
//! $x = \ln v$, so that the long products of small probabilities do not underflow:
//!
//! - zero is $x = -\infty$, and one is $x = 0$;
//! - the product of $v_a$ and $v_b$ is $x_a + x_b$;
//! - the sum of $v_1, \dots, v_n$ is the log-sum-exp
//!   $$\ln \sum_i e^{x_i} = m + \ln\Big(1 + \sum_{i \ne k} e^{x_i - m}\Big), \qquad
//!   m = x_k = \max_i x_i.$$
//!   Every $e^{x_i - m}$ is at most 1, so nothing overflows, and the largest term is taken out
//!   as the 1 of `ln_1p`, which keeps the precision when the other terms are small (Blanchard,
//!   Higham and Higham, "Accurately computing the log-sum-exp and softmax functions", IMA Journal
//!   of Numerical Analysis, 2021).
//!
//! Each operation comes in three versions: to nearest, for exact values and gradients; rounded
//! down, whose result is at most the exact one, for lower bounds; and rounded up, at least the
//! exact one, for upper bounds. A lower bound computed with the `_down` operations and an upper
//! bound with the `_up` ones then stay bounds despite the rounding, and the first is never above
//! the second when they count the same thing.
//!
//! # Rounding, step by step
//!
//! $u = 2^{-53}$ is the unit roundoff of `f64`: a correctly rounded operation has a relative
//! error of at most $u$.
//!
//! **Products.** IEEE 754 addition is correctly rounded (Goldberg, "What every computer scientist
//! should know about floating-point arithmetic", ACM Computing Surveys, 1991): the computed sum
//! $\hat x$ of $x_a + x_b$ is within half an ulp of it. The next `f64` below $\hat x$ is then at
//! most $x_a + x_b$, and the next above at least: the rounded-down and rounded-up products. A
//! product with zero is $-\infty$, exactly, in all three versions.
//!
//! **Sums.** They need `exp` and `ln_1p`, whose accuracy IEEE 754 does not fix and Rust documents
//! as platform-dependent. We assume that each is within [`LIBM_ULPS`] ulps of the exact result
//! (glibc documents at most 1 on x86-64); this is the one assumption of the module. For
//! $n$ terms with result $r$:
//!
//! 1. Each $e^{x_i - m}$ has a relative error of at most $a u$, with $a$ = [`LIBM_ULPS`]. The
//!    subtraction $x_i - m = d_i$ is rounded too, which perturbs the term by a relative
//!    $u |d_i|$, an absolute $u |d_i| e^{d_i} \le u / e$ (the maximum of $|d| e^d$ for $d \le 0$
//!    is $1 / e$): at most $u$ per term, in the scale of the largest one.
//! 2. Adding the $n - 1$ terms to $t = \sum_{i \ne k} e^{d_i}$ adds a relative error of at most
//!    $(n - 2) u$ (Higham, "Accuracy and Stability of Numerical Algorithms", 2002, chapter 4,
//!    for terms of the same sign). So, with the errors of step 1, the computed $\hat t$ is within
//!    $(a + n) u$ of $t$, relative to $1 + t$ (the terms of step 1 are relative to the largest,
//!    1, which is at most $1 + t$).
//! 3. $\ln(1 + \hat t) - \ln(1 + t) = \ln\big(1 + (\hat t - t) / (1 + t)\big)$, at most
//!    $(a + n) u$ in absolute value, as $|\ln(1 + y)| \le |y|$ for small $y$ (up to second order).
//!    `ln_1p` adds $a$ ulps of its result, at most $a u \ln n$ since $\ln(1 + t) \le \ln n$.
//! 4. The final addition $m + \ln(1 + \hat t)$ adds at most $u |r|$.
//!
//! The absolute error of $r$ is so at most $(a + n + a \ln n + |r|) u$, up to second-order
//! terms; the bound used, $\delta$, is twice that. An absolute error $\delta$ of $\ln v$ is a
//! relative error $e^{\delta} - 1 \approx \delta$ of $v$. The rounded-down sum is the next `f64`
//! below the computed $r - \delta$, and the rounded-up one the next above $r + \delta$.
//!
//! The same argument gives the conversions: [`LogValue::from_linear_down`] widens `ln` by its
//! $a$ ulps, and [`LogValue::to_linear_down`] widens `exp` by its own.

/// The largest error, in ulps of the exact result, assumed of `f64::exp`, `f64::ln` and
/// `f64::ln_1p` (see the module documentation).
pub(crate) const LIBM_ULPS: f64 = 2.0;

/// The unit roundoff of `f64`, $2^{-53}$
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// A non-negative value $v$, stored as $\ln v$ (see the module documentation)
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub(crate) struct LogValue(f64);

impl LogValue {
    /// 0, whose logarithm is $-\infty$
    pub(crate) const ZERO: Self = Self(f64::NEG_INFINITY);
    /// 1, whose logarithm is 0
    pub(crate) const ONE: Self = Self(0.0);

    /// The value whose logarithm is `ln`
    pub(crate) fn from_ln(ln: f64) -> Self {
        debug_assert!(!ln.is_nan() && ln != f64::INFINITY, "the logarithm {ln}");
        Self(ln)
    }

    /// The logarithm of the value
    pub(crate) fn ln(self) -> f64 {
        self.0
    }

    /// Whether the value is 0
    pub(crate) fn is_zero(self) -> bool {
        self.0 == f64::NEG_INFINITY
    }

    /// `value`, at least 0, rounded to nearest
    pub(crate) fn from_linear(value: f64) -> Self {
        debug_assert!(value >= 0.0, "the value {value}");
        Self(value.ln())
    }

    /// `value`, at least 0, rounded down
    pub(crate) fn from_linear_down(value: f64) -> Self {
        let ln = Self::from_linear(value).0;
        Self(down(ln, LIBM_ULPS * ulp(ln)))
    }

    /// `value`, at least 0, rounded up
    pub(crate) fn from_linear_up(value: f64) -> Self {
        let ln = Self::from_linear(value).0;
        Self(up(ln, LIBM_ULPS * ulp(ln)))
    }

    /// The sum of the linear `values`, each at least 0, rounded down: the sum of the weights of
    /// the remaining values of a distribution (see [`LogValue::linear_sum_up`])
    pub(crate) fn linear_sum_down(values: impl IntoIterator<Item = f64>) -> Self {
        let (sum, error) = linear_sum(values);
        Self(down(sum.0, error))
    }

    /// The sum of the linear `values`, each at least 0, rounded up. The sum of $n$ non-negative
    /// `f64` has a relative error of at most $(n - 1) u$ (Higham, chapter 4), an absolute error of
    /// $\ln$ of the same size, and `ln` adds its [`LIBM_ULPS`] ulps; the bound used is twice that.
    pub(crate) fn linear_sum_up(values: impl IntoIterator<Item = f64>) -> Self {
        let (sum, error) = linear_sum(values);
        Self(up(sum.0, error))
    }

    /// Whether this upper bound is within $(1 + \varepsilon)^2$ times `lower`, with
    /// $\varepsilon$ = `epsilon`: $\ln u \le \ln \ell + 2 \ln(1 + \varepsilon)$, with the right
    /// side rounded down (`ln_1p` within its [`LIBM_ULPS`] ulps, and the addition). So the test
    /// never passes for bounds beyond the factor.
    pub(crate) fn is_within(self, lower: Self, epsilon: f64) -> bool {
        let margin = 2.0 * epsilon.ln_1p();
        let margin = down(margin, 2.0 * LIBM_ULPS * ulp(margin));
        self.0 <= down(lower.0 + margin, 0.0)
    }

    /// The value, rounded to nearest; 0 if it is below the smallest `f64`
    pub(crate) fn to_linear(self) -> f64 {
        self.0.exp()
    }

    /// The value, rounded down
    pub(crate) fn to_linear_down(self) -> f64 {
        let value = self.to_linear();
        down(value, LIBM_ULPS * ulp(value)).max(0.0)
    }

    /// The value, rounded up
    pub(crate) fn to_linear_up(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let value = self.to_linear();
        up(value, LIBM_ULPS * ulp(value))
    }

    /// The product with `other`, rounded to nearest
    pub(crate) fn mul(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }

    /// The product with `other`, rounded down
    pub(crate) fn mul_down(self, other: Self) -> Self {
        let product = self.mul(other);
        if product.is_zero() {
            product
        } else {
            Self(product.0.next_down())
        }
    }

    /// The product with `other`, rounded up
    pub(crate) fn mul_up(self, other: Self) -> Self {
        let product = self.mul(other);
        if product.is_zero() {
            product
        } else {
            Self(product.0.next_up())
        }
    }

    /// The product of `values`, rounded to nearest; 1 if there is none
    // The circuits use it, in the next step of the move to log space
    #[allow(dead_code)]
    pub(crate) fn product(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::ONE, Self::mul)
    }

    /// The product of `values`, rounded down
    pub(crate) fn product_down(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::ONE, Self::mul_down)
    }

    /// The product of `values`, rounded up
    pub(crate) fn product_up(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::ONE, Self::mul_up)
    }

    /// The sum with `other`, rounded to nearest
    // The circuits use it, in the next step of the move to log space
    #[allow(dead_code)]
    pub(crate) fn add(self, other: Self) -> Self {
        Self::sum([self, other])
    }

    /// The sum with `other`, rounded down
    pub(crate) fn add_down(self, other: Self) -> Self {
        Self::sum_down([self, other])
    }

    /// The sum with `other`, rounded up
    pub(crate) fn add_up(self, other: Self) -> Self {
        Self::sum_up([self, other])
    }

    /// The sum of `values`, rounded to nearest; 0 if there is none
    // The circuits use it, in the next step of the move to log space
    #[allow(dead_code)]
    pub(crate) fn sum(values: impl IntoIterator<Item = Self>) -> Self {
        log_sum_exp(values).0
    }

    /// The sum of `values`, rounded down
    pub(crate) fn sum_down(values: impl IntoIterator<Item = Self>) -> Self {
        let (sum, error) = log_sum_exp(values);
        if error == 0.0 {
            sum
        } else {
            Self(down(sum.0, error))
        }
    }

    /// The sum of `values`, rounded up
    pub(crate) fn sum_up(values: impl IntoIterator<Item = Self>) -> Self {
        let (sum, error) = log_sum_exp(values);
        if error == 0.0 {
            sum
        } else {
            Self(up(sum.0, error))
        }
    }
}

/// The log-sum-exp of `values` rounded to nearest, and the bound $\delta$ on its absolute error
/// (see the module documentation). The sum of no value, or of zeros only, is 0, and the sum of a
/// single non-zero value is that value: both are exact, with an error of 0.
fn log_sum_exp(values: impl IntoIterator<Item = LogValue>) -> (LogValue, f64) {
    let values = values
        .into_iter()
        .filter(|v| !v.is_zero())
        .collect::<Vec<LogValue>>();
    let Some(k) = (0..values.len()).max_by(|a, b| values[*a].0.total_cmp(&values[*b].0)) else {
        return (LogValue::ZERO, 0.0);
    };
    if values.len() == 1 {
        return (values[0], 0.0);
    }
    let m = values[k].0;
    let rest = values
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != k)
        .map(|(_, v)| (v.0 - m).exp())
        .sum::<f64>();
    let result = m + rest.ln_1p();
    let n = values.len() as f64;
    let error = 2.0 * (LIBM_ULPS + n + LIBM_ULPS * n.ln() + result.abs()) * UNIT_ROUNDOFF;
    (LogValue(result), error)
}

/// The logarithm of the sum of the linear `values` rounded to nearest, and the bound on its
/// absolute error (see [`LogValue::linear_sum_up`])
fn linear_sum(values: impl IntoIterator<Item = f64>) -> (LogValue, f64) {
    let (sum, n) = values.into_iter().fold((0.0, 0usize), |(sum, n), v| {
        debug_assert!(v >= 0.0, "the value {v}");
        (sum + v, n + 1)
    });
    let ln = sum.ln();
    let error = 2.0 * ((n.saturating_sub(1)) as f64 * UNIT_ROUNDOFF + LIBM_ULPS * ulp(ln));
    (LogValue(ln), error)
}

/// The distance from `x` to the next `f64` away from 0, the ulp of `x`
fn ulp(x: f64) -> f64 {
    if x.is_infinite() {
        0.0
    } else {
        x.abs().next_up() - x.abs()
    }
}

/// The next `f64` below `x - error`: at most `x - error` despite the rounding of the subtraction
fn down(x: f64, error: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        x
    } else {
        (x - error).next_down()
    }
}

/// The next `f64` above `x + error`: at least `x + error` despite the rounding of the addition
fn up(x: f64, error: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        x
    } else {
        (x + error).next_up()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use malachite::Float;
    use malachite::rational::Rational;

    /// The precision of the oracle, in bits: its errors are below $2^{-250}$, far below those
    /// of the `f64` operations it checks
    const PRECISION: u64 = 256;

    /// $\ln \sum_i e^{x_i}$ with `PRECISION` bits, from the exact values of the `f64` logarithms
    fn oracle_log_sum_exp(values: &[LogValue]) -> Float {
        // A single term is its own sum (exp then ln at 256 bits would be off by 2^-250)
        let non_zero = values.iter().filter(|v| !v.is_zero()).collect::<Vec<_>>();
        if non_zero.len() == 1 {
            return Float::from(non_zero[0].0);
        }
        let mut sum = Float::from(0.0f64);
        for v in values.iter().filter(|v| !v.is_zero()) {
            let (e, _) = Float::from(v.0).exp_prec(PRECISION);
            sum = sum.add_prec(e, PRECISION).0;
        }
        sum.ln_prec(PRECISION).0
    }

    /// Small deterministic generator (xorshift), as in the oracle tests
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Uniform in [lo, hi)
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * ((self.next() >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    /// Logarithms of probabilities over many orders of magnitude, some of them close together,
    /// and a few zeros
    fn random_values(rng: &mut Rng, n: usize) -> Vec<LogValue> {
        let scale = [1.0, 30.0, 700.0][(rng.next() % 3) as usize];
        (0..n)
            .map(|_| match rng.next() % 10 {
                0 => LogValue::ZERO,
                1 => LogValue::ONE,
                _ => LogValue(rng.uniform(-scale, 0.0)),
            })
            .collect()
    }

    #[test]
    fn zero_and_one_are_the_identities() {
        let x = LogValue(-1.5);
        assert_eq!(x, x.mul(LogValue::ONE));
        assert!(x.mul(LogValue::ZERO).is_zero());
        assert!(x.mul_up(LogValue::ZERO).is_zero() && x.mul_down(LogValue::ZERO).is_zero());
        for sum in [LogValue::sum, LogValue::sum_down, LogValue::sum_up] {
            assert_eq!(x, sum(vec![x, LogValue::ZERO]));
            assert!(sum(vec![]).is_zero());
        }
        assert_eq!(LogValue::ONE, LogValue::product([]));
        assert_eq!(0.0, LogValue::ZERO.to_linear());
        assert_eq!(1.0, LogValue::ONE.to_linear());
    }

    #[test]
    fn values_far_below_the_smallest_f64_are_not_zero() {
        // 0.001^200 = 1e-600 underflows in linear space, not in log space
        let small = LogValue::product(vec![LogValue::from_linear(0.001); 200]);
        assert!(!small.is_zero());
        assert!((small.ln() - 200.0 * 0.001f64.ln()).abs() < 1e-9);
        assert_eq!(0.0, small.to_linear());
        // and sums of them keep their scale: 1e-600 + 1e-600 = 2e-600
        let double = small.add(small);
        assert!((double.ln() - small.ln() - 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn rounded_products_bound_the_exact_product() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..10_000 {
            let (a, b) = (
                LogValue(rng.uniform(-700.0, 0.0)),
                LogValue(rng.uniform(-1.0, 0.0)),
            );
            // The sum of two f64 is a rational, exactly
            let exact = Rational::try_from(a.0).unwrap() + Rational::try_from(b.0).unwrap();
            let (low, high) = (a.mul_down(b).0, a.mul_up(b).0);
            assert!(Rational::try_from(low).unwrap() <= exact, "{a:?} {b:?}");
            assert!(exact <= Rational::try_from(high).unwrap(), "{a:?} {b:?}");
            assert!(
                low < high && high - low <= 4.0 * ulp(a.mul(b).0),
                "{a:?} {b:?}"
            );
        }
    }

    #[test]
    fn rounded_sums_bound_the_exact_sum() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for _ in 0..2_000 {
            let n = 1 + (rng.next() % 40) as usize;
            let values = random_values(&mut rng, n);
            let exact = oracle_log_sum_exp(&values);
            let (low, near, high) = (
                LogValue::sum_down(values.clone()).0,
                LogValue::sum(values.clone()).0,
                LogValue::sum_up(values.clone()).0,
            );
            if values.iter().all(|v| v.is_zero()) {
                assert!(low.is_infinite() && near.is_infinite() && high.is_infinite());
                continue;
            }
            assert!(exact >= low && exact <= high, "{values:?}: {low} {high}");
            // The bounds are not wider than the error bound around the nearest result
            let (_, error) = log_sum_exp(values.clone());
            // (the last step to the next f64 is an ulp of the result, or of the error when the
            // result is 0)
            let step = ulp(near).max(ulp(error));
            assert!(high - low <= 2.0 * error + 4.0 * step, "{values:?}");
        }
    }

    #[test]
    fn equal_values_sum_to_n_times_the_value() {
        // ln(n e^x) = x + ln n, for sums of many equal small terms
        for n in [2usize, 10, 1000] {
            let x = LogValue(-500.0);
            let values = vec![x; n];
            let exact = oracle_log_sum_exp(&values);
            let near = LogValue::sum(values.clone()).0;
            assert!(
                (near - (-500.0 + (n as f64).ln())).abs() < 1e-10,
                "{n}: {near}"
            );
            assert!(exact >= LogValue::sum_down(values.clone()).0);
            assert!(exact <= LogValue::sum_up(values).0);
        }
    }

    #[test]
    fn the_test_of_the_epsilon_never_accepts_wider_bounds() {
        let w = |x: f64| LogValue::from_linear(x);
        // 1.21 = 1.1^2: within for 0.1, not for 0.09; equal bounds are within any epsilon
        // above 0, and only zero bounds are within epsilon 0 (the test is strict there)
        assert!(w(1.2).is_within(w(1.0), 0.1));
        assert!(!w(1.2).is_within(w(1.0), 0.09));
        assert!(w(0.5).is_within(w(0.5), 1e-9));
        assert!(!w(0.5).is_within(w(0.5), 0.0));
        assert!(LogValue::ZERO.is_within(LogValue::ZERO, 0.0));
        assert!(!w(0.1).is_within(LogValue::ZERO, 1.0));
        // At the limit, the test fails rather than accept bounds a hair wider than the factor
        let lower = w(0.3);
        let upper = LogValue(lower.0 + 2.0 * 0.5f64.ln_1p());
        assert!(!upper.is_within(lower, 0.5));
    }

    #[test]
    fn rounded_linear_sums_bound_the_exact_sum() {
        let mut rng = Rng(0x0F0F_1234_ABCD_9876);
        for _ in 0..2_000 {
            let n = 1 + (rng.next() % 12) as usize;
            let values = (0..n).map(|_| rng.uniform(0.0, 1.0)).collect::<Vec<f64>>();
            let mut exact = Float::from(0.0f64);
            for v in values.iter() {
                exact = exact.add_prec(Float::from(*v), PRECISION).0;
            }
            let exact = exact.ln_prec(PRECISION).0;
            let low = LogValue::linear_sum_down(values.clone()).0;
            let high = LogValue::linear_sum_up(values.clone()).0;
            assert!(exact >= low && exact <= high, "{values:?}: {low} {high}");
        }
        assert!(LogValue::linear_sum_down([0.0, 0.0]).is_zero());
        assert!(LogValue::linear_sum_up([]).is_zero());
    }

    #[test]
    fn rounded_conversions_bound_the_exact_value() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for _ in 0..2_000 {
            let value = rng.uniform(0.0, 1.0) * [1.0, 1e-100, 1e-300][(rng.next() % 3) as usize];
            let exact = Float::from(value).ln_prec(PRECISION).0;
            assert!(exact >= LogValue::from_linear_down(value).0, "{value}");
            assert!(exact <= LogValue::from_linear_up(value).0, "{value}");
            let x = LogValue(rng.uniform(-700.0, 0.0));
            let exact = Float::from(x.0).exp_prec(PRECISION).0;
            assert!(
                exact >= x.to_linear_down() && exact <= x.to_linear_up(),
                "{x:?}"
            );
        }
        assert!(LogValue::from_linear_down(0.0).is_zero());
        assert_eq!(0.0, LogValue::ZERO.to_linear_up());
    }

    #[test]
    fn a_lower_bound_is_never_above_the_upper_bound_of_the_same_count() {
        // The same sum of products, rounded down and up: 0.95 = 0.9 * 1 + 0.05 * 0.5 + 0.05 * 0.5
        let w = |x: f64| LogValue::from_linear(x);
        let terms = [(w(0.9), w(1.0)), (w(0.05), w(0.5)), (w(0.05), w(0.5))];
        let low = LogValue::sum_down(terms.iter().map(|(a, b)| a.mul_down(*b)));
        let high = LogValue::sum_up(terms.iter().map(|(a, b)| a.mul_up(*b)));
        assert!(low < high);
        assert!(low.to_linear_down() <= 0.95 && 0.95 <= high.to_linear_up());
    }
}
