//! The probability semiring in log space (see [`LogProbability`]).

use super::{FromWeight, OrderedSemiring, Rounding, Semiring};
use crate::error::{Error, Result};

/// The largest error, in ulps of the exact result, assumed of `f64::exp`, `f64::ln` and
/// `f64::ln_1p` (see [`LogProbability`]).
pub const LIBM_ULPS: f64 = 2.0;

/// The unit roundoff of `f64`, $2^{-53}$
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// The probability semiring in log space: non-negative values, with sums and products rounded to
/// nearest, down or up.
///
/// # Meaning
///
/// The counts of the solver are sums of products of non-negative weights: the bounds of the
/// search and the values of the circuits. A [`LogProbability`] holds such a value $v$ as
/// $x = \ln v$, so that the long products of small probabilities do not underflow:
///
/// - zero is $x = -\infty$, and one is $x = 0$;
/// - the product of $v_a$ and $v_b$ is $x_a + x_b$;
/// - the sum of $v_1, \dots, v_n$ is the log-sum-exp
///   $$\ln \sum_i e^{x_i} = m + \ln\Big(1 + \sum_{i \ne k} e^{x_i - m}\Big), \qquad
///   m = x_k = \max_i x_i.$$
///   Every $e^{x_i - m}$ is at most 1, so nothing overflows, and the largest term is taken out
///   as the 1 of `ln_1p`, which keeps the precision when the other terms are small (Blanchard,
///   Higham and Higham, "Accurately computing the log-sum-exp and softmax functions", IMA Journal
///   of Numerical Analysis, 2021).
///
/// Each operation comes in three versions: to nearest, for exact values and gradients; rounded
/// down, whose result is at most the exact one, for lower bounds; and rounded up, at least the
/// exact one, for upper bounds. A lower bound computed with the `_down` operations and an upper
/// bound with the `_up` ones then stay bounds despite the rounding, and the first is never above
/// the second when they count the same thing.
///
/// # Rounding, step by step
///
/// $u = 2^{-53}$ is the unit roundoff of `f64`: a correctly rounded operation has a relative
/// error of at most $u$.
///
/// **Products.** IEEE 754 addition is correctly rounded (Goldberg, "What every computer scientist
/// should know about floating-point arithmetic", ACM Computing Surveys, 1991): the computed sum
/// $\hat x$ of $x_a + x_b$ is within half an ulp of it. The next `f64` below $\hat x$ is then at
/// most $x_a + x_b$, and the next above at least: the rounded-down and rounded-up products. A
/// product with zero is $-\infty$, exactly, in all three versions.
///
/// **Sums.** They need `exp` and `ln_1p`, whose accuracy IEEE 754 does not fix and Rust documents
/// as platform-dependent. We assume that each is within [`LIBM_ULPS`] ulps of the exact result
/// (glibc documents at most 1 on x86-64); this is the one assumption of the type. For
/// $n$ terms with result $r$:
///
/// 1. Each $e^{x_i - m}$ has a relative error of at most $a u$, with $a$ = [`LIBM_ULPS`]. The
///    subtraction $x_i - m = d_i$ is rounded too, which perturbs the term by a relative
///    $u |d_i|$, an absolute $u |d_i| e^{d_i} \le u / e$ (the maximum of $|d| e^d$ for $d \le 0$
///    is $1 / e$): at most $u$ per term, in the scale of the largest one.
/// 2. Adding the $n - 1$ terms to $t = \sum_{i \ne k} e^{d_i}$ adds a relative error of at most
///    $(n - 2) u$ (Higham, "Accuracy and Stability of Numerical Algorithms", 2002, chapter 4,
///    for terms of the same sign). So, with the errors of step 1, the computed $\hat t$ is within
///    $(a + n) u$ of $t$, relative to $1 + t$ (the terms of step 1 are relative to the largest,
///    1, which is at most $1 + t$).
/// 3. $\ln(1 + \hat t) - \ln(1 + t) = \ln\big(1 + (\hat t - t) / (1 + t)\big)$, at most
///    $(a + n) u$ in absolute value, as $|\ln(1 + y)| \le |y|$ for small $y$ (up to second order).
///    `ln_1p` adds $a$ ulps of its result, at most $a u \ln n$ since $\ln(1 + t) \le \ln n$.
/// 4. The final addition $m + \ln(1 + \hat t)$ adds at most $u |r|$.
///
/// The absolute error of $r$ is so at most $(a + n + a \ln n + |r|) u$, up to second-order
/// terms; the bound used, $\delta$, is twice that. An absolute error $\delta$ of $\ln v$ is a
/// relative error $e^{\delta} - 1 \approx \delta$ of $v$. The rounded-down sum is the next `f64`
/// below the computed $r - \delta$, and the rounded-up one the next above $r + \delta$.
///
/// The same argument gives the conversions: [`LogProbability::from_linear_down`] widens `ln` by its
/// $a$ ulps, and [`LogProbability::to_linear_down`] widens `exp` by its own.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct LogProbability(f64);

impl LogProbability {
    /// 0, whose logarithm is $-\infty$
    pub const ZERO: Self = Self(f64::NEG_INFINITY);
    /// 1, whose logarithm is 0
    pub const ONE: Self = Self(0.0);

    /// The value whose logarithm is `ln`
    pub fn from_ln(ln: f64) -> Self {
        debug_assert!(!ln.is_nan() && ln != f64::INFINITY, "the logarithm {ln}");
        Self(ln)
    }

    /// The logarithm of the value
    pub fn ln(self) -> f64 {
        self.0
    }

    /// `value`, at least 0, rounded to nearest
    pub fn from_linear(value: f64) -> Self {
        debug_assert!(value >= 0.0, "the value {value}");
        Self(value.ln())
    }

    /// `value`, at least 0, rounded down
    pub fn from_linear_down(value: f64) -> Self {
        let ln = Self::from_linear(value).0;
        Self(down(ln, LIBM_ULPS * ulp(ln)))
    }

    /// `value`, at least 0, rounded up
    pub fn from_linear_up(value: f64) -> Self {
        let ln = Self::from_linear(value).0;
        Self(up(ln, LIBM_ULPS * ulp(ln)))
    }

    /// The value, rounded to nearest; 0 if it is below the smallest `f64`
    pub fn to_linear(self) -> f64 {
        self.0.exp()
    }

    /// The value, rounded down
    pub fn to_linear_down(self) -> f64 {
        let value = self.to_linear();
        down(value, LIBM_ULPS * ulp(value)).max(0.0)
    }

    /// The value, rounded up
    pub fn to_linear_up(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let value = self.to_linear();
        up(value, LIBM_ULPS * ulp(value))
    }
}

impl Semiring for LogProbability {
    fn zero() -> Self {
        Self::ZERO
    }

    fn one() -> Self {
        Self::ONE
    }

    /// The sum, rounded to nearest
    fn add(&self, other: &Self) -> Self {
        log_sum_exp_pair(*self, *other).0
    }

    /// The product, rounded to nearest: the sum of the logarithms
    fn mul(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }

    /// Whether the value is 0, of logarithm $-\infty$
    fn is_zero(&self) -> bool {
        self.0 == f64::NEG_INFINITY
    }

    /// The log-sum-exp of all the values at once, more precise than term by term; 0 if there is
    /// none
    fn sum(values: impl IntoIterator<Item = Self>) -> Self {
        log_sum_exp_terms(values).0
    }

    /// The product of `values`, rounded to nearest; 1 if there is none
    fn product(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::ONE, |p, v| p.mul(&v))
    }
}

impl OrderedSemiring for LogProbability {
    /// The order of the values, which is that of their logarithms
    fn leq(&self, other: &Self) -> bool {
        self.0 <= other.0
    }

    fn add_down(&self, other: &Self) -> Self {
        rounded_down(with_error(log_sum_exp_pair(*self, *other)))
    }

    fn add_up(&self, other: &Self) -> Self {
        rounded_up(with_error(log_sum_exp_pair(*self, *other)))
    }

    /// The product, rounded down: the next `f64` below the sum of the logarithms
    fn mul_down(&self, other: &Self) -> Self {
        let product = self.mul(other);
        if product.is_zero() {
            product
        } else {
            Self(product.0.next_down())
        }
    }

    /// The product, rounded up: the next `f64` above the sum of the logarithms
    fn mul_up(&self, other: &Self) -> Self {
        let product = self.mul(other);
        if product.is_zero() {
            product
        } else {
            Self(product.0.next_up())
        }
    }

    /// $u \le \ell (1 + \varepsilon)^2$: $\ln u \le \ln \ell + 2 \ln(1 + \varepsilon)$, with the
    /// right side rounded down (`ln_1p` within its [`LIBM_ULPS`] ulps, and the addition). So the
    /// test never passes for bounds beyond the factor.
    fn is_within(&self, lower: &Self, epsilon: f64) -> bool {
        let margin = 2.0 * epsilon.ln_1p();
        let margin = down(margin, 2.0 * LIBM_ULPS * ulp(margin));
        self.0 <= down(lower.0 + margin, 0.0)
    }

    /// The probability, 0 below the smallest `f64`
    fn diagnostic_value(&self) -> Option<f64> {
        Some(self.to_linear())
    }

    /// The sum of `values`, rounded down
    fn sum_down(values: impl IntoIterator<Item = Self>) -> Self {
        rounded_down(log_sum_exp(values))
    }

    /// The sum of `values`, rounded up
    fn sum_up(values: impl IntoIterator<Item = Self>) -> Self {
        rounded_up(log_sum_exp(values))
    }

    fn product_down(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::ONE, |p, v| p.mul_down(&v))
    }

    fn product_up(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::ONE, |p, v| p.mul_up(&v))
    }
}

impl FromWeight for LogProbability {
    /// The logarithm of `weight`, with `ln` rounded as asked
    fn from_weight(weight: f64, rounding: Rounding) -> Result<Self> {
        if !(weight.is_finite() && weight >= 0.0) {
            return Err(Error::invalid_argument(format!(
                "weight: a probability weight must be finite and at least 0, got {weight}"
            )));
        }
        Ok(match rounding {
            Rounding::Nearest => Self::from_linear(weight),
            Rounding::Down => Self::from_linear_down(weight),
            Rounding::Up => Self::from_linear_up(weight),
        })
    }
}

/// The number of non-zero values that [`log_sum_exp`] gathers on the stack; the values of a longer
/// sum go to a vector
const STACK_TERMS: usize = 16;

/// The log-sum-exp of `values` rounded to nearest, and the bound $\delta$ on its absolute error
/// (see [`LogProbability`]). The sum of no value, or of zeros only, is 0, and the sum of a
/// single non-zero value is that value: both are exact, with an error of 0.
fn log_sum_exp(values: impl IntoIterator<Item = LogProbability>) -> (LogProbability, f64) {
    with_error(log_sum_exp_terms(values))
}

/// The log-sum-exp of `values` rounded to nearest, and its number of non-zero terms, from which
/// [`with_error`] gives the error bound: the sums to nearest do not need it.
///
/// The largest value must be known before the others are added, so the non-zero values are
/// gathered first: on the stack up to [`STACK_TERMS`] of them, the sums of the circuits and of the
/// distributions, so that these allocate nothing.
fn log_sum_exp_terms(values: impl IntoIterator<Item = LogProbability>) -> (LogProbability, usize) {
    let mut stack = [LogProbability::ZERO; STACK_TERMS];
    let mut number = 0;
    let mut heap = Vec::new();
    for value in values.into_iter().filter(|v| !v.is_zero()) {
        if number < STACK_TERMS {
            stack[number] = value;
            number += 1;
        } else {
            if heap.is_empty() {
                heap.extend_from_slice(&stack);
            }
            heap.push(value);
        }
    }
    if heap.is_empty() {
        log_sum_exp_of(&stack[..number])
    } else {
        log_sum_exp_of(&heap)
    }
}

/// [`log_sum_exp_terms`] of two values, the sum of the semiring
fn log_sum_exp_pair(a: LogProbability, b: LogProbability) -> (LogProbability, usize) {
    match (a.is_zero(), b.is_zero()) {
        (true, true) => (a, 0),
        (true, false) => (b, 1),
        (false, true) => (a, 1),
        (false, false) => log_sum_exp_of(&[a, b]),
    }
}

/// [`log_sum_exp_terms`] of `values`, none of them zero
fn log_sum_exp_of(values: &[LogProbability]) -> (LogProbability, usize) {
    debug_assert!(values.iter().all(|v| !v.is_zero()));
    let Some(k) = (0..values.len()).max_by(|a, b| values[*a].0.total_cmp(&values[*b].0)) else {
        return (LogProbability::ZERO, 0);
    };
    if values.len() == 1 {
        return (values[0], 1);
    }
    let m = values[k].0;
    let rest = values
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != k)
        .map(|(_, v)| (v.0 - m).exp())
        .sum::<f64>();
    (LogProbability(m + rest.ln_1p()), values.len())
}

/// A sum of [`log_sum_exp_terms`] and the bound $\delta$ on its absolute error, for its number of
/// terms $n$: $2 (a + n + a \ln n + |r|) u$ (see [`LogProbability`]), and 0 for at most one term,
/// which is exact
fn with_error((sum, terms): (LogProbability, usize)) -> (LogProbability, f64) {
    if terms < 2 {
        return (sum, 0.0);
    }
    let n = terms as f64;
    let error = 2.0 * (LIBM_ULPS + n + LIBM_ULPS * n.ln() + sum.0.abs()) * UNIT_ROUNDOFF;
    (sum, error)
}

/// The sum given by [`log_sum_exp`], rounded down: below it by its error bound
fn rounded_down((sum, error): (LogProbability, f64)) -> LogProbability {
    if error == 0.0 {
        sum
    } else {
        LogProbability(down(sum.0, error))
    }
}

/// The sum given by [`log_sum_exp`], rounded up: above it by its error bound
fn rounded_up((sum, error): (LogProbability, f64)) -> LogProbability {
    if error == 0.0 {
        sum
    } else {
        LogProbability(up(sum.0, error))
    }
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
// The low parts of the constants are written as published, with more digits than an f64 holds
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;

    // The oracle: double-double numbers, a pair of `f64` whose sum has about 106 bits (Dekker,
    // "A floating-point technique for extending the available precision", Numerische Mathematik
    // 1971; the algorithms of the QD library: Hida, Li and Bailey, "Algorithms for quad-double
    // precision floating point arithmetic", ARITH 2001). Its errors, around 2^-100 relative, are
    // far below the ulps of the `f64` bounds it checks; `the_oracle_knows_e_and_ln_10` checks it.

    /// `hi + lo`, with `|lo|` at most half an ulp of `hi`
    #[derive(Debug, Clone, Copy)]
    struct Dd(f64, f64);

    /// `a + b` exactly, as `s + e` (Knuth's TwoSum)
    fn two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        let bb = s - a;
        Dd(s, (a - (s - bb)) + (b - bb))
    }

    /// `a + b` exactly, for `|a| >= |b|` (Dekker's FastTwoSum)
    fn quick_two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        Dd(s, b - (s - a))
    }

    /// `a * b` exactly, with a fused multiply-add for the error
    fn two_prod(a: f64, b: f64) -> Dd {
        let p = a * b;
        Dd(p, a.mul_add(b, -p))
    }

    impl Dd {
        fn from(x: f64) -> Self {
            Dd(x, 0.0)
        }

        fn add(self, y: Dd) -> Dd {
            let s = two_sum(self.0, y.0);
            let t = two_sum(self.1, y.1);
            let s = quick_two_sum(s.0, s.1 + t.0);
            quick_two_sum(s.0, s.1 + t.1)
        }

        fn neg(self) -> Dd {
            Dd(-self.0, -self.1)
        }

        fn mul(self, y: Dd) -> Dd {
            let p = two_prod(self.0, y.0);
            quick_two_sum(p.0, p.1 + (self.0 * y.1 + self.1 * y.0))
        }

        fn div_f64(self, b: f64) -> Dd {
            let q1 = self.0 / b;
            let r = self.add(two_prod(q1, b).neg());
            quick_two_sum(q1, r.0 / b)
        }

        /// Whether the `f64` `b` is at most this number. `b - hi` is exact when they are within a
        /// factor 2 of each other (Sterbenz); otherwise its sign alone decides.
        fn at_least(self, b: f64) -> bool {
            b - self.0 <= self.1
        }

        /// Whether the `f64` `b` is at least this number
        fn at_most(self, b: f64) -> bool {
            b - self.0 >= self.1
        }
    }

    /// $\ln 2$: the `f64` constant and the rest, from the QD library
    const LN_2: Dd = Dd(std::f64::consts::LN_2, 2.319046813846299558e-17);

    /// $e^x$: $x = k \ln 2 + r$, then $e^{r / 2^{10}}$ by its Taylor series, squared ten times,
    /// times $2^k$
    fn dd_exp(x: Dd) -> Dd {
        let k = (x.0 / LN_2.0).round();
        let r = x.add(LN_2.mul(Dd::from(k)).neg());
        let r = Dd(r.0 / 1024.0, r.1 / 1024.0);
        // s = e^r - 1 by its Taylor series (|r| < 4e-4: 12 terms leave less than 1e-40), then
        // squared ten times as (1 + s)^2 - 1 = s (s + 2), which keeps the relative precision of
        // s (squaring 1 + s would lose it)
        let mut term = Dd::from(1.0);
        let mut s = Dd::from(0.0);
        for n in 1..=12 {
            term = term.mul(r).div_f64(n as f64);
            s = s.add(term);
        }
        for _ in 0..10 {
            s = s.mul(s.add(Dd::from(2.0)));
        }
        let sum = s.add(Dd::from(1.0));
        let scale = 2f64.powi(k as i32);
        Dd(sum.0 * scale, sum.1 * scale)
    }

    /// $\ln y$ for $y > 0$: one Newton step $x + y e^{-x} - 1$ from the `f64` logarithm doubles
    /// its 53 bits
    fn dd_ln(y: Dd) -> Dd {
        let x = Dd::from(y.0.ln());
        x.add(y.mul(dd_exp(x.neg()))).add(Dd::from(-1.0))
    }

    /// $\ln \sum_i e^{x_i}$, as $m + \ln \sum_i e^{x_i - m}$ with $m$ the largest
    fn oracle_log_sum_exp(values: &[LogProbability]) -> Dd {
        let non_zero = values.iter().filter(|v| !v.is_zero()).collect::<Vec<_>>();
        if non_zero.len() == 1 {
            return Dd::from(non_zero[0].0);
        }
        let m = non_zero
            .iter()
            .map(|v| v.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum = non_zero
            .iter()
            .fold(Dd::from(0.0), |sum, v| sum.add(dd_exp(two_sum(v.0, -m))));
        Dd::from(m).add(dd_ln(sum))
    }

    #[test]
    fn the_oracle_knows_e_and_ln_10() {
        // The constants of the QD library, to 106 bits
        let close = |x: Dd, y: Dd| (x.add(y.neg()).0).abs() < 1e-30 * y.0.abs();
        let e = Dd(std::f64::consts::E, 1.445646891729250158e-16);
        let ln_10 = Dd(std::f64::consts::LN_10, -2.170756223382249351e-16);
        assert!(close(dd_exp(Dd::from(1.0)), e));
        assert!(close(dd_ln(Dd::from(10.0)), ln_10));
        assert!(close(dd_exp(LN_2), Dd::from(2.0)));
        assert!(close(dd_ln(dd_exp(Dd::from(-50.0))), Dd::from(-50.0)));
        // Near the bottom of the f64 range, the low part of e^-700 (about 1e-321) is subnormal
        // and keeps fewer bits: the oracle has about 1e-19 there, still far below an ulp
        let x = dd_ln(dd_exp(Dd::from(-700.0))).add(Dd::from(700.0));
        assert!(x.0.abs() < 1e-18, "{x:?}");
        // and the f64 functions are within an ulp of it
        assert!((dd_exp(Dd::from(-3.5)).0 - (-3.5f64).exp()).abs() <= ulp((-3.5f64).exp()));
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
    fn random_values(rng: &mut Rng, n: usize) -> Vec<LogProbability> {
        let scale = [1.0, 30.0, 700.0][(rng.next() % 3) as usize];
        (0..n)
            .map(|_| match rng.next() % 10 {
                0 => LogProbability::ZERO,
                1 => LogProbability::ONE,
                _ => LogProbability(rng.uniform(-scale, 0.0)),
            })
            .collect()
    }

    #[test]
    fn the_laws_hold() {
        use crate::semiring::laws::{check_ordered, check_semiring, selects};
        let elements = [f64::NEG_INFINITY, -800.0, -3.5, -1.0, -0.25, 0.0, 0.5]
            .into_iter()
            .map(LogProbability)
            .collect::<Vec<_>>();
        // Up to the rounding of the log-sum-exp, a few ulps of the result
        check_semiring(&elements, |a, b| {
            a == b || (a.0 - b.0).abs() <= 1e-12 * a.0.abs().max(1.0)
        });
        check_ordered(&elements);
        // The sum of two non-zero values is neither of them: not a selective semiring
        assert!(!selects(&elements));
    }

    #[test]
    fn labels_are_the_rounded_logarithms_of_the_weights() {
        let label = |w: f64, r| <LogProbability as FromWeight>::from_weight(w, r).unwrap();
        assert!(label(0.0, Rounding::Down).is_zero() && label(0.0, Rounding::Up).is_zero());
        let (down, near, up) = (
            label(0.3, Rounding::Down),
            label(0.3, Rounding::Nearest),
            label(0.3, Rounding::Up),
        );
        assert!(down.0 < near.0 && near.0 < up.0);
        assert!(dd_ln(Dd::from(0.3)).at_least(down.0) && dd_ln(Dd::from(0.3)).at_most(up.0));
        // Weights above 1 are counts, not probabilities, and are accepted
        assert!((label(4.0, Rounding::Nearest).0 - 4f64.ln()).abs() < 1e-15);
        for weight in [-0.5, f64::NAN, f64::INFINITY] {
            assert!(
                <LogProbability as FromWeight>::from_weight(weight, Rounding::Nearest).is_err()
            );
        }
    }

    #[test]
    fn zero_and_one_are_the_identities() {
        let x = LogProbability(-1.5);
        assert_eq!(x, x.mul(&LogProbability::ONE));
        assert!(x.mul(&LogProbability::ZERO).is_zero());
        assert!(
            x.mul_up(&LogProbability::ZERO).is_zero()
                && x.mul_down(&LogProbability::ZERO).is_zero()
        );
        for sum in [
            LogProbability::sum,
            LogProbability::sum_down,
            LogProbability::sum_up,
        ] {
            assert_eq!(x, sum(vec![x, LogProbability::ZERO]));
            assert!(sum(vec![]).is_zero());
        }
        assert_eq!(LogProbability::ONE, LogProbability::product([]));
        assert_eq!(0.0, LogProbability::ZERO.to_linear());
        assert_eq!(1.0, LogProbability::ONE.to_linear());
    }

    #[test]
    fn values_far_below_the_smallest_f64_are_not_zero() {
        // 0.001^200 = 1e-600 underflows in linear space, not in log space
        let small = LogProbability::product(vec![LogProbability::from_linear(0.001); 200]);
        assert!(!small.is_zero());
        assert!((small.ln() - 200.0 * 0.001f64.ln()).abs() < 1e-9);
        assert_eq!(0.0, small.to_linear());
        // and sums of them keep their scale: 1e-600 + 1e-600 = 2e-600
        let double = small.add(&small);
        assert!((double.ln() - small.ln() - 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn rounded_products_bound_the_exact_product() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..10_000 {
            let (a, b) = (
                LogProbability(rng.uniform(-700.0, 0.0)),
                LogProbability(rng.uniform(-1.0, 0.0)),
            );
            // The sum of two f64 is exactly two f64 (TwoSum)
            let exact = two_sum(a.0, b.0);
            let (low, high) = (a.mul_down(&b).0, a.mul_up(&b).0);
            assert!(exact.at_least(low) && exact.at_most(high), "{a:?} {b:?}");
            assert!(
                low < high && high - low <= 4.0 * ulp(a.mul(&b).0),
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
                LogProbability::sum_down(values.clone()).0,
                LogProbability::sum(values.clone()).0,
                LogProbability::sum_up(values.clone()).0,
            );
            if values.iter().all(|v| v.is_zero()) {
                assert!(low.is_infinite() && near.is_infinite() && high.is_infinite());
                continue;
            }
            assert!(
                exact.at_least(low) && exact.at_most(high),
                "{values:?}: {low} {high}"
            );
            // The bounds are not wider than the error bound around the nearest result
            let (_, error) = log_sum_exp(values.clone());
            // (the last step to the next f64 is an ulp of the result, or of the error when the
            // result is 0)
            let step = ulp(near).max(ulp(error));
            assert!(high - low <= 2.0 * error + 4.0 * step, "{values:?}");
        }
    }

    /// The log-sum-exp as it was written before it stopped allocating, to check that the results
    /// are the same to the bit
    fn log_sum_exp_collected(values: &[LogProbability]) -> (LogProbability, f64) {
        let values = values
            .iter()
            .copied()
            .filter(|v| !v.is_zero())
            .collect::<Vec<_>>();
        let Some(k) = (0..values.len()).max_by(|a, b| values[*a].0.total_cmp(&values[*b].0)) else {
            return (LogProbability::ZERO, 0.0);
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
        (LogProbability(result), error)
    }

    #[test]
    fn sums_on_the_stack_and_on_the_heap_are_those_of_the_collected_values() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let same = |a: (LogProbability, f64), b: (LogProbability, f64)| {
            a.0.0.to_bits() == b.0.0.to_bits() && a.1.to_bits() == b.1.to_bits()
        };
        // Up to STACK_TERMS non-zero values, the sum stays on the stack; more go to the heap
        let lengths = [0, 1, 2, 3, STACK_TERMS - 1, STACK_TERMS, STACK_TERMS + 1];
        for n in lengths.into_iter().chain([3 * STACK_TERMS]) {
            for _ in 0..200 {
                let values = random_values(&mut rng, n);
                let collected = log_sum_exp_collected(&values);
                assert!(same(log_sum_exp(values.clone()), collected));
                assert_eq!(
                    LogProbability::sum(values).0.to_bits(),
                    collected.0.0.to_bits()
                );
            }
        }
        // Equal values: the same largest one is taken out as the 1 of ln_1p
        let values = vec![LogProbability(-2.0); 2 * STACK_TERMS];
        assert!(same(
            log_sum_exp(values.clone()),
            log_sum_exp_collected(&values)
        ));
        // The sum of two values, with zeros and ties
        let pairs = [f64::NEG_INFINITY, -800.0, -3.5, -1.0, 0.0];
        for a in pairs.map(LogProbability) {
            for b in pairs.map(LogProbability) {
                let collected = log_sum_exp_collected(&[a, b]);
                assert!(same(with_error(log_sum_exp_pair(a, b)), collected));
                assert_eq!(a.add(&b).0.to_bits(), collected.0.0.to_bits());
                assert_eq!(a.add_down(&b), LogProbability::sum_down([a, b]));
                assert_eq!(a.add_up(&b), LogProbability::sum_up([a, b]));
            }
        }
    }

    #[test]
    fn equal_values_sum_to_n_times_the_value() {
        // ln(n e^x) = x + ln n, for sums of many equal small terms
        for n in [2usize, 10, 1000] {
            let x = LogProbability(-500.0);
            let values = vec![x; n];
            let exact = oracle_log_sum_exp(&values);
            let near = LogProbability::sum(values.clone()).0;
            assert!(
                (near - (-500.0 + (n as f64).ln())).abs() < 1e-10,
                "{n}: {near}"
            );
            assert!(exact.at_least(LogProbability::sum_down(values.clone()).0));
            assert!(exact.at_most(LogProbability::sum_up(values).0));
        }
    }

    #[test]
    fn the_test_of_the_epsilon_never_accepts_wider_bounds() {
        let w = |x: f64| LogProbability::from_linear(x);
        // 1.21 = 1.1^2: within for 0.1, not for 0.09; equal bounds are within any epsilon
        // above 0, and only zero bounds are within epsilon 0 (the test is strict there)
        assert!(w(1.2).is_within(&w(1.0), 0.1));
        assert!(!w(1.2).is_within(&w(1.0), 0.09));
        assert!(w(0.5).is_within(&w(0.5), 1e-9));
        assert!(!w(0.5).is_within(&w(0.5), 0.0));
        assert!(LogProbability::ZERO.is_within(&LogProbability::ZERO, 0.0));
        assert!(!w(0.1).is_within(&LogProbability::ZERO, 1.0));
        // At the limit, the test fails rather than accept bounds a hair wider than the factor
        let lower = w(0.3);
        let upper = LogProbability(lower.0 + 2.0 * 0.5f64.ln_1p());
        assert!(!upper.is_within(&lower, 0.5));
    }

    #[test]
    fn rounded_conversions_bound_the_exact_value() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for _ in 0..2_000 {
            let value = rng.uniform(1e-3, 1.0) * [1.0, 1e-100, 1e-300][(rng.next() % 3) as usize];
            let exact = dd_ln(Dd::from(value));
            assert!(
                exact.at_least(LogProbability::from_linear_down(value).0),
                "{value}"
            );
            assert!(
                exact.at_most(LogProbability::from_linear_up(value).0),
                "{value}"
            );
            let x = LogProbability(rng.uniform(-700.0, 0.0));
            let exact = dd_exp(Dd::from(x.0));
            assert!(
                exact.at_least(x.to_linear_down()) && exact.at_most(x.to_linear_up()),
                "{x:?}"
            );
        }
        assert!(LogProbability::from_linear_down(0.0).is_zero());
        assert_eq!(0.0, LogProbability::ZERO.to_linear_up());
    }

    #[test]
    fn a_lower_bound_is_never_above_the_upper_bound_of_the_same_count() {
        // The same sum of products, rounded down and up: 0.95 = 0.9 * 1 + 0.05 * 0.5 + 0.05 * 0.5
        let w = |x: f64| LogProbability::from_linear(x);
        let terms = [(w(0.9), w(1.0)), (w(0.05), w(0.5)), (w(0.05), w(0.5))];
        let low = LogProbability::sum_down(terms.iter().map(|(a, b)| a.mul_down(b)));
        let high = LogProbability::sum_up(terms.iter().map(|(a, b)| a.mul_up(b)));
        assert!(low < high);
        assert!(low.to_linear_down() <= 0.95 && 0.95 <= high.to_linear_up());
    }
}
