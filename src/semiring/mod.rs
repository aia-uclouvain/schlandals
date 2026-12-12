//! Semirings: what the counts of the solver are computed in.
//!
//! # Meaning
//!
//! A [`Semiring`] $(S, \oplus, \otimes, \bar 0, \bar 1)$ has an associative and commutative
//! $\oplus$ with neutral element $\bar 0$, an associative and commutative $\otimes$ with neutral
//! element $\bar 1$, $\otimes$ distributes over $\oplus$, and $\bar 0 \otimes a = \bar 0$. Each
//! value $v$ of each distribution $d$ has a label $\lambda_{dv} \in S$, and the algebraic model
//! count of a problem (Kimmig, Van den Broeck and De Raedt, "Algebraic model counting", Journal of
//! Applied Logic, 2017) is
//! $$\mathrm{AMC} = \bigoplus_{m \text{ model}} \thinspace \bigotimes_d \lambda_{d, m(d)},$$
//! the models being the assignments of the distributions under which the formula is satisfiable
//! (the deterministic variables are projected out). With probabilities, $\oplus = +$ and
//! $\otimes = \times$, it is the probability of the formula; with $\oplus = \max$, the weight of
//! its most probable model.
//!
//! The circuits of [`crate::compilation`] give the AMC in any commutative semiring. Distributing
//! every product over the sums below it writes the circuit as a $\oplus$ of products of leaves,
//! using only the laws above. Each product of that expansion holds exactly one leaf of each
//! distribution (the circuits are smooth and decomposable: a product has one leaf, or one sum of
//! leaves, of each distribution, and its inputs share no distribution), so it is one assignment;
//! and no assignment appears twice (they are deterministic: the products of a sum branch on
//! different values of one distribution). So no law beyond those of a semiring is needed, not
//! even $a \oplus a = a$.
//!
//! # Bounds
//!
//! The search and the partial compilations give a lower and an upper bound on the count,
//! $\ell \le \mathrm{AMC} \le u$ ([`crate::compilation`]): this needs an [`OrderedSemiring`], with
//! an order $\le$ such that
//!
//! 1. $a \le a \oplus b$: the lower bound sums a subset of the models, the count all of them, the
//!    upper bound a superset, so adding the missing terms can only increase;
//! 2. $a \le b$ implies $a \oplus c \le b \oplus c$ and $a \otimes c \le b \otimes c$: the bounds of
//!    a sub-problem combine, by sums and products, into bounds of the problem.
//!
//! Each operation then comes rounded down and up, so that floating-point semirings keep their
//! bounds despite the rounding, and [`OrderedSemiring::is_within`] decides when bounds are
//! close enough for an epsilon. Semirings without such an order (provenance polynomials,
//! gradients) can only be counted exactly.
//!
//! # Labels from weights
//!
//! [`FromWeight`] makes a label from a number, as the input formats give them: the logarithm for
//! [`LogProbability`] and [`MaxLogProbability`], whether it is positive for [`Boolean`]. A
//! semiring whose labels are not numbers does not implement it, and its labels are given
//! directly.
//!
//! # Design notes
//!
//! - **The traits are implemented by the elements**, so a semiring is its element type, and
//!   two semirings on the same numbers (sum and max of logarithms) are two types.
//! - **The laws are documented, not checked**: a semiring that breaks them gives wrong counts.
//!   The tests of each semiring of the crate check them on a set of elements.

mod boolean;
mod log_probability;
mod max_log_probability;

pub use boolean::Boolean;
pub use log_probability::{LIBM_ULPS, LogProbability};
pub use max_log_probability::MaxLogProbability;

use crate::error::Result;
use std::fmt::Debug;

/// A commutative semiring (see the [module documentation](self)): $\oplus$ is [`add`](Self::add)
/// and $\otimes$ is [`mul`](Self::mul).
///
/// Laws, for all $a$, $b$, $c$:
/// - $a \oplus (b \oplus c) = (a \oplus b) \oplus c$, $a \oplus b = b \oplus a$,
///   $a \oplus \bar 0 = a$;
/// - $a \otimes (b \otimes c) = (a \otimes b) \otimes c$, $a \otimes b = b \otimes a$,
///   $a \otimes \bar 1 = a$;
/// - $a \otimes (b \oplus c) = (a \otimes b) \oplus (a \otimes c)$;
/// - $a \otimes \bar 0 = \bar 0$.
///
/// A floating-point semiring satisfies them up to the rounding of its operations.
pub trait Semiring: Clone + Debug + PartialEq + Send + Sync + 'static {
    /// $\bar 0$, the neutral element of $\oplus$: the label of an impossible value
    fn zero() -> Self;

    /// $\bar 1$, the neutral element of $\otimes$
    fn one() -> Self;

    /// $a \oplus b$
    fn add(&self, other: &Self) -> Self;

    /// $a \otimes b$
    fn mul(&self, other: &Self) -> Self;

    /// Whether the element is $\bar 0$
    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }

    /// The $\oplus$ of `values`, $\bar 0$ if there is none
    fn sum(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .fold(Self::zero(), |sum, value| sum.add(&value))
    }

    /// The $\otimes$ of `values`, $\bar 1$ if there is none
    fn product(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .fold(Self::one(), |product, value| product.mul(&value))
    }
}

/// A [`Semiring`] with an order for bounds (see the [module documentation](self#bounds)).
///
/// Laws, for all $a$, $b$, $c$, in addition to those of [`Semiring`]:
/// - $\le$ is a partial order, and $a \le a \oplus b$;
/// - $a \le b$ implies $a \oplus c \le b \oplus c$ and $a \otimes c \le b \otimes c$;
/// - `add_down(a, b)` $\le a \oplus b \le$ `add_up(a, b)`, the exact results, and the same for
///   `mul_down` and `mul_up`;
/// - `is_within(u, l, 0)` only if $u \le l$, and `is_within(u, l, ε)` for an $\varepsilon$
///   implies it for every larger one;
/// - (W⊗) if `is_within(u_i, l_i, ε_i)` for each $i$, and $\prod_i (1 + \varepsilon_i) \le
///   1 + \varepsilon$, then `is_within(⊗u_i, ⊗l_i, ε)`: the search splits the epsilon of a
///   sub-problem between its independent components so, with
///   $1 + \varepsilon_i = (1 + \varepsilon)^{1/k}$ for $k$ components;
/// - (W⊕) if `is_within(u_1, l_1, ε)` and `is_within(u_2, l_2, ε)`, then
///   `is_within(u_1 ⊕ u_2, l_1 ⊕ l_2, ε)`: a sub-problem whose values are all within the epsilon
///   is within it too, so the search stops on it rather than exploring it again.
///
/// For probabilities, `is_within(u, l, ε)` is $u \le \ell (1 + \varepsilon)^2$. W⊗ follows from
/// multiplying the inequalities $u_i \le \ell_i (1 + \varepsilon_i)^2$ side by side (all the terms
/// are at least 0): $\prod_i u_i \le \prod_i \ell_i \cdot \big(\prod_i (1 + \varepsilon_i)\big)^2
/// \le \prod_i \ell_i \cdot (1 + \varepsilon)^2$. W⊕ follows from adding them: with
/// $c = (1 + \varepsilon)^2$, $u_1 + u_2 \le c \ell_1 + c \ell_2 = c (\ell_1 + \ell_2)$; and with
/// $\max$, $\max(u_1, u_2) \le \max(c \ell_1, c \ell_2) = c \max(\ell_1, \ell_2)$.
pub trait OrderedSemiring: Semiring {
    /// $a \le b$
    fn leq(&self, other: &Self) -> bool;

    /// $a \oplus b$, rounded down: at most the exact result
    fn add_down(&self, other: &Self) -> Self;

    /// $a \oplus b$, rounded up: at least the exact result
    fn add_up(&self, other: &Self) -> Self;

    /// $a \otimes b$, rounded down
    fn mul_down(&self, other: &Self) -> Self;

    /// $a \otimes b$, rounded up
    fn mul_up(&self, other: &Self) -> Self;

    /// Whether this upper bound and `lower` are close enough for `epsilon`, a finite number at
    /// least 0. The search stops a sub-problem, or the whole problem, on it.
    fn is_within(&self, lower: &Self, epsilon: f64) -> bool;

    /// A number standing for the element in the data log of [`crate::diagnostics`], `None`
    /// (written `null`) if there is none
    fn diagnostic_value(&self) -> Option<f64> {
        None
    }

    /// The $\oplus$ of `values`, rounded down
    fn sum_down(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .fold(Self::zero(), |sum, value| sum.add_down(&value))
    }

    /// The $\oplus$ of `values`, rounded up
    fn sum_up(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .fold(Self::zero(), |sum, value| sum.add_up(&value))
    }

    /// The $\otimes$ of `values`, rounded down
    fn product_down(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .fold(Self::one(), |product, value| product.mul_down(&value))
    }

    /// The $\otimes$ of `values`, rounded up
    fn product_up(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .fold(Self::one(), |product, value| product.mul_up(&value))
    }
}

/// How a value is rounded: to nearest, or down or up for a bound
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// To the nearest element (exact values, gradients)
    Nearest,
    /// To an element at most the exact value (lower bounds)
    Down,
    /// To an element at least the exact value (upper bounds)
    Up,
}

/// A semiring whose $\oplus$ selects one of its arguments: $a \oplus b \in \{a, b\}$, exactly, for all
/// $a$, $b$ (a selective semiring, Gondran and Minoux, "Graphs, Dioids and Semirings", 2008; the
/// "path property" of Mohri, "Semiring frameworks and algorithms for shortest-distance problems",
/// Journal of Automata, Languages and Combinatorics, 2002).
///
/// A sum of a circuit then equals one of its inputs, and keeping that input at every sum, from the
/// root down, gives a model whose weight is the count: a best model
/// ([`ArithmeticCircuit::best_model`](crate::ac::ArithmeticCircuit::best_model); Goodman,
/// "Semiring parsing", Computational Linguistics, 1999). [`MaxLogProbability`] gives the most
/// probable model, and [`Boolean`] some model; the sum of [`LogProbability`] equals none of its
/// inputs.
pub trait SelectiveSemiring: Semiring {}

/// A semiring whose labels can be made from numbers, as the input formats give them.
///
/// Laws: `from_weight(0.0, r)` is $\bar 0$ for every rounding `r`; for an [`OrderedSemiring`],
/// the result rounded [`Rounding::Down`] is at most the exact element, and rounded
/// [`Rounding::Up`] at least.
pub trait FromWeight: Semiring {
    /// The label of `weight`, rounded with `rounding`.
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidArgument`] if the semiring has no element for `weight` (a negative
    /// or non-finite weight, a fraction for an integer semiring, ...).
    fn from_weight(weight: f64, rounding: Rounding) -> Result<Self>;
}

#[cfg(test)]
pub(crate) mod laws {
    //! Checks of the laws of a semiring on given elements, shared by the tests of each semiring

    use super::*;

    /// Checks the laws of [`Semiring`] on every triple of `elements`, with `same` deciding the
    /// equality (up to rounding for a floating-point semiring)
    pub(crate) fn check_semiring<S: Semiring>(elements: &[S], same: impl Fn(&S, &S) -> bool) {
        let (zero, one) = (S::zero(), S::one());
        for a in elements {
            assert!(same(&a.add(&zero), a), "a + 0 = a for {a:?}");
            assert!(same(&a.mul(&one), a), "a * 1 = a for {a:?}");
            assert!(a.mul(&zero).is_zero(), "a * 0 = 0 for {a:?}");
            for b in elements {
                assert!(same(&a.add(b), &b.add(a)), "{a:?} + {b:?}");
                assert!(same(&a.mul(b), &b.mul(a)), "{a:?} * {b:?}");
                for c in elements {
                    let context = format!("{a:?} {b:?} {c:?}");
                    assert!(same(&a.add(&b.add(c)), &a.add(b).add(c)), "{context}");
                    assert!(same(&a.mul(&b.mul(c)), &a.mul(b).mul(c)), "{context}");
                    assert!(
                        same(&a.mul(&b.add(c)), &a.mul(b).add(&a.mul(c))),
                        "{context}"
                    );
                }
            }
        }
        assert!(zero.is_zero() && (S::sum([]) == zero) && (S::product([]) == one));
    }

    /// Whether $a \oplus b$ is $a$ or $b$, exactly, for every pair of `elements`: the law of
    /// [`SelectiveSemiring`]
    pub(crate) fn selects<S: Semiring>(elements: &[S]) -> bool {
        elements.iter().all(|a| {
            elements.iter().all(|b| {
                let sum = a.add(b);
                sum == *a || sum == *b
            })
        })
    }

    /// Checks the laws of [`OrderedSemiring`] on every triple of `elements`
    pub(crate) fn check_ordered<S: OrderedSemiring>(elements: &[S]) {
        for a in elements {
            assert!(a.leq(a), "a <= a for {a:?}");
            assert!(S::zero().leq(a), "0 <= a for {a:?}");
            for b in elements {
                let context = format!("{a:?} {b:?}");
                assert!(a.leq(&a.add_up(b)), "a <= a + b: {context}");
                assert!(
                    a.add_down(b).leq(&a.add(b)) && a.add(b).leq(&a.add_up(b)),
                    "{context}"
                );
                assert!(
                    a.mul_down(b).leq(&a.mul(b)) && a.mul(b).leq(&a.mul_up(b)),
                    "{context}"
                );
                if a.leq(b) && b.leq(a) {
                    assert_eq!(a, b, "the order is antisymmetric: {context}");
                }
                for c in elements.iter().filter(|_| a.leq(b)) {
                    let context = format!("{a:?} <= {b:?}, {c:?}");
                    assert!(a.add_down(c).leq(&b.add_up(c)), "{context}");
                    assert!(a.mul_down(c).leq(&b.mul_up(c)), "{context}");
                }
                if b.is_within(a, 0.0) {
                    assert!(b.leq(a), "within 0 only if u <= l: {context}");
                }
                if b.is_within(a, 0.1) {
                    assert!(b.is_within(a, 0.5), "within a larger epsilon: {context}");
                }
                // W⊗ and W⊕ on the pairs (a, b) and (c, d) of lower and upper bounds within
                // 0.2: (1 + 0.2)^2 = 1.44
                for c in elements {
                    for d in elements {
                        if b.is_within(a, 0.2) && d.is_within(c, 0.2) {
                            let context = format!("[{a:?}, {b:?}] and [{c:?}, {d:?}]");
                            assert!(b.mul(d).is_within(&a.mul(c), 0.44), "W⊗: {context}");
                            assert!(b.add(d).is_within(&a.add(c), 0.2), "W⊕: {context}");
                        }
                    }
                }
            }
        }
    }
}
