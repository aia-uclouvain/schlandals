//! Arithmetic circuits: the result of a compilation ([`crate::compilation`]).
//!
//! # Meaning
//!
//! An [`ArithmeticCircuit`] computes, for given labels of the values of the distributions, the
//! algebraic model count of the problem it was compiled from (see [`crate::semiring`]):
//! $$f(\lambda) = \bigoplus_{m \text{ model}} \thinspace \bigotimes_d \lambda_{d, m(d)}.$$
//! Its leaves are the labels $\lambda_{dv}$ of the values, and its other nodes are sums
//! ($\oplus$) and products ($\otimes$). The circuit is smooth, decomposable and deterministic, so
//! the same circuit counts in any commutative semiring: the probability for probabilities, the
//! weight of the most probable model with $\max$, whether a model exists with $\vee$. Once
//! compiled, it is evaluated for any labels in time linear in its size, without searching again
//! ([`ArithmeticCircuit::evaluate`]), and gives the outside value of every value
//! ([`ArithmeticCircuit::outside`]).
//!
//! A compilation stopped before the end gives two circuits instead, of a lower and an upper bound
//! on $f$ (see [`crate::compilation`]). Each is the count of a set of assignments, some of the
//! models for the lower one, the models and some non-models for the upper one; they are bounds
//! for the labels of any ordered semiring ([`ArithmeticCircuit::evaluate_bound`]), and what
//! follows holds for them with that set in place of the models.
//!
//! The values labelled $\bar 0$ when the problem was compiled are impossible: they are not in the
//! circuit, whatever the labels it is evaluated with.
//!
//! # Outside values, step by step
//!
//! The circuit computes, for every node $n$, its outside value $O_n$ in two passes (Goodman,
//! "Semiring parsing", Computational Linguistics, 1999; Darwiche, "A differential approach to
//! inference in Bayesian networks", JACM, 2003). The first goes up and computes the value of every
//! node. The second goes down from the root, for which $O = \bar 1$, and gives each input $c$ of a
//! node $n$ the contribution $O_n$ if $n$ is a sum, and $O_n \otimes \bigotimes_{j \ne i} c_j$ if
//! $n = \bigotimes_j c_j$ is a product and $c = c_i$; the contributions add up ($\oplus$) over the
//! parents of $c$. The product of the other inputs is the prefix product $\bigotimes_{j < i} c_j$
//! times the suffix product $\bigotimes_{j > i} c_j$: $2k$ products for the $k$ inputs, no
//! division, and inputs of value $\bar 0$ need no special case.
//!
//! What the outside value of a leaf is:
//!
//! 1. Distributing every product over the sums below it writes $f$ as a $\oplus$ of terms, one per
//!    model: each model appears once (the circuit is deterministic), each term holds one label of
//!    every distribution (smooth), and no label twice (decomposable). The distributions that
//!    preprocessing left in no clause multiply the whole circuit by the $\oplus$ of their labels,
//!    which keeps these properties.
//! 2. Fix a value $v$ of a distribution $d$. Each term of a model that chooses $v$ is
//!    $\lambda_v \otimes R_m$, with $R_m$ the $\otimes$ of the labels of the other
//!    distributions, which does not hold $\lambda_v$ (decomposable); the other terms do not hold
//!    $\lambda_v$ (they hold another value of $d$).
//! 3. Distributing the products of the second pass over the sums that make up their inputs walks
//!    every path from the root to the leaf of $v$: $O_v$ is the $\oplus$, over the terms through
//!    $v$, of what multiplies $\lambda_v$ in them, $O_v = \bigoplus_{m(d) = v} R_m$.
//! 4. So $\lambda_v \otimes O_v = \bigoplus_{m(d) = v} \bigotimes_{e} \lambda_{e, m(e)}$: the
//!    count of the models that choose $v$.
//!
//! For probabilities, $f$ is linear in $\lambda_v$ (step 2), so $O_v = \partial f / \partial
//! \lambda_v$, the gradient, and $\lambda_v O_v / f$ is the probability of $v$ given the formula.
//! With $\max$, $\lambda_v \otimes O_v$ is the weight of the most probable model that chooses
//! $v$; with $\vee$, whether a model chooses $v$.
//!
//! # Best models
//!
//! In a selective semiring ([`SelectiveSemiring`](crate::semiring::SelectiveSemiring)),
//! $a \oplus b$ is $a$ or $b$, so the value of a sum is the value of one of its inputs.
//! [`ArithmeticCircuit::best_model`] goes down from the root, keeps every input of a product and,
//! of a sum, its first input of the same value, and reads the values of the leaves it reaches.
//! Step by step:
//!
//! 1. Going up from the leaves, the $\otimes$ of the labels kept below a node is its value: a leaf
//!    is its label, a product the $\otimes$ of all its inputs, which are kept, and a sum the
//!    value of the input kept (selectivity).
//! 2. What is kept is one term of the expansion of $f$ (first section): one model, with one value
//!    of each distribution (smooth and decomposable).
//! 3. So the model weighs the count, the $\oplus$ of all the models: with $\max$, the weight of
//!    the most probable model; with $\vee$, the model exists.
//!
//! The first input of a sum is the first value the search explored, the one of the largest label:
//! the tie between equally good models is broken so, deterministically. The circuit of a lower
//! bound counts only models, so its best model is a model whose count is the lower bound: with an
//! upper bound $u$ and a lower bound $\ell$, the best count is at most $u / \ell$ times its count.
//! The circuit of an upper bound also counts non-models, and is not decoded. A semiring that is
//! not selective has no best model:
//!
//! ```compile_fail
//! # use schlandals::compilation::ArithmeticCircuit;
//! # use schlandals::modelling::Labels;
//! # use schlandals::semiring::LogProbability;
//! # fn decode(circuit: &ArithmeticCircuit, labels: &Labels<LogProbability>) {
//! // The sum of probabilities is none of its inputs
//! let model = circuit.best_model(labels);
//! # }
//! ```
//!
//! # Rounding
//!
//! The circuit computes with the operations of the semiring of the labels: for
//! [`LogProbability`](crate::semiring::LogProbability), in log space, as the search does (see
//! [Rounding](crate::search#rounding)), so long products of small weights do not underflow.
//! [`ArithmeticCircuit::evaluate`] and [`ArithmeticCircuit::outside`] round to nearest.
//! [`ArithmeticCircuit::evaluate_bound`] and [`ArithmeticCircuit::value`] round down for the
//! circuit of a lower bound, up for that of an upper bound (see
//! [`crate::compilation::Compilation::Bounds`]), and to nearest for an exact circuit, so that the
//! bounds stay bounds despite the rounding. The outside values are not bounds.
//!
//! # Design notes
//!
//! - **The labels are an argument, and evaluation does not change the circuit**: each call works
//!   in its own buffer, so one circuit can be evaluated for several labels at once, from several
//!   threads.
//! - **The value is computed once**, when the compilation ends: rounding a bound needs an ordered
//!   semiring, and a circuit of a semiring without an order is exact; the compilation knows which.
//! - **No division**: the probability of a value given the formula is
//!   $\lambda_v O_v / f$, which the semiring cannot compute; [`crate::learning`] gives it for its
//!   queries, as the shares.

pub(crate) mod circuit;
mod node;

pub use circuit::ArithmeticCircuit;
