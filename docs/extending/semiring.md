# Adding a semiring

Schlandals counts in a *semiring*. The probability is one choice, but the same search and the
same circuits also compute the weight of the most probable model, the number of models,
expectations, and more. A new semiring is the main way to make Schlandals compute something
new, and it is written in Rust.

This chapter shows how, with the two semirings everyone knows: the **probability** ($+$,
$\times$) and the **max-product** ($\max$, $\times$), whose count is the weight of the most
probable model. Schlandals has both already (`LogProbability` and `MaxLogProbability`, which keep
logarithms so that small probabilities do not underflow); here they are written again on plain
floats, so that the code is short and only shows what a semiring needs. The code is in
`tests/semiring_guide.rs`, which `cargo test` compiles and runs, and it uses only the public API
of the crate, as a crate that depends on Schlandals would.

## What a semiring is here

A commutative semiring $(S, \oplus, \otimes, \bar 0, \bar 1)$ has an associative and commutative
$\oplus$ of neutral element $\bar 0$, an associative and commutative $\otimes$ of neutral element
$\bar 1$, $\otimes$ distributes over $\oplus$, and $\bar 0 \otimes a = \bar 0$. Each value $v$ of
each distribution $d$ has a *label* $\lambda_{dv} \in S$, and the count of a problem is its
algebraic model count (Kimmig, Van den Broeck and De Raedt, "Algebraic model counting", Journal
of Applied Logic, 2017):

$$
\mathrm{AMC} = \bigoplus_{m \text{ model}} \; \bigotimes_{d} \lambda_{d, m(d)},
$$

over the choices $m$ of one value per distribution that satisfy the problem. With $+$ and
$\times$ it is the probability; with $\max$ and $\times$, the weight of the most probable model.

The circuits of a compilation are smooth, decomposable and deterministic, so they give the AMC in
any commutative semiring, with no other law. What each part of Schlandals needs is a trait of
`schlandals::semiring`, implemented by the type of the elements:

| To | the semiring implements | and uses |
|---|---|---|
| compile exactly, evaluate a circuit, get the outside values | `Semiring` | `compilation::compile_exact`, `ArithmeticCircuit::evaluate`, `outside` |
| search, with bounds and an epsilon, and compile with bounds | `OrderedSemiring` | `search::solve`, `compilation::compile`, `evaluate_bound` |
| decode a best model from a circuit | `SelectiveSemiring` | `ArithmeticCircuit::best_model` |
| make labels from numbers | `FromWeight` | `Labels::from_weights` |

Without `FromWeight`, the labels are given as elements, with `Labels::new`. The laws are
documented with each trait (see the [Rust API](https://aia-uclouvain.github.io/schlandals/rust-api/schlandals/semiring/index.html)),
not checked: a semiring that breaks them gives wrong counts, so test them (see below).

## The probability

### The semiring

A semiring is its element type: here a float, with its $\bar 0$, $\bar 1$, $\oplus$ and
$\otimes$. That is all that exact compilation and circuits need.

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start probability]"
:end-before: "// [docs:end probability]"
```

### The order, for bounds

The search computes a lower and an upper bound, $\ell \le \mathrm{AMC} \le u$, and stops when they
are close enough for an epsilon. For this it needs an `OrderedSemiring`: an order $\le$ such that

1. $a \le a \oplus b$: the lower bound adds up some of the models, the count all of them, and the
   upper bound all of them and some non-models, so adding terms only increases;
2. $a \le b$ implies $a \oplus c \le b \oplus c$ and $a \otimes c \le b \otimes c$: the bounds of
   the sub-problems combine, by sums and products, into bounds of the problem;
3. each operation comes rounded down (`add_down`, `mul_down`) and up (`add_up`, `mul_up`), so that
   the bounds hold despite the rounding of floating point;
4. `is_within(u, l, ε)` decides when bounds are close enough. It may hold for $\varepsilon = 0$
   only if $u \le \ell$, keeps holding for a larger epsilon, and combines as the search combines
   sub-problems (laws W⊗ and W⊕ below).

For probabilities, the order is the order of the numbers, and 1 and 2 hold for non-negative
numbers. For 3: a float operation gives the exact result rounded to the nearest float, so the
float just below it is at most the exact result, and the float just above it at least
(`next_down` and `next_up`). Zero stays zero, so that a branch without models keeps a lower bound
of 0.

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start probability-ordered]"
:end-before: "// [docs:end probability-ordered]"
```

For 4, `is_within` is $u \le \ell (1 + \varepsilon)^2$. The estimate $\sqrt{\ell u}$ is then within
a factor $1 + \varepsilon$ of the probability $p$, step by step:

- from $u \le \ell (1 + \varepsilon)^2$, $\sqrt{\ell u} \le \sqrt{\ell^2 (1 + \varepsilon)^2} = \ell (1 + \varepsilon) \le p (1 + \varepsilon)$, the last step from $\ell \le p$;
- from $\ell \ge u / (1 + \varepsilon)^2$, $\sqrt{\ell u} \ge \sqrt{u^2 / (1 + \varepsilon)^2} = u / (1 + \varepsilon) \ge p / (1 + \varepsilon)$, the last step from $u \ge p$.

The search splits the epsilon of a sub-problem between its independent components, and the
two laws that make this sound are:

- **W⊗**: bounds within $\varepsilon_i$ for each component $i$, with
  $\prod_i (1 + \varepsilon_i) \le 1 + \varepsilon$, give a product within $\varepsilon$. Multiplying
  the inequalities $u_i \le \ell_i (1 + \varepsilon_i)^2$ side by side (all terms are at least 0),
  $\prod_i u_i \le \prod_i \ell_i \cdot \big(\prod_i (1 + \varepsilon_i)\big)^2 \le \prod_i \ell_i \cdot (1 + \varepsilon)^2$.
- **W⊕**: bounds within $\varepsilon$ add up to bounds within $\varepsilon$. Adding the two
  inequalities, $u_1 + u_2 \le (1 + \varepsilon)^2 \ell_1 + (1 + \varepsilon)^2 \ell_2 = (1 + \varepsilon)^2 (\ell_1 + \ell_2)$.

`diagnostic_value` is optional: it is the number written for the bounds in the data log.

### Labels from numbers

With `FromWeight`, labels are made from the weights as the input formats give them. A weight of
the probability semiring is its own label; a negative or infinite one is refused.

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start from-weight]"
:end-before: "// [docs:end from-weight]"
```

### Using it

On the graph of [the chapter on probabilistic graphs](../guide/probabilistic-graphs.md), the
search gives the probability that A (node 0) does not reach E (node 4), 0.37904:

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start probability-search]"
:end-before: "// [docs:end probability-search]"
:dedent: 4
```

## The max-product

The max-product semiring replaces the sum by the maximum: its count is the largest weight of a
model. The maximum of two floats is one of them, exactly, so `add_down` and `add_up` need no
rounding; the product rounds as before, and `is_within` is the same test. A semiring whose
$\oplus$ always returns one of its two arguments is *selective*, and says so with the marker trait
`SelectiveSemiring`: at each sum of a circuit, the input of the largest count is then a choice of
the best model, and `best_model` follows these choices from the root to read the model off the
circuit (Goodman, "Semiring parsing", Computational Linguistics, 1999).

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start max]"
:end-before: "// [docs:end max]"
```

The search gives the weight of the most probable subgraph in which A does not reach E, and the
compiled circuit the subgraph itself:

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start max-model]"
:end-before: "// [docs:end max-model]"
:dedent: 4
```

The weight is 0.03024: the subgraph without A → B, C → E and D → E, of weight
$0.6 \times 0.8 \times 0.5 \times 0.6 \times 0.3 \times 0.7$. The test checks both semirings against
the enumeration of the 64 subgraphs.

## Testing the laws

Check every law on a set of elements that covers the special cases ($\bar 0$, $\bar 1$, very small
and large values), with an equality up to the rounding for a floating-point semiring:

```{literalinclude} ../../tests/semiring_guide.rs
:language: rust
:start-after: "// [docs:start laws]"
:end-before: "// [docs:end laws]"
:dedent: 4
```

Inside the crate, `semiring::laws` does it for you: `check_semiring`, `check_ordered` (with W⊗ and
W⊕) and `selects`, as the tests of the semirings of `src/semiring/` use them. Then compare the
counts of a few problems with an enumeration of their models, as `tests/semiring_guide.rs` does.

## In Python

The Python package chooses the semiring by name (`semiring="probability"` or `"max"`). Making a
new one available there means adding it to the bindings, in `src/bindings/`:

1. a name in `SemiringName` and its `parse` (`mod.rs`);
2. if its labels are given as numbers, an implementation of `FromLn` (labels from log-weights);
3. a branch for it where the functions match on `SemiringName`: `solve` (`search.rs`, ordered
   semirings), `Circuit.evaluate` and `Circuit.outside` (`circuit.rs`);
4. a Python test of its counts in `python/tests`, and the name in the docstrings and in
   `_schlandals.pyi`.

The learning layer (`Queries`, `schlandals.torch`) works with probabilities only. If you add a
semiring that others could use, a pull request is welcome.
