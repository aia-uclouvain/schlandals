//! The arithmetic circuit, its construction by the compiler and its evaluation. See the
//! [module documentation](super).

use super::node::{Node, NodeKind};
use crate::error::{Error, Result};
use crate::modelling::index::VariableIndex;
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::semiring::{LogProbability, Rounding};
use rustc_hash::FxHashMap;
use std::fmt::Write;

/// The index of a node in the circuit
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeIndex(pub(crate) usize);

/// A leaf of the circuit: the value `value` of the distribution `distribution`, both numbered as
/// in the input. A leaf names the value independently of any problem, so the leaves taken from
/// the problem before preprocessing and from the reduced one are the same; its label or weight is
/// given when the circuit is evaluated.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Leaf {
    distribution: usize,
    value: usize,
}

impl Leaf {
    /// The leaf of the probabilistic `variable` of `problem`
    pub(crate) fn of(problem: &Problem, variable: VariableIndex) -> Self {
        let distribution = problem[variable].distribution().unwrap();
        Self {
            distribution: problem[distribution].old_index(),
            value: problem[variable].index_in_distribution().unwrap(),
        }
    }
}

/// An arithmetic circuit compiled from a problem. See the [module documentation](super).
///
/// The weights given to [`evaluate`](Self::evaluate), [`gradient`](Self::gradient) and
/// [`marginals`](Self::marginals) have the shape of the [`labels`](Self::labels) it was compiled
/// with: entry `d` holds the weights of the values of distribution `d`, in the order of the
/// input.
#[derive(Debug, Clone)]
pub struct ArithmeticCircuit {
    /// The nodes, each after its inputs
    nodes: Vec<Node>,
    /// The inputs of the nodes, a slice per node
    inputs: Vec<NodeIndex>,
    /// The node of each leaf, by (distribution, value)
    leaves: FxHashMap<(usize, usize), NodeIndex>,
    /// The sum node of each set of leaves, so that it is built once
    leaf_sums: FxHashMap<Vec<NodeIndex>, NodeIndex>,
    /// The root, `None` for the empty circuit (no model)
    root: Option<NodeIndex>,
    /// The distributions that preprocessing left in no clause, with their remaining values: any of
    /// these values extends a model, so the value of the circuit is that of the root times the sum
    /// of their weights, for each of them. They are kept out of the nodes, which they would
    /// otherwise give a leaf per value.
    free: Vec<(usize, Vec<usize>)>,
    /// The labels the circuit was compiled with
    labels: Labels<LogProbability>,
    /// For each node, whether it is the sum of all the values of a distribution (1 for weights
    /// that sum to 1)
    full_sums: Vec<bool>,
    /// How the value is rounded: down for the circuit of a lower bound, up for that of an upper
    /// bound
    rounding: Rounding,
}

impl Default for ArithmeticCircuit {
    fn default() -> Self {
        Self::new()
    }
}

// --- CONSTRUCTION, BY THE COMPILER ---

impl ArithmeticCircuit {
    /// An empty circuit, whose value is 0
    pub(crate) fn new() -> Self {
        Self {
            nodes: vec![],
            inputs: vec![],
            leaves: FxHashMap::default(),
            leaf_sums: FxHashMap::default(),
            root: None,
            free: vec![],
            labels: Labels::empty(),
            full_sums: vec![],
            rounding: Rounding::Nearest,
        }
    }

    /// Rounds the value of the circuit with `rounding`: down for a lower bound, up for an upper
    /// bound
    pub(crate) fn set_rounding(&mut self, rounding: Rounding) {
        self.rounding = rounding;
    }

    /// Records the labels the circuit was compiled with, once it is built, and which of its sums
    /// are the sum of all the values of a distribution
    pub(crate) fn set_labels(&mut self, labels: Labels<LogProbability>) {
        let shape = labels.shape();
        self.full_sums = vec![false; self.nodes.len()];
        for (leaves, sum) in self.leaf_sums.iter() {
            let distributions = leaves
                .iter()
                .filter_map(|l| match self.nodes[l.0].kind() {
                    NodeKind::Leaf { distribution, .. } => Some(distribution),
                    _ => None,
                })
                .collect::<Vec<usize>>();
            if let Some(d) = distributions.first()
                && distributions.iter().all(|x| x == d)
                && leaves.len() == shape[*d]
            {
                self.full_sums[sum.0] = true;
            }
        }
        self.labels = labels;
    }

    /// A product node with `number_inputs` inputs, to set with `add_input` before `add_node`
    pub(crate) fn prod_node(&mut self, number_inputs: usize) -> Node {
        self.internal_node(NodeKind::Product, number_inputs)
    }

    /// A sum node with `number_inputs` inputs, to set with `add_input` before `add_node`
    pub(crate) fn sum_node(&mut self, number_inputs: usize) -> Node {
        self.internal_node(NodeKind::Sum, number_inputs)
    }

    fn internal_node(&mut self, kind: NodeKind, number_inputs: usize) -> Node {
        let node = Node::new(kind, self.inputs.len(), number_inputs);
        self.inputs
            .extend(std::iter::repeat_n(NodeIndex(0), number_inputs));
        node
    }

    /// Adds `node`, whose inputs must all be set, and returns its index
    pub(crate) fn add_node(&mut self, node: Node) -> NodeIndex {
        let id = NodeIndex(self.nodes.len());
        self.nodes.push(node);
        id
    }

    /// Sets the input at position `index` of the vector of inputs
    pub(crate) fn add_input(&mut self, index: usize, node: NodeIndex) {
        self.inputs[index] = node;
    }

    pub(crate) fn set_root(&mut self, root: NodeIndex) {
        self.root = Some(root);
    }

    /// Multiplies the circuit by the sum of the weights of `leaves`, the remaining values of a
    /// distribution that preprocessing left in no clause
    pub(crate) fn add_free_distribution(&mut self, leaves: &[Leaf]) {
        if let Some(first) = leaves.first() {
            self.free
                .push((first.distribution, leaves.iter().map(|l| l.value).collect()));
        }
    }

    /// The node of the leaf, created the first time it is asked for
    pub(crate) fn leaf(&mut self, leaf: &Leaf) -> NodeIndex {
        let key = (leaf.distribution, leaf.value);
        if let Some(node) = self.leaves.get(&key) {
            return *node;
        }
        let node = self.add_node(Node::new(
            NodeKind::Leaf {
                distribution: leaf.distribution,
                value: leaf.value,
            },
            0,
            0,
        ));
        self.leaves.insert(key, node);
        node
    }

    /// The sum of the leaves, created the first time this set of leaves is asked for
    pub(crate) fn leaf_sum(&mut self, leaves: &[Leaf]) -> NodeIndex {
        let mut nodes = leaves.iter().map(|l| self.leaf(l)).collect::<Vec<_>>();
        nodes.sort();
        if let Some(node) = self.leaf_sums.get(&nodes) {
            return *node;
        }
        let sum = self.sum_node(nodes.len());
        for (i, leaf) in nodes.iter().enumerate() {
            self.add_input(sum.input_start() + i, *leaf);
        }
        let node = self.add_node(sum);
        self.leaf_sums.insert(nodes, node);
        node
    }
}

// --- EVALUATION ---

/// The operations of a circuit on its values, rounded as the circuit asks (see the module
/// documentation): to nearest for an exact circuit, down for the circuit of a lower bound and up
/// for that of an upper bound
trait Rounded {
    fn leaf(self, weight: f64) -> LogProbability;
    fn label(
        self,
        labels: &Labels<LogProbability>,
        distribution: usize,
        value: usize,
    ) -> LogProbability;
    fn sum(self, values: impl IntoIterator<Item = LogProbability>) -> LogProbability;
    fn product(self, values: impl IntoIterator<Item = LogProbability>) -> LogProbability;
    fn to_linear(self, value: LogProbability) -> f64;
}

impl Rounded for Rounding {
    fn leaf(self, weight: f64) -> LogProbability {
        match self {
            Rounding::Nearest => LogProbability::from_linear(weight),
            Rounding::Down => LogProbability::from_linear_down(weight),
            Rounding::Up => LogProbability::from_linear_up(weight),
        }
    }

    fn label(
        self,
        labels: &Labels<LogProbability>,
        distribution: usize,
        value: usize,
    ) -> LogProbability {
        *labels.rounded(distribution, value, self)
    }

    fn sum(self, values: impl IntoIterator<Item = LogProbability>) -> LogProbability {
        match self {
            Rounding::Nearest => LogProbability::sum(values),
            Rounding::Down => LogProbability::sum_down(values),
            Rounding::Up => LogProbability::sum_up(values),
        }
    }

    fn product(self, values: impl IntoIterator<Item = LogProbability>) -> LogProbability {
        match self {
            Rounding::Nearest => LogProbability::product(values),
            Rounding::Down => LogProbability::product_down(values),
            Rounding::Up => LogProbability::product_up(values),
        }
    }

    fn to_linear(self, value: LogProbability) -> f64 {
        match self {
            Rounding::Nearest => value.to_linear(),
            Rounding::Down => value.to_linear_down(),
            Rounding::Up => value.to_linear_up(),
        }
    }
}

impl ArithmeticCircuit {
    /// The labels the circuit was compiled with, in the order of the input
    pub fn labels(&self) -> &Labels<LogProbability> {
        &self.labels
    }

    /// The number of nodes (leaves, sums and products). The distributions that preprocessing
    /// left in no clause are not nodes: the value is multiplied by the sum of their weights.
    pub fn number_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// The weighted count of the models for the labels the circuit was compiled with: 0 if it is
    /// below the smallest `f64` (see [`log_value`](Self::log_value))
    pub fn value(&self) -> f64 {
        self.rounding
            .to_linear(self.evaluate_log(&self.compiled_leaves(), false))
    }

    /// The natural logarithm of [`value`](Self::value), $-\infty$ for 0. It does not underflow.
    pub fn log_value(&self) -> f64 {
        self.evaluate_log(&self.compiled_leaves(), false).ln()
    }

    /// The weighted count of the models for `weights`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `weights` does not have the shape of
    /// [`labels`](Self::labels), or holds a negative or non-finite weight.
    pub fn evaluate(&self, weights: &[Vec<f64>]) -> Result<f64> {
        self.check(weights)?;
        Ok(self
            .rounding
            .to_linear(self.evaluate_log(&self.leaves_of(weights), false)))
    }

    /// The natural logarithm of [`evaluate`](Self::evaluate).
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn log_evaluate(&self, weights: &[Vec<f64>]) -> Result<f64> {
        self.check(weights)?;
        Ok(self.evaluate_log(&self.leaves_of(weights), false).ln())
    }

    /// The weighted count of the models for `weights`, and its derivative with respect to each
    /// weight, with the shape of `weights` (0 for the values not in the circuit). Both are
    /// rounded to nearest, and are 0 below the smallest `f64` (see
    /// [`log_gradient`](Self::log_gradient)).
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn gradient(&self, weights: &[Vec<f64>]) -> Result<(f64, Vec<Vec<f64>>)> {
        let (value, gradient) = self.log_gradient(weights)?;
        Ok((value.exp(), map(&gradient, f64::exp)))
    }

    /// The natural logarithms of [`gradient`](Self::gradient): of the count and of each
    /// derivative ($-\infty$ for 0). The derivatives of the count are at least 0, so they have a
    /// logarithm.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn log_gradient(&self, weights: &[Vec<f64>]) -> Result<(f64, Vec<Vec<f64>>)> {
        self.check(weights)?;
        let leaves = map(weights, LogProbability::from_linear);
        let (value, gradient) = self.gradient_log(&leaves, false);
        Ok((value.ln(), map(&gradient, LogProbability::ln)))
    }

    /// The probability of each value given that the formula holds, for `weights`: the weight of
    /// the models that choose it divided by the weight of all the models,
    /// $w \thinspace (\partial f / \partial w) / f$, computed from the logarithms so that it does
    /// not underflow.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate), and [`Error::InvalidArgument`] if the formula has no model
    /// of positive weight for `weights`.
    pub fn marginals(&self, weights: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        self.check(weights)?;
        let leaves = map(weights, LogProbability::from_linear);
        let (value, gradient) = self.gradient_log(&leaves, false);
        if value.is_zero() {
            return Err(Error::invalid_argument(
                "weights: the formula has no model of positive weight, so no marginal",
            ));
        }
        Ok(gradient
            .iter()
            .zip(leaves.iter())
            .map(|(g, w)| {
                g.iter()
                    .zip(w.iter())
                    .map(|(g, w)| (g.ln() + w.ln() - value.ln()).exp())
                    .collect()
            })
            .collect())
    }

    /// The circuit in the DOT language of Graphviz: leaves are labelled `d<distribution>
    /// v<value>`, sums `+` and products `x`, and every edge goes from an input to its node.
    pub fn to_dot(&self) -> String {
        let mut out = String::from("digraph {\n");
        for (id, node) in self.nodes.iter().enumerate() {
            let (shape, label) = match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => ("doublecircle", format!("d{distribution} v{value}")),
                NodeKind::Sum => ("circle", "+".to_string()),
                NodeKind::Product => ("square", "x".to_string()),
            };
            let _ = writeln!(out, "\t{id} [shape={shape},label=\"{label}\"];");
        }
        for (id, node) in self.nodes.iter().enumerate() {
            for input in node.inputs() {
                let _ = writeln!(out, "\t{} -> {id};", self.inputs[input].0);
            }
        }
        for (distribution, values) in self.free.iter() {
            let _ = writeln!(
                out,
                "\t// times the sum of the weights of values {values:?} of distribution {distribution}"
            );
        }
        out.push_str("}\n");
        out
    }

    /// Refuses weights that do not have the shape of the compiled ones or are not finite and
    /// non-negative
    fn check(&self, weights: &[Vec<f64>]) -> Result<()> {
        let given = weights.iter().map(|d| d.len()).collect::<Vec<_>>();
        if given != self.labels.shape() {
            return Err(Error::invalid_argument(format!(
                "weights: the circuit has distributions of {:?} values, {given:?} were given",
                self.labels.shape(),
            )));
        }
        if let Some((d, w)) = weights
            .iter()
            .enumerate()
            .flat_map(|(d, ws)| ws.iter().map(move |w| (d, *w)))
            .find(|(_, w)| !(w.is_finite() && *w >= 0.0))
        {
            return Err(Error::invalid_argument(format!(
                "weights: distribution {d} has the weight {w}, which is not finite and at least 0"
            )));
        }
        Ok(())
    }

    /// The leaves for the linear `weights`, rounded in the direction of the circuit
    fn leaves_of(&self, weights: &[Vec<f64>]) -> Vec<Vec<LogProbability>> {
        map(weights, |w| self.rounding.leaf(w))
    }

    /// The leaves for the labels the circuit was compiled with, rounded in its direction
    fn compiled_leaves(&self) -> Vec<Vec<LogProbability>> {
        self.labels
            .shape()
            .iter()
            .enumerate()
            .map(|(d, size)| {
                (0..*size)
                    .map(|v| self.rounding.label(&self.labels, d, v))
                    .collect()
            })
            .collect()
    }

    /// The value of every node for the weights `leaves` (one entry per distribution and value),
    /// with `rounding`. With `normalised` (see `gradient_log`), the sums of all the values of a
    /// distribution are exactly 1.
    fn node_values(
        &self,
        leaves: &[Vec<LogProbability>],
        normalised: bool,
        rounding: Rounding,
    ) -> Vec<LogProbability> {
        let mut values: Vec<LogProbability> = Vec::with_capacity(self.nodes.len());
        for (id, node) in self.nodes.iter().enumerate() {
            let inputs = || node.inputs().map(|i| values[self.inputs[i].0]);
            let value = match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => leaves[distribution][value],
                NodeKind::Sum if normalised && self.is_full_sum(id) => LogProbability::ONE,
                NodeKind::Sum => rounding.sum(inputs()),
                NodeKind::Product => rounding.product(inputs()),
            };
            values.push(value);
        }
        values
    }

    /// Whether node `id` is the sum of all the values of a distribution
    fn is_full_sum(&self, id: usize) -> bool {
        self.full_sums.get(id).copied().unwrap_or(false)
    }

    /// The sum of the weights of each free distribution
    fn free_sums(&self, leaves: &[Vec<LogProbability>]) -> Vec<LogProbability> {
        self.free
            .iter()
            .map(|(d, values)| self.rounding.sum(values.iter().map(|v| leaves[*d][*v])))
            .collect()
    }

    /// The value of the circuit for the weights `leaves`, rounded in its direction; with
    /// `normalised` as in `gradient_log`
    pub(crate) fn evaluate_log(
        &self,
        leaves: &[Vec<LogProbability>],
        normalised: bool,
    ) -> LogProbability {
        let Some(root) = self.root else {
            return LogProbability::ZERO;
        };
        let root = self.node_values(leaves, normalised, self.rounding)[root.0];
        self.rounding
            .product(std::iter::once(root).chain(self.free_sums(leaves)))
    }

    /// The value of the circuit for the weights `leaves`, and its derivative with respect to each
    /// of them, rounded to nearest (see the module documentation).
    ///
    /// With `normalised`, the weights of each distribution sum to 1, the sums of all the values
    /// of a distribution are taken as exactly 1, and the derivatives that go through them are
    /// left out. Such a sum is 1 whatever the weights that sum to 1, so moving them along such
    /// weights does not change it: through a softmax $p_v = e^{\theta_v} / \sum_u e^{\theta_u}$,
    /// the leaves of the sum contribute
    /// $\sum_v \frac{\partial p_v}{\partial \theta_k} = \sum_v p_v (\delta_{vk} - p_k) = p_k -
    /// p_k \sum_v p_v = 0$ to the derivative in $\theta_k$. The learning uses it, and saves the
    /// propagation through these sums.
    pub(crate) fn gradient_log(
        &self,
        leaves: &[Vec<LogProbability>],
        normalised: bool,
    ) -> (LogProbability, Vec<Vec<LogProbability>>) {
        let mut gradient = map(leaves, |_| LogProbability::ZERO);
        let Some(root) = self.root else {
            return (LogProbability::ZERO, gradient);
        };
        // The values to nearest, whatever the direction of the circuit
        let values = self.node_values(leaves, normalised, Rounding::Nearest);
        let mut derivatives = vec![LogProbability::ZERO; self.nodes.len()];
        derivatives[root.0] = LogProbability::ONE;
        // The nodes come after their inputs, so going down the indexes visits a node after all
        // its parents: its derivative is complete when it is passed on.
        for id in (0..=root.0).rev() {
            let derivative = derivatives[id];
            if derivative.is_zero() || (normalised && self.is_full_sum(id)) {
                continue;
            }
            let node = &self.nodes[id];
            let inputs = node
                .inputs()
                .map(|i| self.inputs[i].0)
                .collect::<Vec<usize>>();
            match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => gradient[distribution][value] = gradient[distribution][value].add(derivative),
                NodeKind::Sum => {
                    for input in inputs {
                        derivatives[input] = derivatives[input].add(derivative);
                    }
                }
                NodeKind::Product => {
                    // The derivative in input i is that of the node times the product of the
                    // other inputs, prefix[i] * suffix[i + 1]: no division, and inputs of value
                    // 0 need no special case (their logarithm is -inf)
                    let mut suffix = vec![LogProbability::ONE; inputs.len() + 1];
                    for i in (0..inputs.len()).rev() {
                        suffix[i] = suffix[i + 1].mul(values[inputs[i]]);
                    }
                    let mut prefix = derivative;
                    for (i, input) in inputs.iter().enumerate() {
                        if !(normalised && self.is_full_sum(*input)) {
                            derivatives[*input] =
                                derivatives[*input].add(prefix.mul(suffix[i + 1]));
                        }
                        prefix = prefix.mul(values[*input]);
                    }
                }
            }
        }
        // The value is r S_1 ... S_k, with r that of the root and S_i the sum of the weights of
        // free distribution i: its derivative is that of r times the product of the S_i for a
        // leaf of the nodes, and r times the product of the other S_j for a value of free
        // distribution i (prefix and suffix products again)
        let sums = self
            .free
            .iter()
            .map(|(d, values)| LogProbability::sum(values.iter().map(|v| leaves[*d][*v])))
            .collect::<Vec<LogProbability>>();
        let mut suffix_sums = vec![LogProbability::ONE; sums.len() + 1];
        for i in (0..sums.len()).rev() {
            suffix_sums[i] = suffix_sums[i + 1].mul(sums[i]);
        }
        let free_product = suffix_sums[0];
        for g in gradient.iter_mut().flatten() {
            *g = g.mul(free_product);
        }
        let mut prefix = values[root.0];
        for (i, (d, free_values)) in self.free.iter().enumerate() {
            let others = prefix.mul(suffix_sums[i + 1]);
            for v in free_values {
                gradient[*d][*v] = gradient[*d][*v].add(others);
            }
            prefix = prefix.mul(sums[i]);
        }
        (values[root.0].mul(free_product), gradient)
    }
}

/// `values` with `f` applied to each entry
fn map<A: Copy, B>(values: &[Vec<A>], f: impl Fn(A) -> B) -> Vec<Vec<B>> {
    values
        .iter()
        .map(|d| d.iter().map(|v| f(*v)).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;
    use crate::preprocess::reduce;
    use crate::search_state::SearchState;

    fn leaf(distribution: usize, value: usize) -> Leaf {
        Leaf {
            distribution,
            value,
        }
    }

    /// The labels of `weights`, for distributions of their sizes
    fn labels(weights: &[Vec<f64>]) -> Labels<LogProbability> {
        let mut builder = ProblemBuilder::new();
        for w in weights {
            builder.add_distribution(w.len()).unwrap();
        }
        Labels::from_weights(&builder.build(), weights).unwrap()
    }

    /// The weights `small_circuit` is compiled with
    const WEIGHTS: [[f64; 2]; 2] = [[0.3, 0.7], [0.4, 0.6]];

    /// The circuit (d0v0 + d0v1) * d1v0 + d0v0 * (d1v0 + d1v1), whose value is
    /// (a0 + a1) b0 + a0 (b0 + b1) for the weights a of distribution 0 and b of distribution 1.
    fn small_circuit() -> ArithmeticCircuit {
        let mut circuit = ArithmeticCircuit::new();
        let a = circuit.leaf_sum(&[leaf(0, 0), leaf(0, 1)]);
        let b0 = circuit.leaf(&leaf(1, 0));
        let a0 = circuit.leaf(&leaf(0, 0));
        let b = circuit.leaf_sum(&[leaf(1, 1), leaf(1, 0)]);
        let left = circuit.prod_node(2);
        circuit.add_input(left.input_start(), a);
        circuit.add_input(left.input_start() + 1, b0);
        let left = circuit.add_node(left);
        let right = circuit.prod_node(2);
        circuit.add_input(right.input_start(), a0);
        circuit.add_input(right.input_start() + 1, b);
        let right = circuit.add_node(right);
        let root = circuit.sum_node(2);
        circuit.add_input(root.input_start(), left);
        circuit.add_input(root.input_start() + 1, right);
        let root = circuit.add_node(root);
        circuit.set_root(root);
        circuit.set_labels(labels(&WEIGHTS.map(|w| w.to_vec())));
        circuit
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn a_leaf_is_named_by_the_input_numbering_and_created_once() {
        // The search stores the values of a distribution by decreasing label: in the reduced
        // problem, the value 1 (weight 0.3) is second, and its leaf is still value 0 of
        // distribution 0.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_clause(vec![-1, -3]).unwrap();
        let problem = builder.build();
        let labels = labels(&[vec![0.3, 0.7]]);
        let state = SearchState::new(&problem, &labels);
        let problem = reduce(&problem, &state).problem;
        let l = Leaf::of(&problem, VariableIndex(1));
        assert_eq!(
            Leaf {
                distribution: 0,
                value: 0,
            },
            l
        );
        let mut circuit = ArithmeticCircuit::new();
        let node = circuit.leaf(&l);
        assert_eq!(node, circuit.leaf(&l.clone()));
        assert_ne!(node, circuit.leaf(&Leaf::of(&problem, VariableIndex(0))));
        assert_eq!(2, circuit.number_nodes());
    }

    #[test]
    fn a_sum_of_leaves_is_built_once_whatever_the_order_of_the_leaves() {
        let mut circuit = ArithmeticCircuit::new();
        let sum = circuit.leaf_sum(&[leaf(0, 0), leaf(0, 1)]);
        assert_eq!(sum, circuit.leaf_sum(&[leaf(0, 1), leaf(0, 0)]));
        assert_eq!(3, circuit.number_nodes());
    }

    #[test]
    fn the_value_follows_the_weights() {
        let circuit = small_circuit();
        // (0.3 + 0.7) 0.4 + 0.3 (0.4 + 0.6) = 0.7
        assert!(close(0.7, circuit.value()));
        // (1 + 2) 3 + 1 (3 + 4) = 16
        let w = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert!(close(16.0, circuit.evaluate(&w).unwrap()));
    }

    #[test]
    fn an_empty_product_is_1_an_empty_sum_is_0_and_an_empty_circuit_is_0() {
        let mut circuit = ArithmeticCircuit::new();
        circuit.set_labels(labels(&[vec![0.25]]));
        assert!(close(0.0, circuit.value()));
        let a = circuit.leaf(&leaf(0, 0));
        let product = circuit.prod_node(0);
        let product = circuit.add_node(product);
        let sum = circuit.sum_node(0);
        let sum = circuit.add_node(sum);
        let root = circuit.prod_node(2);
        circuit.add_input(root.input_start(), a);
        circuit.add_input(root.input_start() + 1, product);
        let root = circuit.add_node(root);
        circuit.set_root(root);
        assert!(close(0.25, circuit.value()));
        let leaves = map(&[vec![0.25]], LogProbability::from_linear);
        let values = circuit.node_values(&leaves, false, Rounding::Nearest);
        assert_eq!(
            (LogProbability::ONE, LogProbability::ZERO),
            (values[product.0], values[sum.0])
        );
    }

    #[test]
    fn the_gradient_is_the_derivative_of_the_value() {
        // f = (a0 + a1) b0 + a0 (b0 + b1): df/da0 = 2 b0 + b1, df/da1 = b0, df/db0 = a0 + a1 + a0,
        // df/db1 = a0. With a0 = 0 and b1 = 0, an input of a product is 0.
        let circuit = small_circuit();
        for (a0, a1, b0, b1) in [(0.3, 0.7, 0.4, 0.6), (0.0, 2.0, 3.0, 0.0)] {
            let (value, g) = circuit.gradient(&[vec![a0, a1], vec![b0, b1]]).unwrap();
            assert!(close((a0 + a1) * b0 + a0 * (b0 + b1), value));
            assert!(close(2.0 * b0 + b1, g[0][0]) && close(b0, g[0][1]));
            assert!(close(2.0 * a0 + a1, g[1][0]) && close(a0, g[1][1]));
        }
    }

    #[test]
    fn the_marginals_are_the_share_of_each_value() {
        // f = (a0 + a1) b0 + a0 (b0 + b1). With a = (0.3, 0.7) and b = (0.4, 0.6), f = 0.7, and
        // the models with a0 weigh a0 b0 + a0 (b0 + b1) = 0.42: P(a0) = 0.6.
        let circuit = small_circuit();
        let m = circuit.marginals(&WEIGHTS.map(|w| w.to_vec())).unwrap();
        assert!(close(0.42 / 0.7, m[0][0]) && close(0.28 / 0.7, m[0][1]));
        assert!(close((0.4 + 0.12) / 0.7, m[1][0]) && close(0.18 / 0.7, m[1][1]));
        assert!(matches!(
            circuit.marginals(&[vec![0.0, 0.0], vec![1.0, 1.0]]),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn weights_of_another_shape_or_not_finite_are_refused() {
        let circuit = small_circuit();
        for weights in [
            vec![vec![0.5, 0.5]],
            vec![vec![0.5, 0.5], vec![1.0]],
            vec![vec![0.5, -0.5], vec![0.5, 0.5]],
            vec![vec![0.5, f64::NAN], vec![0.5, 0.5]],
        ] {
            assert!(matches!(
                circuit.evaluate(&weights),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn the_dot_export_has_every_node_and_edge() {
        let dot = small_circuit().to_dot();
        assert!(dot.starts_with("digraph {"));
        assert_eq!(9, dot.matches("shape=").count());
        assert_eq!(10, dot.matches(" -> ").count());
        assert!(dot.contains("label=\"d1 v0\""));
    }

    #[test]
    fn the_sums_of_all_the_values_of_a_distribution_are_known() {
        let circuit = small_circuit();
        let full = (0..circuit.number_nodes())
            .filter(|id| circuit.is_full_sum(*id))
            .count();
        assert_eq!(2, full);
    }

    #[test]
    fn normalised_weights_skip_the_full_sums_without_changing_the_softmax_gradient() {
        // f = (a0 + a1) b0 + a0 (b0 + b1). With weights that sum to 1, the derivative of f in a
        // softmax parameter of a distribution, sum_v df/dp_v p_v (delta_vk - p_k), is the same
        // with or without the derivatives through the full sums.
        let circuit = small_circuit();
        let weights = [vec![0.25, 0.75], vec![0.5, 0.5]];
        let leaves = map(&weights, LogProbability::from_linear);
        let (value, all) = circuit.gradient_log(&leaves, false);
        let (same, skipped) = circuit.gradient_log(&leaves, true);
        assert!(close(value.to_linear(), same.to_linear()));
        for d in 0..2 {
            for k in 0..2 {
                let through_softmax = |g: &[Vec<LogProbability>]| {
                    (0..2).fold(0.0, |acc, v| {
                        let delta = if v == k { 1.0 } else { 0.0 };
                        acc + g[d][v].to_linear() * weights[d][v] * (delta - weights[d][k])
                    })
                };
                assert!(close(through_softmax(&all), through_softmax(&skipped)));
            }
        }
    }

    #[test]
    fn a_circuit_rounded_down_or_up_brackets_the_value() {
        // f = 0.7 for the compiled weights (see `the_value_follows_the_weights`)
        let mut circuit = small_circuit();
        let nearest = circuit.log_value();
        circuit.set_rounding(Rounding::Down);
        let (down, down_linear) = (circuit.log_value(), circuit.value());
        circuit.set_rounding(Rounding::Up);
        let (up, up_linear) = (circuit.log_value(), circuit.value());
        assert!(down < nearest && nearest < up && up - down < 1e-14);
        assert!(down_linear <= 0.7 && 0.7 <= up_linear);
    }

    #[test]
    fn values_below_the_smallest_f64_keep_their_logarithm() {
        // With every weight multiplied by 1e-200, f = (a0 + a1) b0 + a0 (b0 + b1) is multiplied by
        // 1e-400: its value underflows to 0, not its logarithm, nor the marginals, which do not
        // change (the models keep their shares)
        let circuit = small_circuit();
        let small = [vec![0.3e-200, 0.7e-200], vec![0.4e-200, 0.6e-200]];
        assert_eq!(0.0, circuit.evaluate(&small).unwrap());
        let log = circuit.log_evaluate(&small).unwrap();
        assert!(
            (log - (0.7f64.ln() - 400.0 * 10f64.ln())).abs() < 1e-9,
            "{log}"
        );
        let (log_value, log_gradient) = circuit.log_gradient(&small).unwrap();
        assert!((log_value - log).abs() < 1e-12);
        // df/da1 = b0 = 0.4e-200
        assert!((log_gradient[0][1] - 0.4e-200f64.ln()).abs() < 1e-12);
        let tiny = circuit.marginals(&small).unwrap();
        let normal = circuit.marginals(&WEIGHTS.map(|w| w.to_vec())).unwrap();
        for d in 0..2 {
            for v in 0..2 {
                assert!(close(normal[d][v], tiny[d][v]), "{d} {v}");
            }
        }
    }
}
