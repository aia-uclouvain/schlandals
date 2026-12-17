//! The arithmetic circuit, its construction by the compiler and its evaluation. See the
//! [module documentation](super).

use super::node::{Node, NodeKind};
use crate::error::{Error, Result};
use crate::modelling::index::VariableIndex;
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::semiring::{LogProbability, OrderedSemiring, Rounding, SelectiveSemiring, Semiring};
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
    /// The distribution and value of the leaf, numbered as in the input
    #[cfg(test)]
    pub(crate) fn name(&self) -> (usize, usize) {
        (self.distribution, self.value)
    }

    /// The leaf of the probabilistic `variable` of `problem`
    pub(crate) fn of(problem: &Problem, variable: VariableIndex) -> Self {
        let distribution = problem[variable].distribution().unwrap();
        Self {
            distribution: problem[distribution].old_index(),
            value: problem[variable].index_in_distribution().unwrap(),
        }
    }
}

/// An arithmetic circuit compiled from a problem in the semiring `S`. See the
/// [module documentation](super).
///
/// The labels given to [`evaluate`](Self::evaluate), [`evaluate_bound`](Self::evaluate_bound) and
/// [`outside`](Self::outside) may be of any semiring, and have the shape of the
/// [`labels`](Self::labels) it was compiled with: entry `d` holds the labels of the values of
/// distribution `d`, in the order of the input.
#[derive(Debug, Clone)]
pub struct ArithmeticCircuit<S = LogProbability> {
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
    /// these values extends a model, so the value of the circuit is that of the root times the
    /// $\oplus$ of their labels, for each of them. They are kept out of the nodes, which they would
    /// otherwise give a leaf per value.
    free: Vec<(usize, Vec<usize>)>,
    /// The labels the circuit was compiled with
    labels: Labels<S>,
    /// The value of the circuit for `labels`, computed when the compilation ends
    value: S,
    /// How a bound is rounded: down for the circuit of a lower bound, up for that of an upper
    /// bound, to nearest for an exact circuit
    rounding: Rounding,
}

impl<S: Semiring> Default for ArithmeticCircuit<S> {
    fn default() -> Self {
        Self::new()
    }
}

// --- CONSTRUCTION, BY THE COMPILER ---

impl<S: Semiring> ArithmeticCircuit<S> {
    /// An empty circuit, whose value is $\bar 0$
    pub(crate) fn new() -> Self {
        Self {
            nodes: vec![],
            inputs: vec![],
            leaves: FxHashMap::default(),
            leaf_sums: FxHashMap::default(),
            root: None,
            free: vec![],
            labels: Labels::empty(),
            value: S::zero(),
            rounding: Rounding::Nearest,
        }
    }

    /// Rounds the bounds of the circuit with `rounding`: down for a lower bound, up for an upper
    /// bound
    pub(crate) fn set_rounding(&mut self, rounding: Rounding) {
        self.rounding = rounding;
    }

    /// How the bounds of the circuit are rounded: down for a lower bound, up for an upper bound,
    /// to nearest for an exact circuit
    #[cfg(feature = "python")]
    pub(crate) fn rounding(&self) -> Rounding {
        self.rounding
    }

    /// Records the labels the circuit was compiled with, once it is built, and its value for them
    pub(crate) fn set_labels(&mut self, labels: Labels<S>, value: S) {
        self.labels = labels;
        self.value = value;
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

/// How the operations of an evaluation are rounded
trait Operations<T> {
    fn sum(&self, values: impl Iterator<Item = T>) -> T;
    fn product(&self, values: impl Iterator<Item = T>) -> T;
}

/// The operations of the semiring, to nearest
struct Nearest;

impl<T: Semiring> Operations<T> for Nearest {
    fn sum(&self, values: impl Iterator<Item = T>) -> T {
        T::sum(values)
    }

    fn product(&self, values: impl Iterator<Item = T>) -> T {
        T::product(values)
    }
}

/// The operations of an ordered semiring, rounded as given
struct Directed(Rounding);

impl<T: OrderedSemiring> Operations<T> for Directed {
    fn sum(&self, values: impl Iterator<Item = T>) -> T {
        match self.0 {
            Rounding::Nearest => T::sum(values),
            Rounding::Down => T::sum_down(values),
            Rounding::Up => T::sum_up(values),
        }
    }

    fn product(&self, values: impl Iterator<Item = T>) -> T {
        match self.0 {
            Rounding::Nearest => T::product(values),
            Rounding::Down => T::product_down(values),
            Rounding::Up => T::product_up(values),
        }
    }
}

impl<S: Semiring> ArithmeticCircuit<S> {
    /// The labels the circuit was compiled with, in the order of the input
    pub fn labels(&self) -> &Labels<S> {
        &self.labels
    }

    /// The count of the models for the labels the circuit was compiled with: for a bound circuit,
    /// rounded in its direction, so that it stays a bound
    pub fn value(&self) -> &S {
        &self.value
    }

    /// The number of nodes (leaves, sums and products). The distributions that preprocessing
    /// left in no clause are not nodes: the value is multiplied by the $\oplus$ of their labels.
    pub fn number_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// The count of the models for `labels`, in their semiring, with its operations rounded to
    /// nearest.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `labels` do not have the shape of [`labels`](Self::labels).
    pub fn evaluate<T: Semiring>(&self, labels: &Labels<T>) -> Result<T> {
        self.check(labels)?;
        Ok(self.count_nearest(&leaves_of(labels, Rounding::Nearest)))
    }

    /// The count of the models for `labels`, in their ordered semiring, rounded down for the
    /// circuit of a lower bound and up for that of an upper bound: a bound on the count of the
    /// problem for these labels, despite the rounding.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn evaluate_bound<T: OrderedSemiring>(&self, labels: &Labels<T>) -> Result<T> {
        self.check(labels)?;
        Ok(self.count_bound(&leaves_of(labels, self.rounding)))
    }

    /// The count of the models for `labels`, and the outside value $O_v$ of each value $v$ of
    /// each distribution, with the shape of `labels` ($\bar 0$ for the values not in the circuit),
    /// rounded to nearest: $\lambda_v \otimes O_v$ is the $\oplus$ of the models that choose $v$
    /// (see the module documentation). For probabilities, $O_v$ is the derivative of the count in
    /// $\lambda_v$.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn outside<T: Semiring>(&self, labels: &Labels<T>) -> Result<(T, Vec<Vec<T>>)> {
        self.check(labels)?;
        Ok(self.outside_of(&leaves_of(labels, Rounding::Nearest)))
    }

    /// A model of the circuit of the largest count for `labels`, of a selective semiring: the value
    /// of each distribution, in the order of the input; `None` if the count is $\bar 0$. Of the
    /// best models, the one that takes, at each sum, its first input of the largest count (see the
    /// module documentation). For the circuit of a lower bound, a model whose count is the lower
    /// bound.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn best_model<T: SelectiveSemiring>(
        &self,
        labels: &Labels<T>,
    ) -> Result<Option<Vec<usize>>> {
        self.check(labels)?;
        Ok(self.best_model_of(&leaves_of(labels, Rounding::Nearest)))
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
                "\t// times the sum of the labels of values {values:?} of distribution {distribution}"
            );
        }
        out.push_str("}\n");
        out
    }

    /// Refuses labels that do not have the shape of the compiled ones
    fn check<T: Semiring>(&self, labels: &Labels<T>) -> Result<()> {
        if labels.shape() != self.labels.shape() {
            return Err(Error::invalid_argument(format!(
                "labels: the circuit has distributions of {:?} values, {:?} were given",
                self.labels.shape(),
                labels.shape()
            )));
        }
        Ok(())
    }

    /// The value of every node for the labels `leaves` (one entry per distribution and value),
    /// with the operations `operations`
    fn node_values<T: Clone>(&self, leaves: &[Vec<T>], operations: &impl Operations<T>) -> Vec<T> {
        let mut values: Vec<T> = Vec::with_capacity(self.nodes.len());
        for node in self.nodes.iter() {
            let inputs = node.inputs().map(|i| values[self.inputs[i].0].clone());
            let value = match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => leaves[distribution][value].clone(),
                NodeKind::Sum => operations.sum(inputs),
                NodeKind::Product => operations.product(inputs),
            };
            values.push(value);
        }
        values
    }

    /// The count for the labels `leaves`: the value of the root times the $\oplus$ of the labels
    /// of each free distribution, with the operations `operations`
    fn count<T: Semiring>(&self, leaves: &[Vec<T>], operations: &impl Operations<T>) -> T {
        let Some(root) = self.root else {
            return T::zero();
        };
        let root = self.node_values(leaves, operations)[root.0].clone();
        let free = self
            .free
            .iter()
            .map(|(d, values)| operations.sum(values.iter().map(|v| leaves[*d][*v].clone())));
        operations.product(std::iter::once(root).chain(free))
    }

    /// The count for the labels `leaves`, rounded to nearest
    pub(crate) fn count_nearest<T: Semiring>(&self, leaves: &[Vec<T>]) -> T {
        self.count(leaves, &Nearest)
    }

    /// The count for the labels `leaves`, rounded in the direction of the circuit
    pub(crate) fn count_bound<T: OrderedSemiring>(&self, leaves: &[Vec<T>]) -> T {
        self.count(leaves, &Directed(self.rounding))
    }

    /// The count for the labels `leaves`, and the outside value of each of them, rounded to
    /// nearest (see the module documentation)
    pub(crate) fn outside_of<T: Semiring>(&self, leaves: &[Vec<T>]) -> (T, Vec<Vec<T>>) {
        let mut outside = leaves
            .iter()
            .map(|d| vec![T::zero(); d.len()])
            .collect::<Vec<Vec<T>>>();
        let Some(root) = self.root else {
            return (T::zero(), outside);
        };
        let values = self.node_values(leaves, &Nearest);
        let mut parents = vec![T::zero(); self.nodes.len()];
        parents[root.0] = T::one();
        // The suffix products of the inputs of a product node, reused from node to node
        let mut suffix: Vec<T> = vec![];
        // The nodes come after their inputs, so going down the indexes visits a node after all
        // its parents: its outside value is complete when it is passed on.
        for id in (0..=root.0).rev() {
            let node_outside = std::mem::replace(&mut parents[id], T::zero());
            if node_outside.is_zero() {
                continue;
            }
            let node = &self.nodes[id];
            let inputs = &self.inputs[node.inputs()];
            match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => {
                    let entry = &mut outside[distribution][value];
                    *entry = entry.add(&node_outside);
                }
                NodeKind::Sum => {
                    for input in inputs {
                        parents[input.0] = parents[input.0].add(&node_outside);
                    }
                }
                NodeKind::Product => {
                    // The outside value of input i is that of the node times the product of the
                    // other inputs, prefix[i] * suffix[i + 1]: no division, and inputs of value
                    // 0 need no special case
                    suffix.clear();
                    suffix.resize(inputs.len() + 1, T::one());
                    for i in (0..inputs.len()).rev() {
                        suffix[i] = suffix[i + 1].mul(&values[inputs[i].0]);
                    }
                    let mut prefix = node_outside;
                    for (i, input) in inputs.iter().enumerate() {
                        parents[input.0] = parents[input.0].add(&prefix.mul(&suffix[i + 1]));
                        prefix = prefix.mul(&values[input.0]);
                    }
                }
            }
        }
        // The count is r S_1 ... S_k, with r the value of the root and S_i the sum of the labels
        // of free distribution i: the outside value of a leaf of the nodes is the one above times
        // the product of the S_i, and that of a value of free distribution i is r times the
        // product of the other S_j (prefix and suffix products again)
        let sums = self
            .free
            .iter()
            .map(|(d, values)| T::sum(values.iter().map(|v| leaves[*d][*v].clone())))
            .collect::<Vec<T>>();
        let mut suffix_sums = vec![T::one(); sums.len() + 1];
        for i in (0..sums.len()).rev() {
            suffix_sums[i] = suffix_sums[i + 1].mul(&sums[i]);
        }
        let free_product = suffix_sums[0].clone();
        for o in outside.iter_mut().flatten() {
            *o = o.mul(&free_product);
        }
        let mut prefix = values[root.0].clone();
        for (i, (d, free_values)) in self.free.iter().enumerate() {
            let others = prefix.mul(&suffix_sums[i + 1]);
            for v in free_values {
                outside[*d][*v] = outside[*d][*v].add(&others);
            }
            prefix = prefix.mul(&sums[i]);
        }
        (values[root.0].mul(&free_product), outside)
    }
}

impl<S: Semiring> ArithmeticCircuit<S> {
    /// The best model for the labels `leaves` (see `best_model`)
    fn best_model_of<T: SelectiveSemiring>(&self, leaves: &[Vec<T>]) -> Option<Vec<usize>> {
        let root = self.root?;
        if self.count_nearest(leaves).is_zero() {
            return None;
        }
        const LAW: &str = "the sum of a selective semiring is one of its inputs";
        let values = self.node_values(leaves, &Nearest);
        let mut choice: Vec<Option<usize>> = vec![None; leaves.len()];
        let mut stack = vec![root.0];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            let mut inputs = node.inputs().map(|i| self.inputs[i].0);
            match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => choice[distribution] = Some(value),
                NodeKind::Product => stack.extend(inputs),
                NodeKind::Sum => {
                    let input = inputs.find(|i| values[*i] == values[id]).expect(LAW);
                    stack.push(input);
                }
            }
        }
        // A distribution left in no clause by preprocessing multiplies the count by the sum of
        // its labels: the value whose label is that sum
        for (d, free_values) in self.free.iter() {
            let sum = T::sum(free_values.iter().map(|v| leaves[*d][*v].clone()));
            let value = free_values
                .iter()
                .find(|v| leaves[*d][**v] == sum)
                .expect(LAW);
            choice[*d] = Some(*value);
        }
        Some(
            choice
                .into_iter()
                .map(|c| c.expect("a model of the circuit has a value of every distribution"))
                .collect(),
        )
    }
}

/// The labels of `labels`, rounded with `rounding`, one entry per distribution and value
pub(crate) fn leaves_of<T: Semiring>(labels: &Labels<T>, rounding: Rounding) -> Vec<Vec<T>> {
    labels
        .shape()
        .iter()
        .enumerate()
        .map(|(d, size)| {
            (0..*size)
                .map(|v| labels.rounded(d, v, rounding).clone())
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;
    use crate::preprocess::reduce;
    use crate::search_state::SearchState;
    use crate::semiring::{Boolean, FromWeight, MaxLogProbability};

    fn leaf(distribution: usize, value: usize) -> Leaf {
        Leaf {
            distribution,
            value,
        }
    }

    /// The labels in `T` of `weights`, for distributions of their sizes
    fn labels<T: FromWeight>(weights: &[Vec<f64>]) -> Labels<T> {
        let mut builder = ProblemBuilder::new();
        for w in weights {
            builder.add_distribution(w.len()).unwrap();
        }
        Labels::from_weights(&builder.build(), weights).unwrap()
    }

    /// The weights `small_circuit` is compiled with
    fn weights() -> Vec<Vec<f64>> {
        vec![vec![0.3, 0.7], vec![0.4, 0.6]]
    }

    /// The circuit (d0v0 + d0v1) * d1v0 + d0v0 * (d1v0 + d1v1), whose value is
    /// (a0 + a1) b0 + a0 (b0 + b1) for the labels a of distribution 0 and b of distribution 1,
    /// compiled with the probabilities `weights`, of value 0.7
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
        let labels = labels(&weights());
        let value = circuit.count_nearest(&leaves_of(&labels, Rounding::Nearest));
        circuit.set_labels(labels, value);
        circuit
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    /// The count of the small circuit for the labels a and b, by its formula, in each semiring
    fn small_count(a: &[f64], b: &[f64]) -> (f64, f64) {
        let sum = (a[0] + a[1]) * b[0] + a[0] * (b[0] + b[1]);
        let max = (a[0].max(a[1]) * b[0]).max(a[0] * b[0].max(b[1]));
        (sum, max)
    }

    #[test]
    fn a_leaf_is_named_by_the_input_numbering_and_created_once() {
        // The search stores the values of a distribution by decreasing label: in the reduced
        // problem, the value 1 (weight 0.3) is second, and its leaf is still value 0 of
        // distribution 0.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_existential_variable();
        builder.add_clause(vec![-1, -3]).unwrap();
        let problem = builder.build();
        let labels = labels::<LogProbability>(&[vec![0.3, 0.7]]);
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
        let mut circuit = ArithmeticCircuit::<LogProbability>::new();
        let node = circuit.leaf(&l);
        assert_eq!(node, circuit.leaf(&l.clone()));
        assert_ne!(node, circuit.leaf(&Leaf::of(&problem, VariableIndex(0))));
        assert_eq!(2, circuit.number_nodes());
    }

    #[test]
    fn a_sum_of_leaves_is_built_once_whatever_the_order_of_the_leaves() {
        let mut circuit = ArithmeticCircuit::<LogProbability>::new();
        let sum = circuit.leaf_sum(&[leaf(0, 0), leaf(0, 1)]);
        assert_eq!(sum, circuit.leaf_sum(&[leaf(0, 1), leaf(0, 0)]));
        assert_eq!(3, circuit.number_nodes());
    }

    #[test]
    fn the_circuit_counts_in_the_semiring_of_the_labels() {
        let circuit = small_circuit();
        // (0.3 + 0.7) 0.4 + 0.3 (0.4 + 0.6) = 0.7
        assert!(close(0.7, circuit.value().to_linear()));
        let w = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let (sum, max) = small_count(&w[0], &w[1]);
        // (1 + 2) 3 + 1 (3 + 4) = 16, and max(2 * 3, 1 * 4) = 6
        assert_eq!((16.0, 6.0), (sum, max));
        let probability = circuit.evaluate(&labels::<LogProbability>(&w)).unwrap();
        assert!(close(sum, probability.to_linear()));
        let best = circuit.evaluate(&labels::<MaxLogProbability>(&w)).unwrap();
        assert!(close(max.ln(), best.ln()));
        // A model exists unless a0 and either a1 or b0 are impossible
        for (w, exists) in [
            (vec![vec![1.0, 0.0], vec![0.0, 1.0]], true),
            (vec![vec![0.0, 1.0], vec![0.0, 1.0]], false),
        ] {
            let found = circuit.evaluate(&labels::<Boolean>(&w)).unwrap();
            assert_eq!(Boolean(exists), found);
        }
    }

    #[test]
    fn an_empty_product_is_1_an_empty_sum_is_0_and_an_empty_circuit_is_0() {
        let mut circuit = ArithmeticCircuit::<LogProbability>::new();
        let labels = labels::<LogProbability>(&[vec![0.25]]);
        let leaves = leaves_of(&labels, Rounding::Nearest);
        assert!(circuit.count_nearest(&leaves).is_zero());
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
        assert!(close(0.25, circuit.count_nearest(&leaves).to_linear()));
        let values = circuit.node_values(&leaves, &Nearest);
        assert_eq!(
            (LogProbability::ONE, LogProbability::ZERO),
            (values[product.0], values[sum.0])
        );
    }

    #[test]
    fn the_outside_values_are_the_derivatives_of_the_probability() {
        // f = (a0 + a1) b0 + a0 (b0 + b1): df/da0 = 2 b0 + b1, df/da1 = b0, df/db0 = 2 a0 + a1,
        // df/db1 = a0. With a0 = 0 and b1 = 0, an input of a product is 0.
        let circuit = small_circuit();
        for (a0, a1, b0, b1) in [(0.3, 0.7, 0.4, 0.6), (0.0, 2.0, 3.0, 0.0)] {
            let w = vec![vec![a0, a1], vec![b0, b1]];
            let (value, o) = circuit.outside(&labels::<LogProbability>(&w)).unwrap();
            let o = o
                .iter()
                .map(|d| d.iter().map(|x| x.to_linear()).collect())
                .collect::<Vec<Vec<f64>>>();
            assert!(close(small_count(&w[0], &w[1]).0, value.to_linear()));
            assert!(close(2.0 * b0 + b1, o[0][0]) && close(b0, o[0][1]));
            assert!(close(2.0 * a0 + a1, o[1][0]) && close(a0, o[1][1]));
        }
    }

    #[test]
    fn products_of_different_numbers_of_inputs_get_their_own_outside_values() {
        // f = a0 a1 b0 + a1 b1: df/da0 = a1 b0, df/da1 = a0 b0 + b1, df/db0 = a0 a1,
        // df/db1 = a1. The product of two inputs comes after the one of three, so it is passed
        // on first: the suffix products of the second node are longer than those of the first.
        let mut circuit = ArithmeticCircuit::<LogProbability>::new();
        let [a0, a1, b0, b1] =
            [leaf(0, 0), leaf(0, 1), leaf(1, 0), leaf(1, 1)].map(|l| circuit.leaf(&l));
        let three = circuit.prod_node(3);
        for (i, input) in [a0, a1, b0].into_iter().enumerate() {
            circuit.add_input(three.input_start() + i, input);
        }
        let three = circuit.add_node(three);
        let two = circuit.prod_node(2);
        circuit.add_input(two.input_start(), a1);
        circuit.add_input(two.input_start() + 1, b1);
        let two = circuit.add_node(two);
        let root = circuit.sum_node(2);
        circuit.add_input(root.input_start(), three);
        circuit.add_input(root.input_start() + 1, two);
        let root = circuit.add_node(root);
        circuit.set_root(root);
        let compiled = labels::<LogProbability>(&weights());
        let value = circuit.count_nearest(&leaves_of(&compiled, Rounding::Nearest));
        circuit.set_labels(compiled, value);
        for [a0, a1, b0, b1] in [[0.3, 0.7, 0.4, 0.6], [0.0, 2.0, 3.0, 0.5]] {
            let w = vec![vec![a0, a1], vec![b0, b1]];
            let (value, o) = circuit.outside(&labels::<LogProbability>(&w)).unwrap();
            let o = o
                .iter()
                .map(|d| d.iter().map(|x| x.to_linear()).collect())
                .collect::<Vec<Vec<f64>>>();
            assert!(close(a0 * a1 * b0 + a1 * b1, value.to_linear()));
            assert!(close(a1 * b0, o[0][0]) && close(a0 * b0 + b1, o[0][1]));
            assert!(close(a0 * a1, o[1][0]) && close(a1, o[1][1]));
        }
    }

    #[test]
    fn a_label_times_its_outside_value_is_the_best_model_that_chooses_it() {
        // In the max semiring, lambda_v O_v is the largest term of f that holds v. The terms are
        // a0 b0, a1 b0, a0 b0 and a0 b1.
        let circuit = small_circuit();
        let (a, b) = ([1.0, 2.0], [3.0, 4.0]);
        let w = vec![a.to_vec(), b.to_vec()];
        let (best, o) = circuit.outside(&labels::<MaxLogProbability>(&w)).unwrap();
        assert!(close(small_count(&a, &b).1.ln(), best.ln()));
        let expected = [
            [(a[0] * b[0]).max(a[0] * b[1]), a[1] * b[0]],
            [(a[0] * b[0]).max(a[1] * b[0]), a[0] * b[1]],
        ];
        for d in 0..2 {
            for v in 0..2 {
                let got = (w[d][v].ln() + o[d][v].ln()).exp();
                assert!(close(expected[d][v], got), "{d} {v}: {got}");
            }
        }
        // In the Boolean semiring, lambda_v O_v says whether a model holds the value. Without b1,
        // every value but b1 is in one: a0 b0 and a1 b0.
        let w = vec![vec![1.0, 1.0], vec![1.0, 0.0]];
        let labels = labels::<Boolean>(&w);
        let (exists, o) = circuit.outside(&labels).unwrap();
        assert_eq!(Boolean(true), exists);
        let in_a_model = |d: usize, v: usize| labels.get(d, v).mul(&o[d][v]);
        assert_eq!(
            [Boolean(true), Boolean(true), Boolean(true), Boolean(false)],
            [
                in_a_model(0, 0),
                in_a_model(0, 1),
                in_a_model(1, 0),
                in_a_model(1, 1)
            ]
        );
    }

    #[test]
    fn labels_of_another_shape_are_refused() {
        let circuit = small_circuit();
        for w in [vec![vec![0.5, 0.5]], vec![vec![0.5, 0.5], vec![1.0]]] {
            assert!(matches!(
                circuit.evaluate(&labels::<LogProbability>(&w)),
                Err(Error::InvalidArgument(_))
            ));
            assert!(matches!(
                circuit.outside(&labels::<Boolean>(&w)),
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
    fn a_circuit_rounded_down_or_up_brackets_the_value() {
        // f = 0.7 for the compiled weights
        let mut circuit = small_circuit();
        let labels = labels::<LogProbability>(&weights());
        let nearest = circuit.evaluate_bound(&labels).unwrap().ln();
        circuit.set_rounding(Rounding::Down);
        let down = circuit.evaluate_bound(&labels).unwrap();
        circuit.set_rounding(Rounding::Up);
        let up = circuit.evaluate_bound(&labels).unwrap();
        assert!(down.ln() < nearest && nearest < up.ln() && up.ln() - down.ln() < 1e-14);
        assert!(down.to_linear_down() <= 0.7 && 0.7 <= up.to_linear_up());
    }

    #[test]
    fn values_below_the_smallest_f64_keep_their_logarithm() {
        // With every weight multiplied by 1e-200, f = (a0 + a1) b0 + a0 (b0 + b1) is multiplied by
        // 1e-400: its value underflows to 0, not its logarithm, nor that of its derivatives
        let circuit = small_circuit();
        let small = labels::<LogProbability>(&[vec![0.3e-200, 0.7e-200], vec![0.4e-200, 0.6e-200]]);
        let value = circuit.evaluate(&small).unwrap();
        assert_eq!(0.0, value.to_linear());
        assert!(
            (value.ln() - (0.7f64.ln() - 400.0 * 10f64.ln())).abs() < 1e-9,
            "{value:?}"
        );
        let (same, o) = circuit.outside(&small).unwrap();
        assert!((same.ln() - value.ln()).abs() < 1e-12);
        // df/da1 = b0 = 0.4e-200
        assert!((o[0][1].ln() - 0.4e-200f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn the_best_model_is_the_largest_term_and_ties_go_to_the_first_input() {
        // The terms of f are a0 b0, a1 b0, a0 b0 and a0 b1
        let circuit = small_circuit();
        let best = |w: Vec<Vec<f64>>| {
            circuit
                .best_model(&labels::<MaxLogProbability>(&w))
                .unwrap()
        };
        // 1 * 3, 2 * 3, 1 * 3, 1 * 4: a1 b0
        assert_eq!(Some(vec![1, 0]), best(vec![vec![1.0, 2.0], vec![3.0, 4.0]]));
        // All the terms weigh 1: the first input of the root, then of the sum of a, is a0 b0
        assert_eq!(Some(vec![0, 0]), best(vec![vec![1.0, 1.0], vec![1.0, 1.0]]));
        // Without b0, only a0 b1 is left
        assert_eq!(Some(vec![0, 1]), best(vec![vec![1.0, 2.0], vec![0.0, 4.0]]));
    }

    #[test]
    fn a_boolean_best_model_is_a_model_when_one_exists() {
        let circuit = small_circuit();
        let model = |w: Vec<Vec<f64>>| circuit.best_model(&labels::<Boolean>(&w)).unwrap();
        // Only a0 b1 has every value possible
        assert_eq!(
            Some(vec![0, 1]),
            model(vec![vec![1.0, 0.0], vec![0.0, 1.0]])
        );
        assert_eq!(None, model(vec![vec![0.0, 1.0], vec![0.0, 1.0]]));
        // The empty circuit has no model
        let empty = ArithmeticCircuit::<Boolean>::new();
        assert_eq!(None, empty.best_model_of(&[vec![Boolean(true)]]));
    }

    #[test]
    fn a_distribution_left_in_no_clause_takes_its_best_value() {
        // The small circuit times the sum of the two values of a third distribution c
        let mut circuit = small_circuit();
        circuit.add_free_distribution(&[leaf(2, 0), leaf(2, 1)]);
        let w = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![0.2, 0.5]];
        let leaves = leaves_of(&labels::<MaxLogProbability>(&w), Rounding::Nearest);
        assert_eq!(Some(vec![1, 0, 1]), circuit.best_model_of(&leaves));
        // Its count is the best one: 2 * 3 * 0.5
        assert!(close(3f64.ln(), circuit.count_nearest(&leaves).ln()));
    }
}
