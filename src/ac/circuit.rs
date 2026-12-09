//! The arithmetic circuit, its construction by the compiler and its evaluation. See the
//! [module documentation](super).

use super::node::{Node, NodeKind};
use crate::common::{rational, rational_to_f64};
use crate::error::{Error, Result};
use crate::modelling::index::VariableIndex;
use crate::modelling::problem::Problem;
use malachite::rational::Rational;
use rustc_hash::FxHashMap;
use std::fmt::Write;

/// The index of a node in the circuit
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeIndex(pub(crate) usize);

/// A leaf of the circuit: the value `value` of the distribution `distribution`, both numbered as
/// in the input, and its weight. A leaf names the value independently of any problem, so the
/// leaves taken from the problem before preprocessing and from the reduced one are the same.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Leaf {
    distribution: usize,
    value: usize,
    weight: Rational,
}

impl Leaf {
    /// The leaf of the probabilistic `variable` of `problem`
    pub(crate) fn of(problem: &Problem, variable: VariableIndex) -> Self {
        let distribution = problem[variable].distribution().unwrap();
        Self {
            distribution: problem[distribution].old_index(),
            value: problem[variable].index_in_distribution().unwrap(),
            weight: rational(problem[variable].weight().unwrap()),
        }
    }
}

/// An arithmetic circuit compiled from a problem. See the [module documentation](super).
///
/// The weights given to [`evaluate`](Self::evaluate), [`gradient`](Self::gradient) and
/// [`marginals`](Self::marginals) have the shape of [`weights`](Self::weights): entry `d` holds
/// the weights of the values of distribution `d`, in the order of the input, as
/// [`Problem::weights`] returns them.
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
    /// The weights of the problem the circuit was compiled from
    weights: Vec<Vec<f64>>,
    /// For each node, whether it is the sum of all the values of a distribution (1 for weights
    /// that sum to 1)
    full_sums: Vec<bool>,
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
            weights: vec![],
            full_sums: vec![],
        }
    }

    /// Records the weights of the problem the circuit was compiled from, once it is built, and
    /// which of its sums are the sum of all the values of a distribution
    pub(crate) fn set_weights(&mut self, weights: Vec<Vec<f64>>) {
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
                && leaves.len() == weights[*d].len()
            {
                self.full_sums[sum.0] = true;
            }
        }
        self.weights = weights;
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

impl ArithmeticCircuit {
    /// The weights of the problem the circuit was compiled from, in the order of the input
    pub fn weights(&self) -> &[Vec<f64>] {
        &self.weights
    }

    /// The number of nodes (leaves, sums and products). The distributions that preprocessing
    /// left in no clause are not nodes: the value is multiplied by the sum of their weights.
    pub fn number_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// The weighted count of the models for the weights the circuit was compiled with
    pub fn value(&self) -> f64 {
        rational_to_f64(&self.evaluate_rational(&to_rationals(&self.weights)))
    }

    /// The weighted count of the models for `weights`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `weights` does not have the shape of
    /// [`weights`](Self::weights), or holds a negative or non-finite weight.
    pub fn evaluate(&self, weights: &[Vec<f64>]) -> Result<f64> {
        self.check(weights)?;
        Ok(rational_to_f64(
            &self.evaluate_rational(&to_rationals(weights)),
        ))
    }

    /// The weighted count of the models for `weights`, and its derivative with respect to each
    /// weight, with the shape of `weights` (0 for the values not in the circuit).
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    pub fn gradient(&self, weights: &[Vec<f64>]) -> Result<(f64, Vec<Vec<f64>>)> {
        self.check(weights)?;
        let (value, gradient) = self.gradient_rational(&to_rationals(weights), false);
        Ok((rational_to_f64(&value), to_floats(&gradient)))
    }

    /// The probability of each value given that the formula holds, for `weights`: the weight of
    /// the models that choose it divided by the weight of all the models.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate), and [`Error::InvalidArgument`] if the formula has no model
    /// of positive weight for `weights`.
    pub fn marginals(&self, weights: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        self.check(weights)?;
        let rationals = to_rationals(weights);
        let (value, gradient) = self.gradient_rational(&rationals, false);
        if value == 0 {
            return Err(Error::invalid_argument(
                "weights: the formula has no model of positive weight, so no marginal",
            ));
        }
        let marginals = gradient
            .iter()
            .zip(rationals.iter())
            .map(|(g, w)| {
                g.iter()
                    .zip(w.iter())
                    .map(|(g, w)| rational_to_f64(&(g * w / &value)))
                    .collect()
            })
            .collect();
        Ok(marginals)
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
        let shape = |w: &[Vec<f64>]| w.iter().map(|d| d.len()).collect::<Vec<_>>();
        if shape(weights) != shape(&self.weights) {
            return Err(Error::invalid_argument(format!(
                "weights: the circuit has distributions of {:?} values, {:?} were given",
                shape(&self.weights),
                shape(weights)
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

    /// The value of every node for the weights `leaves` (one entry per distribution and value)
    fn node_values(&self, leaves: &[Vec<Rational>]) -> Vec<Rational> {
        let mut values: Vec<Rational> = Vec::with_capacity(self.nodes.len());
        for node in self.nodes.iter() {
            let value = match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => leaves[distribution][value].clone(),
                NodeKind::Sum => {
                    let mut sum = rational(0.0);
                    for i in node.inputs() {
                        sum += &values[self.inputs[i].0];
                    }
                    sum
                }
                NodeKind::Product => {
                    let mut product = rational(1.0);
                    for i in node.inputs() {
                        product *= &values[self.inputs[i].0];
                    }
                    product
                }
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
    fn free_sums(&self, leaves: &[Vec<Rational>]) -> Vec<Rational> {
        self.free
            .iter()
            .map(|(d, values)| {
                values
                    .iter()
                    .fold(rational(0.0), |acc, v| acc + &leaves[*d][*v])
            })
            .collect()
    }

    /// The value of the circuit for the weights `leaves`, exactly
    pub(crate) fn evaluate_rational(&self, leaves: &[Vec<Rational>]) -> Rational {
        let root = match self.root {
            Some(root) => self.node_values(leaves)[root.0].clone(),
            None => return rational(0.0),
        };
        self.free_sums(leaves)
            .iter()
            .fold(root, |acc, sum| acc * sum)
    }

    /// The value of the circuit for the weights `leaves`, and its derivative with respect to each
    /// of them, exactly (see the module documentation).
    ///
    /// With `normalised`, the weights of each distribution sum to 1 and the derivatives that go
    /// through a sum of all the values of a distribution are left out. That sum is 1 whatever the
    /// weights that sum to 1, so moving them along such weights does not change it: through a
    /// softmax $p_v = e^{\theta_v} / \sum_u e^{\theta_u}$, the leaves of the sum contribute
    /// $\sum_v \frac{\partial p_v}{\partial \theta_k} = \sum_v p_v (\delta_{vk} - p_k) = p_k -
    /// p_k \sum_v p_v = 0$ to the derivative in $\theta_k$. The learning uses it, and saves the
    /// propagation through these sums.
    pub(crate) fn gradient_rational(
        &self,
        leaves: &[Vec<Rational>],
        normalised: bool,
    ) -> (Rational, Vec<Vec<Rational>>) {
        let mut gradient = leaves
            .iter()
            .map(|d| vec![rational(0.0); d.len()])
            .collect::<Vec<Vec<Rational>>>();
        let Some(root) = self.root else {
            return (rational(0.0), gradient);
        };
        // The value is r * S_1 * ... * S_k, with r that of the root and S_i the sum of the
        // weights of free distribution i: its derivative is that of r times the product of the
        // S_i for a leaf of the nodes, and r times the product of the other S_j for a value of
        // free distribution i (prefix and suffix products again).
        let sums = self.free_sums(leaves);
        let mut suffix_sums = vec![rational(1.0); sums.len() + 1];
        for i in (0..sums.len()).rev() {
            suffix_sums[i] = &suffix_sums[i + 1] * &sums[i];
        }
        let free_product = suffix_sums[0].clone();
        let values = self.node_values(leaves);
        let mut derivatives = vec![rational(0.0); self.nodes.len()];
        derivatives[root.0] = rational(1.0);
        // The nodes come after their inputs, so going down the indexes visits a node after all
        // its parents: its derivative is complete when it is passed on.
        for id in (0..=root.0).rev() {
            if derivatives[id] == 0 || (normalised && self.is_full_sum(id)) {
                continue;
            }
            let node = &self.nodes[id];
            let inputs = node
                .inputs()
                .map(|i| self.inputs[i].0)
                .collect::<Vec<usize>>();
            // The inputs come before the node: `below` holds them, `above[0]` is the node
            let (below, above) = derivatives.split_at_mut(id);
            let derivative = &above[0];
            match node.kind() {
                NodeKind::Leaf {
                    distribution,
                    value,
                } => gradient[distribution][value] += derivative,
                NodeKind::Sum => {
                    for input in inputs {
                        below[input] += derivative;
                    }
                }
                NodeKind::Product => {
                    let zeros = inputs.iter().filter(|i| values[**i] == 0).count();
                    if zeros == 0 {
                        // The product of the other inputs is the value of the node divided by
                        // that of the input
                        let factor = derivative * &values[id];
                        for input in inputs.iter() {
                            if !(normalised && self.is_full_sum(*input)) {
                                below[*input] += &factor / &values[*input];
                            }
                        }
                    } else if zeros == 1 {
                        // Only the input of value 0 has a product of the others that is not 0
                        let zero = *inputs.iter().find(|i| values[**i] == 0).unwrap();
                        let others = inputs
                            .iter()
                            .filter(|i| **i != zero)
                            .fold(rational(1.0), |acc, i| acc * &values[*i]);
                        below[zero] += derivative * others;
                    }
                    // With two inputs of value 0 or more, every product of the others is 0
                }
            }
        }
        for values in gradient.iter_mut() {
            for g in values.iter_mut() {
                *g *= &free_product;
            }
        }
        let mut prefix = rational(1.0);
        for (i, (d, free_values)) in self.free.iter().enumerate() {
            let others = &values[root.0] * &prefix * &suffix_sums[i + 1];
            for v in free_values {
                gradient[*d][*v] += &others;
            }
            prefix *= &sums[i];
        }
        (&values[root.0] * &free_product, gradient)
    }
}

fn to_rationals(weights: &[Vec<f64>]) -> Vec<Vec<Rational>> {
    weights
        .iter()
        .map(|d| d.iter().map(|w| rational(*w)).collect())
        .collect()
}

fn to_floats(values: &[Vec<Rational>]) -> Vec<Vec<f64>> {
    values
        .iter()
        .map(|d| d.iter().map(rational_to_f64).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;

    fn leaf(distribution: usize, value: usize) -> Leaf {
        Leaf {
            distribution,
            value,
            weight: rational(1.0),
        }
    }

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
        circuit.set_weights(vec![vec![0.3, 0.7], vec![0.4, 0.6]]);
        circuit
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn a_leaf_is_named_by_the_input_numbering_and_created_once() {
        // The weights are given by increasing weight, so the problem stores the value 1 (weight
        // 0.3) second: its leaf is still value 0 of distribution 0.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.3, 0.7]).unwrap();
        builder.add_clause(vec![-1]).unwrap();
        let problem = builder.build();
        let l = Leaf::of(&problem, VariableIndex(1));
        assert_eq!(
            Leaf {
                distribution: 0,
                value: 0,
                weight: rational(0.3),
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
        circuit.set_weights(vec![vec![0.25]]);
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
        let values = circuit.node_values(&to_rationals(&[vec![0.25]]));
        assert_eq!(
            (rational(1.0), rational(0.0)),
            (values[product.0].clone(), values[sum.0].clone())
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
        let m = circuit.marginals(circuit.weights()).unwrap();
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
        let weights = to_rationals(&[vec![0.25, 0.75], vec![0.5, 0.5]]);
        let (value, all) = circuit.gradient_rational(&weights, false);
        let (same, skipped) = circuit.gradient_rational(&weights, true);
        assert_eq!(value, same);
        for d in 0..2 {
            for k in 0..2 {
                let through_softmax = |g: &[Vec<Rational>]| {
                    (0..2).fold(rational(0.0), |acc, v| {
                        let delta = if v == k { rational(1.0) } else { rational(0.0) };
                        acc + &g[d][v] * &weights[d][v] * (delta - &weights[d][k])
                    })
                };
                assert_eq!(through_softmax(&all), through_softmax(&skipped));
            }
        }
    }
}
