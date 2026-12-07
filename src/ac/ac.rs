//! This module provide an implementation of an arithmetic circuit (AC) whose input are distributions.
//! As traditional AC, internal nodes are either sum or product node. The circuit is evaluated
//! bottom-up.
//! Leaves can either be inputs from a distribution, or approximate probabilities if the circuit is
//! partially compiled.
//! The circuit is constructed by a compiler, that follows the same structure of the search solver
//! but storing its trace.
//! Since the construction is done in two phases (first the circuit is constructed, then its
//! structure optimized), some information is first stored in the nodes and then transfered into
//! the vectors of the circuit.
//! Since, for now, the compilation is done using the same structure as the search, compilation
//! should only be used for learning parameters. For one shot evaluation, the search solver should
//! be used.

use crate::common::*;
use rustc_hash::FxHashMap;

use crate::common::Solution;
use crate::modelling::index::VariableIndex;
use crate::modelling::problem::Problem;

use super::node::*;
use malachite::rational::Rational;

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
            weight: problem[variable].weight().unwrap(),
        }
    }
}

/// Structure representing the arithmetic circuit.
pub(crate) struct Dac {
    /// Internal nodes of the circuit
    nodes: Vec<Node>,
    /// Each node has a reference (two usizes) to a slice of this vector to store the index of
    /// their inputs in the circuit
    inputs: Vec<NodeIndex>,
    /// Mapping between the (distribution, value) and the node index for distribution nodes
    distribution_mapping: FxHashMap<(usize, usize), NodeIndex>,
    /// Root of the circuit
    root: Option<NodeIndex>,
    /// Index of the first node that is not an input
    start_computational_nodes: usize,
}

impl Dac {
    /// Creates a new empty DAC. An input node is created for each distribution in the problem.
    pub(crate) fn new() -> Self {
        Self {
            nodes: vec![],
            inputs: vec![],
            distribution_mapping: FxHashMap::default(),
            root: None,
            start_computational_nodes: 0,
        }
    }

    /// Returns the number of nodes in the circuit
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds a prod node to the circuit. Returns its index.
    pub(crate) fn prod_node(&mut self, number_children: usize) -> Node {
        let mut node = Node::product();
        node.set_input_start(self.inputs.len());
        node.set_number_inputs(number_children);
        for _ in 0..number_children {
            self.inputs.push(NodeIndex(0));
        }
        node
    }

    /// Adds a sum node to the circuit. Returns its index.
    pub(crate) fn sum_node(&mut self, number_children: usize) -> Node {
        let mut node = Node::sum();
        node.set_input_start(self.inputs.len());
        node.set_number_inputs(number_children);
        for _ in 0..number_children {
            self.inputs.push(NodeIndex(0));
        }
        node
    }

    pub(crate) fn add_node(&mut self, node: Node) -> NodeIndex {
        let id = NodeIndex(self.nodes.len());
        self.nodes.push(node);
        id
    }

    pub(crate) fn add_input(&mut self, index: usize, node: NodeIndex) {
        self.inputs[index] = node;
    }

    /// Sets the root of the circuit
    pub(crate) fn set_root(&mut self, root: NodeIndex) {
        self.root = Some(root);
    }

    /// Returns the number of computational nodes in the circuit
    pub(crate) fn number_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the node at the given index in the input vector
    pub(crate) fn input_at(&self, index: usize) -> NodeIndex {
        self.inputs[index]
    }

    /// The node of the leaf, created the first time it is asked for
    pub(crate) fn leaf(&mut self, leaf: &Leaf) -> NodeIndex {
        let key = (leaf.distribution, leaf.value);
        if let Some(x) = self.distribution_mapping.get(&key) {
            *x
        } else {
            self.nodes.push(Node::distribution(
                leaf.distribution,
                leaf.value,
                leaf.weight.clone(),
            ));
            self.distribution_mapping
                .insert(key, NodeIndex(self.nodes.len() - 1));
            NodeIndex(self.nodes.len() - 1)
        }
    }
}

// --- CIRCUIT EVALUATION ---

impl Dac {
    /// Returns the probability of the circuit. If the circuit has not been evaluated,
    /// 1.0 is returned if the root is a multiplication node, and 0.0 if the root is a
    /// sum node
    pub(crate) fn circuit_probability(&self) -> Rational {
        if self.is_empty() {
            rational(0.0)
        } else {
            self.nodes.last().unwrap().value().clone()
        }
    }

    pub(crate) fn solution(&self) -> Solution {
        let p = if !self.is_empty() {
            self.nodes.last().unwrap().value().clone()
        } else {
            rational(0.0)
        };
        Solution::new(rational(p.clone()), rational(p))
    }

    /// Updates the values of the distributions to the given values
    pub(crate) fn reset_distributions(&mut self, distributions: &[Vec<Rational>]) {
        for node in (0..self.nodes.len()).map(NodeIndex) {
            if let NodeType::Distribution { d, v } = self[node].get_type() {
                self[node].set_value(distributions[d][v].clone());
            } else {
                break;
            }
        }
    }

    /// Resets the path value of each node
    pub(crate) fn zero_paths(&mut self) {
        if self.is_empty() {
            return;
        }
        for node in (0..self.nodes.len() - 1).map(NodeIndex) {
            self[node].set_path_value(rational(0.0));
        }
        self.nodes.last_mut().unwrap().set_path_value(rational(1.0));
    }

    /// Evaluates the circuits, layer by layer (starting from the input distribution, then layer 0)
    pub(crate) fn evaluate(&mut self) -> Rational {
        if self.is_empty() {
            return rational(0.0);
        }
        for node in (self.start_computational_nodes..self.nodes.len()).map(NodeIndex) {
            let start = self.nodes[node.0].input_start();
            let end = start + self.nodes[node.0].number_inputs();
            if self[node].is_product() {
                let value = if start != end {
                    let mut v = rational(1.0);
                    for idx in start..end {
                        let child = self.inputs[idx];
                        v *= self[child].value();
                    }
                    v
                } else {
                    rational(0.0)
                };
                self[node].set_value(value);
            } else if self[node].is_sum() {
                let value = if start != end {
                    let mut v = rational(0.0);
                    for idx in start..end {
                        let child = self.inputs[idx];
                        v += self[child].value();
                    }
                    v
                } else {
                    rational(1.0)
                };
                self[node].set_value(value);
            }
        }
        // Last node is the root since it has the higher layer
        self.nodes.last().unwrap().value().clone()
    }
}

// --- ITERATOR ---

impl Dac {
    pub(crate) fn iter_rev(&self) -> impl Iterator<Item = NodeIndex> + use<> {
        (0..self.nodes.len()).rev().map(NodeIndex)
    }
}

// --- Indexing the circuit ---

impl std::ops::Index<NodeIndex> for Dac {
    type Output = Node;

    fn index(&self, index: NodeIndex) -> &Self::Output {
        &self.nodes[index.0]
    }
}

impl std::ops::IndexMut<NodeIndex> for Dac {
    fn index_mut(&mut self, index: NodeIndex) -> &mut Self::Output {
        &mut self.nodes[index.0]
    }
}

impl Default for Dac {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;

    #[test]
    fn a_leaf_is_named_by_the_input_numbering_and_created_once() {
        // The weights are given by increasing weight, so the problem stores the value 1 (weight
        // 0.3) second: its leaf is still value 0 of distribution 0.
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(vec![0.3, 0.7]).unwrap();
        builder.add_clause(vec![-1]).unwrap();
        let problem = builder.build();
        let leaf = Leaf::of(&problem, VariableIndex(1));
        assert_eq!(
            Leaf {
                distribution: 0,
                value: 0,
                weight: rational(0.3),
            },
            leaf
        );
        let mut dac = Dac::new();
        let node = dac.leaf(&leaf);
        assert_eq!(node, dac.leaf(&leaf.clone()));
        assert_ne!(node, dac.leaf(&Leaf::of(&problem, VariableIndex(0))));
        assert_eq!(2, dac.number_nodes());
    }
}
