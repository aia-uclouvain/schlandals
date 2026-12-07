//! A node of an arithmetic circuit: a leaf, a sum or a product.

/// What a node computes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeKind {
    /// The product of the inputs (1 without input)
    Product,
    /// The sum of the inputs (0 without input)
    Sum,
    /// The weight of value `value` of distribution `distribution`, both numbered as in the input
    Leaf { distribution: usize, value: usize },
}

/// A node of the circuit. The inputs of a node are the slice `input_start..input_start +
/// number_inputs` of the circuit's vector of inputs.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    kind: NodeKind,
    input_start: usize,
    number_inputs: usize,
}

impl Node {
    /// A node of the given kind, with `number_inputs` inputs from `input_start`
    pub(crate) fn new(kind: NodeKind, input_start: usize, number_inputs: usize) -> Self {
        Self {
            kind,
            input_start,
            number_inputs,
        }
    }

    pub(crate) fn kind(&self) -> NodeKind {
        self.kind
    }

    /// The first input in the circuit's vector of inputs
    pub(crate) fn input_start(&self) -> usize {
        self.input_start
    }

    /// The positions of the inputs in the circuit's vector of inputs
    pub(crate) fn inputs(&self) -> std::ops::Range<usize> {
        self.input_start..self.input_start + self.number_inputs
    }
}
