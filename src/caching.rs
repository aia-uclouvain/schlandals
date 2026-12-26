use crate::common::Caching;
use crate::modelling::index::{ClauseIndex, VariableIndex};
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;
use std::hash::Hash;

/// Separates the parts of the representation of a key: no index of a variable or a clause takes
/// this value (see `CachingScheme::init`)
const SEPARATOR: u32 = u32::MAX;

pub(crate) struct CachingScheme<S> {
    strategy: Box<dyn CachingStrategy<S> + Sync + Send>,
}

impl<S: OrderedSemiring> CachingScheme<S> {
    pub(crate) fn new(caching: Caching) -> Self {
        let strategy: Box<dyn CachingStrategy<S> + Sync + Send> = match caching {
            Caching::Hybrid => Box::<Hybrid>::default(),
            Caching::OmitBinary => Box::<OmitBinary>::default(),
            Caching::OmitImplicit => Box::<OmitImplicit>::default(),
        };
        Self { strategy }
    }

    /// The key of a sub-problem: `clauses` and `variables` are its clauses and unfixed variables,
    /// given to the strategy, and `removed` the values set to false of its distributions. These
    /// decide the mass of the sub-problem but may be in none of its clauses, so they are always in
    /// the key, after the strategy's representation. `rewritten` are its clauses written out with
    /// the labels of the classes of equivalent existential variables, when this changes one (see
    /// `crate::components`).
    // Too many arguments: the parts of a key, as `explore_component` has them
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_key(
        &self,
        problem: &Problem,
        clauses: &[ClauseIndex],
        variables: &[VariableIndex],
        removed: &[VariableIndex],
        rewritten: Option<&[u32]>,
        hash: u64,
        state: &SearchState<S>,
    ) -> CacheKey {
        let mut repr = self
            .strategy
            .get_representation(problem, clauses, variables, state);
        // With rewritten clauses (see `crate::components`), four runs: the removed values, even
        // if there are none, then the rewritten clauses
        if !removed.is_empty() || rewritten.is_some() {
            repr.push(SEPARATOR);
            repr.extend(removed.iter().map(|v| v.0 as u32));
        }
        if let Some(rewritten) = rewritten {
            repr.push(SEPARATOR);
            repr.extend_from_slice(rewritten);
        }
        CacheKey {
            hash,
            repr: encode(&repr),
        }
    }

    /// Prepares the strategy for a problem of `number_clauses` clauses and `number_vars`
    /// variables, whose indexes must hold in the 32 bits of a representation
    pub(crate) fn init(&mut self, number_clauses: usize, number_vars: usize) {
        assert!(
            number_clauses < SEPARATOR as usize && number_vars < SEPARATOR as usize,
            "the cache keys hold the indexes of the clauses and variables on 32 bits"
        );
        self.strategy.init(number_clauses, number_vars);
    }
}

/// A key of the cache. It is composed of
///     1. A hash representing the sub-problem being solved
///     2. Therepresentation of the sub-problem being solved computed by the caching strategy
///
/// We adopt this two-level representation for the cache key for efficiency reason. The hash is computed during
/// the detection of the components and is a XOR of random bit string. This is efficient but do not ensure that
/// two different sub-problems have different hash.
/// Hence, we also provide an unique representation of the sub-problem, using 32 bits words (the indexes of
/// its variables and clauses), in case of hash collision.
#[derive(Default, Clone)]
pub(crate) struct CacheKey {
    hash: u64,
    /// The representation, encoded by `encode`
    repr: Box<[u8]>,
}

impl CacheKey {
    /// The bytes of the heap memory behind the key: its representation
    pub(crate) fn heap_bytes(&self) -> usize {
        self.repr.len()
    }

    /// A key of the given representation, for the tests
    #[cfg(test)]
    pub(crate) fn of(repr: Vec<u32>) -> Self {
        Self {
            hash: 0,
            repr: encode(&repr),
        }
    }

    /// The representation, decoded
    #[cfg(test)]
    pub(crate) fn representation(&self) -> Vec<u32> {
        decode(&self.repr)
    }
}

/// The representation of a key in few bytes. It is made of sorted runs of indexes (the variables,
/// the clauses, the removed values) separated by `SEPARATOR`. Each run is written as its length,
/// then its first index and the difference of each index with the one before, each number in
/// LEB128 (7 bits per byte, the high bit telling that more bytes follow). The indexes of a run
/// are sorted and close, so most differences take one byte where an index took four; the
/// encoding is the same for the same representation, and different for different ones, so keys
/// are compared on it. (A difference is computed modulo 2^32, so an unsorted run is still
/// encoded faithfully, in more bytes.)
pub(crate) fn encode(repr: &[u32]) -> Box<[u8]> {
    fn push(out: &mut Vec<u8>, mut x: u32) {
        while x >= 0x80 {
            out.push((x as u8) | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
    }
    let mut out = Vec::with_capacity(repr.len() + 4);
    for run in repr.split(|&x| x == SEPARATOR) {
        push(&mut out, run.len() as u32);
        let mut previous = 0u32;
        for &x in run {
            push(&mut out, x.wrapping_sub(previous));
            previous = x;
        }
    }
    out.into_boxed_slice()
}

/// The representation of an encoded key (see `encode`)
#[cfg(test)]
pub(crate) fn decode(bytes: &[u8]) -> Vec<u32> {
    let mut numbers = vec![];
    let (mut x, mut shift) = (0u32, 0);
    for &b in bytes {
        x |= ((b & 0x7f) as u32) << shift;
        if b & 0x80 == 0 {
            numbers.push(x);
            (x, shift) = (0, 0);
        } else {
            shift += 7;
        }
    }
    let mut repr = vec![];
    let mut i = 0;
    while i < numbers.len() {
        if i > 0 {
            repr.push(SEPARATOR);
        }
        let length = numbers[i] as usize;
        let mut previous = 0u32;
        for &d in &numbers[i + 1..i + 1 + length] {
            previous = previous.wrapping_add(d);
            repr.push(previous);
        }
        i += 1 + length;
    }
    repr
}

impl Hash for CacheKey {
    /// The hash computed with the components (a XOR of random bit strings of its clauses and
    /// variables): hashing the representation again would cost a pass over it
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.repr == other.repr
    }
}

impl Eq for CacheKey {}

pub(crate) trait CachingStrategy<S: OrderedSemiring> {
    fn get_representation(
        &self,
        problem: &Problem,
        clauses: &[ClauseIndex],
        variables: &[VariableIndex],
        state: &SearchState<S>,
    ) -> Vec<u32>;
    fn init(&mut self, number_clauses: usize, number_vars: usize);
}

/// The representation of a sub-problem from its variables and the clauses kept by a strategy:
/// their indexes, separated by `SEPARATOR`
fn representation(
    variables: &[VariableIndex],
    clauses: impl Iterator<Item = ClauseIndex>,
) -> Vec<u32> {
    let most_clauses = clauses.size_hint().1.unwrap_or(0);
    let mut repr = Vec::with_capacity(variables.len() + 1 + most_clauses);
    repr.extend(variables.iter().map(|v| v.0 as u32));
    repr.push(SEPARATOR);
    repr.extend(clauses.map(|c| c.0 as u32));
    repr
}

#[derive(Default)]
pub(crate) struct Hybrid {}

impl<S: OrderedSemiring> CachingStrategy<S> for Hybrid {
    fn get_representation(
        &self,
        _problem: &Problem,
        clauses: &[ClauseIndex],
        variables: &[VariableIndex],
        _state: &SearchState<S>,
    ) -> Vec<u32> {
        representation(variables, clauses.iter().copied())
    }

    fn init(&mut self, _number_clauses: usize, _number_vars: usize) {}
}

#[derive(Default)]
pub(crate) struct OmitBinary {}

impl<S: OrderedSemiring> CachingStrategy<S> for OmitBinary {
    fn get_representation(
        &self,
        problem: &Problem,
        clauses: &[ClauseIndex],
        variables: &[VariableIndex],
        _state: &SearchState<S>,
    ) -> Vec<u32> {
        let kept = clauses.iter().copied().filter(|c| !problem[*c].is_binary());
        representation(variables, kept)
    }

    fn init(&mut self, _number_clauses: usize, _number_vars: usize) {}
}

#[derive(Default)]
pub(crate) struct OmitImplicit {}

impl<S: OrderedSemiring> CachingStrategy<S> for OmitImplicit {
    fn get_representation(
        &self,
        problem: &Problem,
        clauses: &[ClauseIndex],
        variables: &[VariableIndex],
        state: &SearchState<S>,
    ) -> Vec<u32> {
        let kept = clauses
            .iter()
            .copied()
            .filter(|c| !problem[*c].is_binary() && state.is_modified(*c));
        representation(variables, kept)
    }

    fn init(&mut self, _number_clauses: usize, _number_vars: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelling::problem::examples::{two_paths, two_paths_labels};

    #[test]
    fn a_key_lists_the_variables_the_kept_clauses_and_the_removed_values() {
        // `two_paths`: C0 = 5 <- 1 and C3 = not 6 have fewer than three literals, C1 = 6 <- 5, 3
        // and C2 = 5 <- 2, 4 have three
        let problem = two_paths();
        let state = SearchState::new(&problem, &two_paths_labels());
        let clauses = [ClauseIndex(0), ClauseIndex(1), ClauseIndex(2)];
        let variables = [VariableIndex(0), VariableIndex(4)];
        let removed = [VariableIndex(1)];
        let key = |caching| {
            let mut scheme = CachingScheme::<crate::semiring::LogProbability>::new(caching);
            scheme.init(problem.number_clauses(), problem.number_variables());
            scheme.get_key(&problem, &clauses, &variables, &removed, None, 7, &state)
        };
        let hybrid = key(Caching::Hybrid);
        assert_eq!(
            vec![0, 4, SEPARATOR, 0, 1, 2, SEPARATOR, 1],
            hybrid.representation()
        );
        // Encoded: (2: 0, +4), (3: 0, +1, +1), (1: 1), one byte each
        assert_eq!(&[2, 0, 4, 3, 0, 1, 1, 1, 1][..], &hybrid.repr[..]);
        assert_eq!(9, hybrid.heap_bytes());
        assert_eq!(7, hybrid.hash);
        // C0 is binary
        let binary = key(Caching::OmitBinary);
        assert_eq!(
            vec![0, 4, SEPARATOR, 1, 2, SEPARATOR, 1],
            binary.representation()
        );
        // No clause is modified yet
        let implicit = key(Caching::OmitImplicit);
        assert_eq!(
            vec![0, 4, SEPARATOR, SEPARATOR, 1],
            implicit.representation()
        );
    }

    #[test]
    fn keys_are_encoded_faithfully_and_compactly() {
        let cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![SEPARATOR],
            vec![5],
            vec![0, 127, 128, 16_384, SEPARATOR, 3, 4, 5, SEPARATOR],
            vec![SEPARATOR - 1, 0, SEPARATOR, 1_000_000, 1_000_001],
            (0..1000).collect(),
        ];
        for repr in &cases {
            assert_eq!(repr, &decode(&encode(repr)), "{repr:?}");
        }
        // Different representations, different encodings
        let encoded: Vec<Box<[u8]>> = cases.iter().map(|r| encode(r)).collect();
        for i in 0..encoded.len() {
            for j in 0..i {
                assert_ne!(encoded[i], encoded[j], "{:?} {:?}", cases[i], cases[j]);
            }
        }
        // 1000 consecutive indexes: their length (2 bytes) and one byte each
        assert_eq!(1002, encode(&cases[5]).len());
    }

    #[test]
    #[should_panic(expected = "32 bits")]
    fn indexes_beyond_32_bits_are_refused() {
        let mut scheme = CachingScheme::<crate::semiring::LogProbability>::new(Caching::Hybrid);
        scheme.init(u32::MAX as usize, 1);
    }
}
