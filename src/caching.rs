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
    /// the key, after the strategy's representation.
    pub(crate) fn get_key(
        &self,
        problem: &Problem,
        clauses: &[ClauseIndex],
        variables: &[VariableIndex],
        removed: &[VariableIndex],
        hash: u64,
        state: &SearchState<S>,
    ) -> CacheKey {
        let mut repr = self
            .strategy
            .get_representation(problem, clauses, variables, state);
        if !removed.is_empty() {
            repr.push(SEPARATOR);
            repr.extend(removed.iter().map(|v| v.0 as u32));
        }
        // The key is kept in the cache: no spare capacity
        repr.shrink_to_fit();
        CacheKey { hash, repr }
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
    repr: Vec<u32>,
}

impl CacheKey {
    /// The bytes of the heap memory behind the key: its representation
    pub(crate) fn heap_bytes(&self) -> usize {
        self.repr.capacity() * std::mem::size_of::<u32>()
    }

    /// A key of the given representation, for the tests
    #[cfg(test)]
    pub(crate) fn of(repr: Vec<u32>) -> Self {
        Self { hash: 0, repr }
    }
}

impl Hash for CacheKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.repr.hash(state);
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
            scheme.get_key(&problem, &clauses, &variables, &removed, 7, &state)
        };
        let hybrid = key(Caching::Hybrid);
        assert_eq!(vec![0, 4, SEPARATOR, 0, 1, 2, SEPARATOR, 1], hybrid.repr);
        // Kept in the cache without spare room
        assert_eq!(hybrid.repr.len(), hybrid.repr.capacity());
        assert_eq!(7, hybrid.hash);
        // C0 is binary
        let binary = key(Caching::OmitBinary);
        assert_eq!(vec![0, 4, SEPARATOR, 1, 2, SEPARATOR, 1], binary.repr);
        // No clause is modified yet
        let implicit = key(Caching::OmitImplicit);
        assert_eq!(vec![0, 4, SEPARATOR, SEPARATOR, 1], implicit.repr);
    }

    #[test]
    #[should_panic(expected = "32 bits")]
    fn indexes_beyond_32_bits_are_refused() {
        let mut scheme = CachingScheme::<crate::semiring::LogProbability>::new(Caching::Hybrid);
        scheme.init(u32::MAX as usize, 1);
    }
}
