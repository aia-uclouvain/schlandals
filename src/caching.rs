use crate::common::Caching;
use crate::modelling::index::{ClauseIndex, VariableIndex};
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;
use std::hash::Hash;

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
            repr.push(usize::MAX);
            repr.extend(removed.iter().map(|v| v.0));
        }
        CacheKey { hash, repr }
    }

    pub(crate) fn init(&mut self, number_clauses: usize, number_vars: usize) {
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
/// Hence, we also provide an unique representation of the sub-problem, using 64 bits words, in case of hash collision.
#[derive(Default, Clone)]
pub(crate) struct CacheKey {
    hash: u64,
    repr: Vec<usize>,
}

impl CacheKey {}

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
    ) -> Vec<usize>;
    fn init(&mut self, number_clauses: usize, number_vars: usize);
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
    ) -> Vec<usize> {
        let mut a = variables.iter().map(|v| v.0).collect::<Vec<usize>>();
        let mut b = clauses.iter().map(|c| c.0).collect::<Vec<usize>>();
        a.push(usize::MAX);
        a.append(&mut b);
        a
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
    ) -> Vec<usize> {
        let mut a = variables.iter().map(|v| v.0).collect::<Vec<usize>>();
        let mut b = clauses
            .iter()
            .copied()
            .filter(|c| !problem[*c].is_binary())
            .map(|c| c.0)
            .collect::<Vec<usize>>();
        a.push(usize::MAX);
        a.append(&mut b);
        a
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
    ) -> Vec<usize> {
        let mut a = variables.iter().map(|v| v.0).collect::<Vec<usize>>();
        let mut b = clauses
            .iter()
            .copied()
            .filter(|c| !problem[*c].is_binary() && state.is_modified(*c))
            .map(|c| c.0)
            .collect::<Vec<usize>>();
        a.push(usize::MAX);
        a.append(&mut b);
        a
    }

    fn init(&mut self, _number_clauses: usize, _number_vars: usize) {}
}
