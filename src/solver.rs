use crate::search_state::SearchState;
use rustc_hash::FxHashMap;
use search_trail::SaveAndRestore;
use std::sync::Arc;

use crate::ac::ArithmeticCircuit;
use crate::ac::circuit::{Leaf, NodeIndex};
use crate::branching::{BeamFrontier, BranchingDecision, MinInDegree, MinOutDegree};
use crate::caching::{CacheKey, CachingScheme};
use crate::common::*;
use crate::components::{ComponentExtractor, ComponentIndex};
use crate::diagnostics::{self, data_log};
use crate::logger::Logger;
use crate::modelling::index::{DistributionIndex, VariableIndex};
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::preprocess::{Preprocessing, Reduced, preprocess};
use crate::propagator::Propagator;
use crate::semiring::{OrderedSemiring, Semiring};
use std::time::Instant;

/// A value that propagation set to true
type DistributionChoice = Leaf;
/// The values left in a distribution that propagation left in no clause
type UnconstrainedDistribution = Vec<Leaf>;

/// The bytes of the heap memory behind lists of leaves
fn leaves_bytes(lists: &Vec<Vec<Leaf>>) -> usize {
    lists.capacity() * size_of::<Vec<Leaf>>()
        + lists
            .iter()
            .map(|l| l.capacity() * size_of::<Leaf>())
            .sum::<usize>()
}

/// The solver: a DPLL-style search over the distributions of a problem, counting in the ordered
/// semiring `S` of its labels (see [`crate::search`] for the bounds and the epsilon, and
/// [`crate::compilation`] for the circuits). With `STATS`, it records statistics in the data log;
/// with `COMPILE`, it keeps what it explored, from which the circuits are built.
pub(crate) struct Solver<S, const STATS: bool, const COMPILE: bool> {
    /// Implication problem of the (Horn) clauses in the input
    problem: Arc<Problem>,
    /// Manages (save/restore) the states (e.g., reversible primitive types)
    state: SearchState<S>,
    /// Extracts the connected components in the problem
    component_extractor: ComponentExtractor<S>,
    /// Heuristics that decide on which distribution to branch next
    branching_heuristic: Box<dyn BranchingDecision<S>>,
    /// Runs Boolean Unit Propagation and Schlandals' specific propagation at each decision node
    propagator: Propagator<S>,
    /// The explorations of the sub-problems, by their keys
    cache: Cache<S>,
    /// The largest memory taken by the cache and the undo log during the run, in bytes (see
    /// `Solver::cache_bytes`)
    peak_cache_bytes: usize,
    /// Statistics gathered during the solving
    statistics: Logger<STATS>,
    /// The factor of preprocessing, by which the bounds of the problem it left are multiplied
    /// (see `crate::preprocess`), rounded down and up
    factor: (S, S),
    /// The leaves of the values that preprocessing set to true, and of the remaining values of
    /// each distribution it left in no clause, for the root of the circuits
    root_leaves: (Vec<Leaf>, Vec<Vec<Leaf>>),
    /// Whether the last discrepancy iteration explored the whole problem
    last_complete: bool,
    /// The sub-problems being explored, from the root, when the search stops on the global
    /// bounds (see `Frame`)
    frames: Vec<Frame<S>>,
    /// Whether the global bounds are within the epsilon: every sub-problem being explored then
    /// stops at its next value
    stopped: bool,
    /// When compiling, the explorations cut by the end of the search that did not replace an
    /// earlier one in the cache, by their index in `cache_keys`
    cut_explorations: FxHashMap<usize, CacheEntry<S>>,
    /// The global bounds when the search stopped on them, of the problem left by preprocessing
    stop_bounds: Option<(S, S)>,
    /// The caches present in the cache. Used during compilation to reconstruct the AC from the
    /// cache (follow the children of a node)
    cache_keys: Vec<CacheKey>,
    /// Whether the propagation learns clauses: the cache then keeps only the explorations of the
    /// branches that are proven to have a model (see `undo`)
    learning: bool,
    /// With clause learning, the explorations written to the cache since the start of each
    /// branch being explored, with the entry each one replaced (`None` for a new one): undone at
    /// the end of a branch without a model found, kept for the enclosing branch otherwise (see
    /// the module documentation of `search`)
    undo: Vec<(CacheKey, Option<CacheEntry<S>>)>,
    /// The bytes of the heap memory behind the keys and entries of `undo`
    undo_heap_bytes: usize,
    /// For the tests: the number of times the cache was emptied
    #[cfg(test)]
    emptied: usize,
}

impl<S: OrderedSemiring, const STATS: bool, const COMPILE: bool> Solver<S, STATS, COMPILE> {
    /// The solver of the problem that preprocessing left, `reduced`, whose values are labelled by
    /// `labels` (given in the order of the input), with the given caching and heuristic
    pub(crate) fn new(
        reduced: Reduced<S>,
        labels: &Labels<S>,
        caching: Caching,
        mut branching_heuristic: Box<dyn BranchingDecision<S>>,
        learning: bool,
    ) -> Self {
        let problem = reduced.problem;
        let mut state = SearchState::new(&problem, labels);
        let mut propagator = Propagator::new(&mut state);
        propagator.init(problem.number_clauses());
        if learning {
            propagator.enable_learning(&mut state, problem.number_variables());
        }
        let component_extractor =
            ComponentExtractor::new(&problem, CachingScheme::new(caching), &mut state);
        branching_heuristic.init(&problem, &state);
        Self {
            problem,
            state,
            component_extractor,
            branching_heuristic,
            propagator,
            cache: Cache::new(),
            peak_cache_bytes: 0,
            statistics: Logger::default(),
            factor: reduced.factor,
            root_leaves: (reduced.forced, reduced.free),
            last_complete: true,
            frames: vec![],
            stopped: false,
            stop_bounds: None,
            cut_explorations: FxHashMap::default(),
            cache_keys: vec![],
            learning,
            undo: vec![],
            undo_heap_bytes: 0,
            #[cfg(test)]
            emptied: 0,
        }
    }

    /// The memory taken by the cache and by the undo log of clause learning, in bytes (see
    /// `Cache::bytes`): what grows during the search, and what the memory limit bounds
    fn cache_bytes(&self) -> usize {
        self.cache.bytes()
            + self.undo.capacity() * size_of::<(CacheKey, Option<CacheEntry<S>>)>()
            + self.undo_heap_bytes
    }

    /// Writes an exploration to the cache. If the cache's table is full and cannot grow (the
    /// memory, or the address space the process may use, is exhausted), the cache is emptied
    /// first, as for the memory limit: the search goes on without the explorations it had kept,
    /// rather than abort. The table doubles when it grows, so its growth is the largest
    /// allocation of the search.
    fn cache_insert(&mut self, key: CacheKey, entry: CacheEntry<S>) {
        if !self.cache.reserve_one() {
            self.empty_cache();
        }
        self.cache.insert(key, entry);
    }

    /// Empties the cache and the undo log, and frees their memory
    fn empty_cache(&mut self) {
        #[cfg(test)]
        {
            self.emptied += 1;
        }
        self.cache.clear();
        self.undo = vec![];
        self.undo_heap_bytes = 0;
    }

    /// Records an exploration written to the cache in the undo log, with the entry it replaced
    fn push_undo(&mut self, key: CacheKey, replaced: Option<CacheEntry<S>>) {
        self.undo_heap_bytes +=
            key.heap_bytes() + replaced.as_ref().map_or(0, CacheEntry::heap_bytes);
        self.undo.push((key, replaced));
    }

    /// Restores the state of the solver to the previous state
    fn restore(&mut self) {
        self.propagator.restore(&self.state);
        self.state.restore_state();
    }

    /// Solves the problem represented by this solver using a DPLL-search based method.
    pub(crate) fn search(&mut self, parameters: &SolverParameters) -> Solution<S> {
        self.state.save_state();
        // Without clause, the count is the factor of preprocessing
        if self.problem.number_clauses() == 0 {
            return Solution::new(self.factor.0.clone(), self.factor.1.clone());
        }
        if !parameters.lds {
            let sol = self.do_discrepancy_iteration(usize::MAX, parameters.epsilon, parameters);
            self.statistics
                .peak_cache(self.peak_cache_bytes.max(self.cache_bytes()));
            self.statistics.lower_bound(sol.diagnostic_bounds().0);
            self.statistics.upper_bound(sol.diagnostic_bounds().1);
            self.statistics.learned_clauses(self.state.number_learned());
            self.statistics.log_search(parameters.start.elapsed());
            sol
        } else {
            let mut discrepancy = 1;
            let mut complete_sol = None;
            loop {
                let solution = self.do_discrepancy_iteration(discrepancy, 0.0, parameters);
                data_log!(
                    "discrepancy_iteration",
                    discrepancy = discrepancy,
                    lower_bound = solution.diagnostic_bounds().0,
                    upper_bound = solution.diagnostic_bounds().1,
                    elapsed_s = parameters.start.elapsed().as_secs_f64(),
                );
                // Close to the end: the next iteration explores the whole problem
                if solution.has_converged(0.01) {
                    discrepancy = usize::MAX;
                } else {
                    discrepancy += 1;
                }
                if parameters.start.elapsed().as_secs() < parameters.timeout
                    || complete_sol.as_ref().is_none()
                {
                    complete_sol = Some(solution);
                }
                // A complete iteration ends the search: its bounds, rounded down and up, differ
                // by the rounding even when the epsilon is 0
                if parameters.start.elapsed().as_secs() >= parameters.timeout
                    || self.last_complete
                    || complete_sol
                        .as_ref()
                        .unwrap()
                        .has_converged(parameters.epsilon)
                {
                    let sol = complete_sol.unwrap();
                    self.statistics
                        .peak_cache(self.peak_cache_bytes.max(self.cache_bytes()));
                    self.statistics.lower_bound(sol.diagnostic_bounds().0);
                    self.statistics.upper_bound(sol.diagnostic_bounds().1);
                    self.statistics.learned_clauses(self.state.number_learned());
                    self.statistics.log_search(parameters.start.elapsed());
                    return sol;
                }
            }
        }
    }

    pub(crate) fn do_discrepancy_iteration(
        &mut self,
        discrepancy: usize,
        eps: f64,
        parameters: &SolverParameters,
    ) -> Solution<S> {
        // The bounds of the input are the factor of preprocessing times those of the problem it
        // left (see `crate::preprocess`)
        let result = self.pwmc(ComponentIndex(0), discrepancy, eps, parameters);
        self.last_complete = result.complete;
        let (in_down, in_up) = &self.factor;
        let (lower, upper) = result.bounds;
        // The search returns the global bounds it stopped on, or tighter ones, in the problem
        // left by preprocessing (up to the rounding of the two computations: `is_within` with a
        // small epsilon is "at most, up to a factor")
        if let Some((stop_lower, stop_upper)) = &self.stop_bounds {
            debug_assert!(stop_lower.is_within(&lower, 1e-9));
            debug_assert!(upper.is_within(stop_upper, 1e-9));
        }
        // The explorations left in the cache are those of branches with a model, at every level:
        // they are kept
        self.undo.clear();
        self.undo_heap_bytes = 0;
        Solution::new(in_down.mul_down(&lower), in_up.mul_up(&upper))
    }

    fn pwmc(
        &mut self,
        component: ComponentIndex,
        discrepancy: usize,
        eps: f64,
        parameters: &SolverParameters,
    ) -> SearchResult<S> {
        let bytes = self.cache_bytes();
        self.peak_cache_bytes = self.peak_cache_bytes.max(bytes);
        if bytes as u64 >= parameters.memory_limit.saturating_mul(1 << 20) {
            self.empty_cache();
        }
        let cache_key = self.component_extractor[component].get_cache_key();
        self.statistics.cache_access();
        let cached = self.cache.remove(&cache_key);
        let in_cache = cached.is_some();
        let mut cache_entry = cached.unwrap_or_else(|| {
            self.statistics.cache_miss();
            let cache_key_index = self.cache_keys.len();
            if COMPILE {
                self.cache_keys.push(cache_key.clone());
            }
            CacheEntry::new(cache_key_index)
        });
        if cache_entry.distribution().is_none() {
            self.statistics.or_node();
            let distribution = self.branching_heuristic.branch_on(
                &self.problem,
                &mut self.state,
                &self.component_extractor,
                component,
            );
            cache_entry.set_distribution(distribution);
        }
        // A sub-problem not explored completely is explored again when the discrepancy is larger,
        // or when the epsilon asked is smaller than the one it was explored with: its bounds may
        // then be too wide for the guarantee (see the module documentation of `search`). It is
        // complete if it was explored completely, or until the new exploration stops. Once the
        // search is stopping (time limit, or global bounds within the epsilon), a sub-problem
        // explored before is not explored again: the new exploration would stop at once, and its
        // bounds replace the tighter ones of the cache.
        let stopping = self.stopped || parameters.start.elapsed().as_secs() >= parameters.timeout;
        let explore = !cache_entry.is_complete()
            && (cache_entry.discrepancy() < discrepancy || eps < cache_entry.epsilon)
            && !(stopping && cache_entry.discrepancy() > 0);
        let mut complete = cache_entry.is_complete() || explore;
        if explore {
            // With clause learning, the entry this exploration replaces, to undo it
            let replaced = self.learning.then(|| in_cache.then(|| cache_entry.clone()));
            let distribution = cache_entry.distribution().unwrap();
            // When compiling, the record of this exploration (see `CacheEntry`)
            let mut branches = vec![];
            let mut others = vec![];
            // The bounds of the sub-problem, built as in the documentation of `compilation`:
            // `lower` sums the values explored, `explored_upper` the upper bounds of the values
            // explored, and a value not explored counts its label times `other_mass`, the mass of
            // the other distributions
            let mut lower = S::zero();
            let mut explored_upper = S::zero();
            let other_mass = S::product_up(
                self.component_extractor
                    .component_distribution_iter(component)
                    .filter(|d| *d != distribution)
                    .map(|d| self.state.remaining_up(d).clone()),
            );
            let values = self.problem[distribution]
                .iter_variables()
                .filter(|v| !self.state.is_fixed(*v))
                .collect::<Vec<VariableIndex>>();
            let labels = values
                .iter()
                .map(|v| self.state.label_up(*v).clone())
                .collect::<Vec<S>>();
            // The upper bound when the values from `first` on are not explored
            let upper_from = |explored_upper: &S, first: usize| {
                explored_upper
                    .add_up(&S::sum_up(labels[first..].iter().cloned()).mul_up(&other_mass))
            };
            // The number of values explored, in order
            let mut explored = 0;
            for variable in values.iter().copied() {
                if parameters.start.elapsed().as_secs() >= parameters.timeout
                    || explored == discrepancy
                    || self.stopped
                {
                    complete = false;
                    break;
                }
                if parameters.approx_subproblems
                    && upper_from(&explored_upper, explored).is_within(&lower, eps)
                {
                    complete = false;
                    break;
                }
                self.state.save_state();
                match self.propagator.propagate_variable(
                    variable,
                    true,
                    &self.problem,
                    &mut self.state,
                    component,
                    &mut self.component_extractor,
                ) {
                    // Every assignment with the value is a non-model: it counts in neither bound
                    Err(_) => self.statistics.unsat(),
                    Ok(_) => {
                        // The bounds of the branch: the propagated mass times the bounds of the
                        // sub-components
                        let (p_down, p_up) = self.propagator.get_propagation_prob();
                        let mut branch_lower = p_down;
                        let mut branch_upper = p_up;
                        // The leaves of the branch, only needed to build a circuit
                        let (forced_distribution_var, unconstrained_distribution_var) = if COMPILE {
                            self.propagator.leaves(&self.problem, &self.state)
                        } else {
                            (vec![], vec![])
                        };
                        let mut branch =
                            Branch::new(forced_distribution_var, unconstrained_distribution_var);
                        // The explorations written to the cache from here belong to this branch
                        let mark = self.undo.len();
                        self.state.save_state();
                        if self.component_extractor.detect_components(
                            &self.problem,
                            &mut self.state,
                            component,
                        ) {
                            self.statistics.decomposition(
                                self.component_extractor.number_components(&self.state),
                            );
                            let number_components =
                                self.component_extractor.number_components(&self.state);
                            let new_eps = split_epsilon(eps, number_components);
                            let sub_components = self
                                .component_extractor
                                .components_iter(&self.state)
                                .collect::<Vec<ComponentIndex>>();
                            // The mass of the sub-components after each one, for the global
                            // bounds
                            let mut masses_after = vec![S::one(); sub_components.len()];
                            if parameters.stops_globally() {
                                for i in (0..sub_components.len().saturating_sub(1)).rev() {
                                    masses_after[i] = masses_after[i + 1].mul_up(
                                        self.component_extractor[sub_components[i + 1]].mass(),
                                    );
                                }
                            }
                            for (i, sub_component) in sub_components.iter().copied().enumerate() {
                                let sub_mass =
                                    self.component_extractor[sub_component].mass().clone();
                                if branch_lower.is_zero() {
                                    // The lower bound of the branch is already 0. The
                                    // sub-component is not explored, and its count is bounded
                                    // from above by its mass.
                                    branch_upper = branch_upper.mul_up(&sub_mass);
                                    if COMPILE {
                                        branch
                                            .unexplored
                                            .extend(self.distribution_leaves(sub_component, None));
                                    }
                                    continue;
                                }
                                // The bounds of the sub-problem, seen from the sub-component, for
                                // the global bounds (see `Frame`)
                                if parameters.stops_globally() {
                                    let last = i + 1 == sub_components.len();
                                    self.frames.push(Frame {
                                        lower_rest: lower.clone(),
                                        upper_rest: upper_from(&explored_upper, explored + 1),
                                        lower_factor: if last {
                                            branch_lower.clone()
                                        } else {
                                            S::zero()
                                        },
                                        upper_factor: branch_upper.mul_up(&masses_after[i]),
                                    });
                                }
                                let sub_solution = self.pwmc(
                                    sub_component,
                                    discrepancy - explored,
                                    new_eps,
                                    parameters,
                                );
                                if parameters.stops_globally() {
                                    self.frames.pop();
                                }
                                if !sub_solution.complete {
                                    complete = false;
                                }
                                branch_lower = branch_lower.mul_down(&sub_solution.bounds.0);
                                branch_upper = branch_upper.mul_up(&sub_solution.bounds.1);
                                if COMPILE {
                                    branch.children_keys.push(sub_solution.cache_index);
                                }
                            }
                        }
                        if COMPILE {
                            branch.in_lower = !branch_lower.is_zero();
                            branch.in_upper = !branch_upper.is_zero();
                            if branch.in_upper {
                                branches.push(ValueRecord::Explored(branch));
                            }
                        }
                        lower = lower.add_down(&branch_lower);
                        explored_upper = explored_upper.add_up(&branch_upper);
                        if self.learning && branch_lower.is_zero() {
                            self.undo_since(mark);
                        }
                        self.restore();
                    }
                }
                self.restore();
                explored += 1;
                if parameters.stops_globally() && !self.stopped {
                    let (global_lower, global_upper) = global_bounds(
                        &self.frames,
                        lower.clone(),
                        upper_from(&explored_upper, explored),
                    );
                    if global_upper.is_within(&global_lower, parameters.epsilon) {
                        self.stopped = true;
                        self.stop_bounds = Some((global_lower, global_upper));
                    }
                }
            }
            let upper = upper_from(&explored_upper, explored);
            // The values not explored are counted as models in the upper bound, with any value
            // of the other distributions of the sub-problem
            if COMPILE && explored < values.len() {
                for variable in values[explored..].iter().copied() {
                    branches.push(ValueRecord::Unexplored(Leaf::of(&self.problem, variable)));
                }
                others = self.distribution_leaves(component, Some(distribution));
            }
            // An exploration cut by the end of the search (time limit, or global bounds within
            // the epsilon) does not replace an earlier one in the cache: the sub-problems
            // finished before used the earlier bounds, and their circuits must still give them.
            // The caller gets the bounds of this exploration, which the global bounds used, and
            // its circuit is kept apart.
            let interrupted = !complete
                && (self.stopped || parameters.start.elapsed().as_secs() >= parameters.timeout);
            if interrupted && cache_entry.discrepancy() > 0 {
                let bounds = (lower, upper);
                let mut cache_index = cache_entry.cache_key_index();
                if COMPILE {
                    cache_index = self.cache_keys.len();
                    self.cache_keys.push(cache_key.clone());
                    let mut record = CacheEntry::new(cache_index);
                    record.bounds = bounds.clone();
                    record.set_record(branches, others);
                    self.cut_explorations.insert(cache_index, record);
                }
                self.cache_insert(cache_key, cache_entry);
                return SearchResult {
                    bounds,
                    cache_index,
                    complete,
                };
            }
            if let Some(replaced) = replaced {
                self.push_undo(cache_key.clone(), replaced);
            }
            cache_entry.set_discrepancy(discrepancy);
            cache_entry.epsilon = eps;
            cache_entry.bounds = (lower, upper);
            cache_entry.set_record(branches, others);
        }
        let result = SearchResult {
            bounds: cache_entry.bounds.clone(),
            cache_index: cache_entry.cache_key_index(),
            complete,
        };
        if complete {
            cache_entry.completed();
        }
        self.cache_insert(cache_key, cache_entry);
        result
    }

    /// Undoes the explorations written to the cache since `mark` in `undo`, the last first: each
    /// entry goes back to the one it replaced. When compiling, a new exploration undone is kept
    /// apart, as a cut one, for the circuits that refer to it.
    fn undo_since(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let (key, replaced) = self.undo.pop().unwrap();
            self.undo_heap_bytes -=
                key.heap_bytes() + replaced.as_ref().map_or(0, CacheEntry::heap_bytes);
            let undone = self.cache.remove(&key);
            match replaced {
                Some(replaced) => {
                    self.cache_insert(key, replaced);
                }
                None => {
                    if COMPILE && let Some(undone) = undone {
                        self.cut_explorations
                            .insert(undone.cache_key_index(), undone);
                    }
                }
            }
        }
    }

    /// For each distribution of `component` but `except`, the leaves of the values not fixed
    fn distribution_leaves(
        &self,
        component: ComponentIndex,
        except: Option<DistributionIndex>,
    ) -> Vec<Vec<Leaf>> {
        self.component_extractor
            .component_distribution_iter(component)
            .filter(|d| Some(*d) != except)
            .map(|d| {
                self.problem[d]
                    .iter_variables()
                    .filter(|v| !self.state.is_fixed(*v))
                    .map(|v| Leaf::of(&self.problem, v))
                    .collect()
            })
            .collect()
    }
}

impl<S: OrderedSemiring, const STATS: bool, const COMPILE: bool> Solver<S, STATS, COMPILE> {
    /// The circuits of the problem: the lower-bound circuit, and the upper-bound one if the search
    /// did not explore the whole problem (it was stopped by the time limit, the epsilon or the
    /// discrepancy). When it did, the lower-bound circuit is exact. See [`crate::compilation`] for
    /// how the two are built.
    pub(crate) fn compile<T: Semiring>(
        &mut self,
        parameters: &SolverParameters,
    ) -> (ArithmeticCircuit<T>, Option<ArithmeticCircuit<T>>) {
        self.state.save_state();
        // Without clause, the circuit is the root alone: the leaves of preprocessing
        if self.problem.number_clauses() == 0 {
            return (self.build_ac(false), None);
        }
        if !parameters.lds {
            let sol = self.do_discrepancy_iteration(usize::MAX, parameters.epsilon, parameters);
            self.statistics
                .peak_cache(self.peak_cache_bytes.max(self.cache_bytes()));
            self.statistics.lower_bound(sol.diagnostic_bounds().0);
            self.statistics.upper_bound(sol.diagnostic_bounds().1);
            self.statistics.learned_clauses(self.state.number_learned());
            self.statistics.log_search(parameters.start.elapsed());
            self.circuits()
        } else {
            // As the search, keeps the circuits of the last iteration that ended within the time
            // limit (or of the first one)
            let mut discrepancy = 1;
            let mut last = None;
            loop {
                let solution = self.do_discrepancy_iteration(discrepancy, 0.0, parameters);
                if parameters.start.elapsed().as_secs() < parameters.timeout || last.is_none() {
                    last = Some((solution, self.circuits()));
                }
                let (sol, _) = last.as_ref().unwrap();
                if parameters.start.elapsed().as_secs() >= parameters.timeout
                    || self.last_complete
                    || sol.has_converged(parameters.epsilon)
                {
                    let (sol, circuits) = last.unwrap();
                    self.statistics
                        .peak_cache(self.peak_cache_bytes.max(self.cache_bytes()));
                    self.statistics.lower_bound(sol.diagnostic_bounds().0);
                    self.statistics.upper_bound(sol.diagnostic_bounds().1);
                    self.statistics.learned_clauses(self.state.number_learned());
                    self.statistics.log_search(parameters.start.elapsed());
                    return circuits;
                }
                discrepancy += 1;
            }
        }
    }

    /// The circuits of the last iteration of the search: the lower-bound one, and the upper-bound
    /// one if the iteration did not explore the whole problem
    fn circuits<T: Semiring>(&self) -> (ArithmeticCircuit<T>, Option<ArithmeticCircuit<T>>) {
        let lower = self.build_ac(false);
        let upper = (!self.last_complete).then(|| self.build_ac(true));
        (lower, upper)
    }

    /// The lower-bound circuit of the cache, or its upper-bound one if `upper`. At the root, the
    /// values that preprocessing forced and the distributions it left in no clause multiply the
    /// circuit of the search.
    fn build_ac<T: Semiring>(&self, upper: bool) -> ArithmeticCircuit<T> {
        let forced_by_propagation = &self.root_leaves;
        let mut dac = ArithmeticCircuit::new();

        let has_node_search = self
            .cache
            .get(&self.component_extractor[ComponentIndex(0)].get_cache_key())
            .is_some();
        let root_number_children = forced_by_propagation.0.len() + usize::from(has_node_search);
        let root = dac.prod_node(root_number_children);
        let mut child_id = root.input_start();

        // Forced variables from the propagation
        for leaf in forced_by_propagation.0.iter() {
            let distribution_node = dac.leaf(leaf);
            dac.add_input(child_id, distribution_node);
            child_id += 1;
        }
        // The distributions that preprocessing left in no clause multiply the whole circuit
        for values in forced_by_propagation.1.iter() {
            dac.add_free_distribution(values);
        }

        let mut map: FxHashMap<usize, NodeIndex> = FxHashMap::default();
        if has_node_search {
            let node_search = self.explore_cache(&mut dac, 0, &mut map, upper);
            dac.add_input(child_id, node_search);
        }
        let root = dac.add_node(root);
        dac.set_root(root);
        dac
    }

    /// The node of the sub-problem of the cache entry `cache_key_index`, in the lower-bound
    /// circuit or, if `upper`, in the upper-bound one: a sum with a product for each value of its
    /// distribution that counts in that bound. `c` maps the entries already built to their node.
    fn explore_cache<T: Semiring>(
        &self,
        dac: &mut ArithmeticCircuit<T>,
        cache_key_index: usize,
        c: &mut FxHashMap<usize, NodeIndex>,
        upper: bool,
    ) -> NodeIndex {
        if let Some(child_i) = c.get(&cache_key_index) {
            return *child_i;
        }
        let current = self
            .cut_explorations
            .get(&cache_key_index)
            .unwrap_or_else(|| self.cache.get(&self.cache_keys[cache_key_index]).unwrap());
        let records = current
            .branches()
            .iter()
            .filter(|record| record.counts_in(upper))
            .collect::<Vec<&ValueRecord>>();
        let sum_node = dac.sum_node(records.len());
        for (i, record) in records.into_iter().enumerate() {
            let id = match record {
                // The value, with any value of the other distributions
                ValueRecord::Unexplored(leaf) => {
                    let prod_node = dac.prod_node(1 + current.others().len());
                    let mut child_id = prod_node.input_start();
                    let id = dac.leaf(leaf);
                    dac.add_input(child_id, id);
                    for values in current.others().iter() {
                        child_id += 1;
                        let id = dac.leaf_sum(values);
                        dac.add_input(child_id, id);
                    }
                    dac.add_node(prod_node)
                }
                ValueRecord::Explored(branch) => {
                    let unexplored = if upper { branch.unexplored.len() } else { 0 };
                    let prod_node = dac.prod_node(branch.number_inputs() + unexplored);
                    let mut child_id = prod_node.input_start();
                    // The values that the propagation set to true, including the value branched
                    // on
                    for leaf in branch.forced_choices.iter() {
                        let id = dac.leaf(leaf);
                        dac.add_input(child_id, id);
                        child_id += 1;
                    }
                    // The sum of the remaining values of each distribution that the propagation
                    // left in no clause, and, in the upper bound, of each distribution of the
                    // sub-components not explored
                    let sums = branch
                        .unconstrained_distributions
                        .iter()
                        .chain(branch.unexplored.iter().take(unexplored));
                    for values in sums {
                        let id = dac.leaf_sum(values);
                        dac.add_input(child_id, id);
                        child_id += 1;
                    }
                    // Recursively build the circuit of each sub-component
                    for cache_key in branch.children_keys.iter() {
                        let id = self.explore_cache(dac, *cache_key, c, upper);
                        dac.add_input(child_id, id);
                        child_id += 1;
                    }
                    dac.add_node(prod_node)
                }
            };
            dac.add_input(sum_node.input_start() + i, id);
        }
        let sum_index = dac.add_node(sum_node);
        c.insert(cache_key_index, sum_index);
        sum_index
    }
}

/// A sub-problem $C_j$ being explored, as the global bounds see it (see the module documentation of
/// `search`): its bounds are `lower_rest + lower_factor * l` and `upper_rest + upper_factor * u`,
/// with $[l, u]$ the bounds of the sub-component $C_{j+1}$ being explored in the branch in
/// progress.
struct Frame<S> {
    /// $R^\ell_j$: the lower bound of the values finished, rounded down
    lower_rest: S,
    /// $R^u_j$: the upper bound of the values finished and of those not explored yet, rounded up
    upper_rest: S,
    /// $P^\ell_j$: the propagated mass of the branch times the lower bounds of the sub-components
    /// explored before $C_{j+1}$, and 0 if some are not reached yet; rounded down
    lower_factor: S,
    /// $P^u_j$: the propagated mass of the branch times the upper bounds of the sub-components
    /// explored before $C_{j+1}$ and the mass of those not reached yet; rounded up
    upper_factor: S,
}

/// The bounds of the root from those of the deepest sub-problem being explored, `lower` and
/// `upper`, going up `frames` (the root first): at each frame,
/// $\ell \leftarrow R^\ell_j + P^\ell_j \ell$ and $u \leftarrow R^u_j + P^u_j u$, rounded down
/// and up.
fn global_bounds<S: OrderedSemiring>(frames: &[Frame<S>], lower: S, upper: S) -> (S, S) {
    frames
        .iter()
        .rev()
        .fold((lower, upper), |(lower, upper), frame| {
            (
                frame
                    .lower_rest
                    .add_down(&frame.lower_factor.mul_down(&lower)),
                frame.upper_rest.add_up(&frame.upper_factor.mul_up(&upper)),
            )
        })
}

/// The epsilon of each of `components` sub-components, such that the bounds of their product are
/// within `epsilon` when each of theirs are: with $(1 + \varepsilon_i)^k = 1 + \varepsilon$, the
/// factors $(1 + \varepsilon_i)^2$ multiply to $(1 + \varepsilon)^2$ (see the module documentation
/// of `search`).
fn split_epsilon(epsilon: f64, components: usize) -> f64 {
    (1.0 + epsilon).powf(1.0 / components as f64) - 1.0
}

/// The cache of the search: the explorations of the sub-problems, by their keys, with an
/// estimate of the memory it takes, for the memory limit and the statistics (see `bytes`).
pub(crate) struct Cache<S> {
    map: FxHashMap<CacheKey, CacheEntry<S>>,
    /// For the tests: the table may not grow, as if memory had run out
    #[cfg(test)]
    full: bool,
    /// The bytes of the heap memory behind the keys and the entries in the map
    heap_bytes: usize,
}

impl<S: OrderedSemiring> Cache<S> {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            heap_bytes: 0,
            #[cfg(test)]
            full: false,
        }
    }

    fn get(&self, key: &CacheKey) -> Option<&CacheEntry<S>> {
        self.map.get(key)
    }

    /// Takes the entry of `key` out of the cache
    fn remove(&mut self, key: &CacheKey) -> Option<CacheEntry<S>> {
        let (key, entry) = self.map.remove_entry(key)?;
        self.heap_bytes -= key.heap_bytes() + entry.heap_bytes();
        Some(entry)
    }

    /// Puts `entry` in the cache for `key`, in place of the entry it had, if any
    fn insert(&mut self, key: CacheKey, entry: CacheEntry<S>) {
        self.remove(&key);
        self.heap_bytes += key.heap_bytes() + entry.heap_bytes();
        self.map.insert(key, entry);
    }

    /// Makes room for one more entry without growing the table at the insertion: false if the
    /// table is full and the memory for a larger one cannot be had
    fn reserve_one(&mut self) -> bool {
        #[cfg(test)]
        if self.full && self.map.len() == self.map.capacity() {
            return false;
        }
        self.map.len() < self.map.capacity() || self.map.try_reserve(1).is_ok()
    }

    /// Empties the cache and frees its memory
    fn clear(&mut self) {
        self.map = FxHashMap::default();
        self.heap_bytes = 0;
    }

    /// An estimate of the memory the cache takes, in bytes. The map is a SwissTable (hashbrown):
    /// each bucket holds a key and its entry inline, with one control byte, so the table takes
    /// `capacity * (size_of::<(CacheKey, CacheEntry)>() + 1)` bytes (up to a group of control
    /// bytes); the keys and the entries add the heap memory behind them, counted as they come in
    /// and go out (an entry is not changed while it is in the map: the search takes it out
    /// first). The semiring's labels are inline. The allocator's own overhead is not counted.
    fn bytes(&self) -> usize {
        self.map.capacity() * (size_of::<(CacheKey, CacheEntry<S>)>() + 1) + self.heap_bytes
    }
}

/// An entry in the cache for the search. It contains the bounds computed when the sub-problem was
/// explored as well as various informations used by the solvers.
#[derive(Clone)]
pub(crate) struct CacheEntry<S> {
    /// The current bounds on the count of the sub-problem, rounded down and up
    bounds: (S, S),
    /// The epsilon of the last exploration of the sub-problem (infinite before the first)
    epsilon: f64,
    /// When compiling, what the last exploration found (see `CompileRecord`); `None` in a
    /// search, which records nothing, so that the entries of a search stay small
    record: Option<Box<CompileRecord>>,
    /// The index of the entry's key in `Solver::cache_keys`
    cache_key_index: u32,
    /// Maximum discrepancy used for that node, `u32::MAX` for any (see `discrepancy`)
    discrepancy: u32,
    /// The distribution on which to branch in this problem, `NO_DISTRIBUTION` before it is chosen
    distribution: u32,
    complete: bool,
}

/// `CacheEntry::distribution` before the distribution is chosen
const NO_DISTRIBUTION: u32 = u32::MAX;

/// What the last exploration of a sub-problem found, kept to build the circuits
#[derive(Clone, Default)]
pub(crate) struct CompileRecord {
    /// What it found for each value of the distribution, in the order they were explored. The
    /// values whose propagation failed, and the explored values with an upper bound of 0, are
    /// not recorded.
    branches: Vec<ValueRecord>,
    /// When a value was not explored, the remaining values of each other distribution of the
    /// sub-problem
    others: Vec<Vec<Leaf>>,
}

impl<S: OrderedSemiring> CacheEntry<S> {
    /// The bytes of the heap memory behind the entry: what compilation records of its branches
    fn heap_bytes(&self) -> usize {
        self.record.as_ref().map_or(0, |r| {
            let records: usize = r.branches.iter().map(ValueRecord::heap_bytes).sum();
            size_of::<CompileRecord>()
                + r.branches.capacity() * size_of::<ValueRecord>()
                + records
                + leaves_bytes(&r.others)
        })
    }

    /// The entry of a sub-problem not explored yet, at the index `cache_key_index` of the keys
    pub(crate) fn new(cache_key_index: usize) -> Self {
        Self {
            bounds: (S::zero(), S::zero()),
            epsilon: f64::INFINITY,
            record: None,
            cache_key_index: u32::try_from(cache_key_index).expect("fewer than 2^32 cache keys"),
            discrepancy: 0,
            distribution: NO_DISTRIBUTION,
            complete: false,
        }
    }

    fn cache_key_index(&self) -> usize {
        self.cache_key_index as usize
    }

    /// The maximum discrepancy of the last exploration (`usize::MAX` for any)
    fn discrepancy(&self) -> usize {
        if self.discrepancy == u32::MAX {
            usize::MAX
        } else {
            self.discrepancy as usize
        }
    }

    fn set_discrepancy(&mut self, discrepancy: usize) {
        self.discrepancy = u32::try_from(discrepancy).unwrap_or(u32::MAX);
    }

    fn distribution(&self) -> Option<DistributionIndex> {
        (self.distribution != NO_DISTRIBUTION)
            .then_some(DistributionIndex(self.distribution as usize))
    }

    fn set_distribution(&mut self, distribution: Option<DistributionIndex>) {
        self.distribution = distribution.map_or(NO_DISTRIBUTION, |d| {
            u32::try_from(d.0)
                .ok()
                .filter(|&d| d != NO_DISTRIBUTION)
                .expect("fewer than 2^32 - 1 distributions")
        });
    }

    fn branches(&self) -> &[ValueRecord] {
        self.record.as_ref().map_or(&[], |r| &r.branches)
    }

    fn others(&self) -> &[Vec<Leaf>] {
        self.record.as_ref().map_or(&[], |r| &r.others)
    }

    /// Records what an exploration found, if anything (a search records nothing)
    fn set_record(&mut self, branches: Vec<ValueRecord>, others: Vec<Vec<Leaf>>) {
        self.record = (!branches.is_empty() || !others.is_empty())
            .then(|| Box::new(CompileRecord { branches, others }));
    }

    fn is_complete(&self) -> bool {
        self.complete
    }

    fn completed(&mut self) {
        self.complete = true;
    }
}

/// What the exploration of a sub-problem found for a value of the distribution it branches on
#[derive(Clone)]
pub(crate) enum ValueRecord {
    /// The search stopped before the value: in the upper bound, it is a model with any value of
    /// the other distributions
    Unexplored(Leaf),
    /// The value was propagated
    Explored(Branch),
}

impl ValueRecord {
    /// The bytes of the heap memory behind the record
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Unexplored(_) => 0,
            Self::Explored(branch) => {
                branch.children_keys.capacity() * size_of::<usize>()
                    + branch.forced_choices.capacity() * size_of::<DistributionChoice>()
                    + leaves_bytes(&branch.unconstrained_distributions)
                    + leaves_bytes(&branch.unexplored)
            }
        }
    }

    /// Whether the record has a product in the upper-bound circuit, if `upper`, or in the
    /// lower-bound one
    fn counts_in(&self, upper: bool) -> bool {
        match self {
            Self::Unexplored(_) => upper,
            Self::Explored(branch) => {
                if upper {
                    branch.in_upper
                } else {
                    branch.in_lower
                }
            }
        }
    }
}

/// The value of a sub-problem that a branch set to true, after propagation
#[derive(Default, Clone)]
pub(crate) struct Branch {
    /// The cache entries of the sub-components that were explored
    children_keys: Vec<usize>,
    /// The values that the propagation set to true, including the value branched on
    forced_choices: Vec<DistributionChoice>,
    /// The remaining values of each distribution that the propagation left in no clause
    unconstrained_distributions: Vec<UnconstrainedDistribution>,
    /// The remaining values of each distribution of the sub-components not explored, because the
    /// lower bound of the branch was already 0
    unexplored: Vec<Vec<Leaf>>,
    /// Whether the lower bound of the branch is above 0
    in_lower: bool,
    /// Whether the upper bound of the branch is above 0
    in_upper: bool,
}

impl Branch {
    pub(crate) fn new(
        forced_choices: Vec<DistributionChoice>,
        unconstrained_distributions: Vec<UnconstrainedDistribution>,
    ) -> Self {
        Self {
            forced_choices,
            unconstrained_distributions,
            ..Default::default()
        }
    }

    /// The number of inputs of the product of the branch in the lower-bound circuit
    fn number_inputs(&self) -> usize {
        self.children_keys.len()
            + self.forced_choices.len()
            + self.unconstrained_distributions.len()
    }
}

struct SearchResult<S> {
    bounds: (S, S),
    cache_index: usize,
    complete: bool,
}

pub(crate) struct SolverParameters {
    /// Memory limit of the cache, in megabytes (see `Solver::cache_bytes`). When reached, the
    /// cache is emptied. Not used for compilation, whose circuits are read from the cache.
    memory_limit: u64,
    /// Approximation factor
    epsilon: f64,
    /// Time limit for the search
    timeout: u64,
    /// Time at which the solving started
    start: Instant,
    /// If true, perform LDS
    lds: bool,
    /// If true, approximate sub-problems to have a epsilon-approximation at the root
    approx_subproblems: bool,
}

impl SolverParameters {
    /// The parameters of a run that starts now. `memory_limit` is in megabytes and `timeout` in
    /// seconds.
    pub(crate) fn new(
        memory_limit: u64,
        epsilon: f64,
        timeout: u64,
        lds: bool,
        approx_subproblems: bool,
    ) -> Self {
        Self {
            memory_limit,
            epsilon,
            timeout,
            start: Instant::now(),
            lds,
            approx_subproblems,
        }
    }

    /// Whether the search stops as soon as the bounds of the whole problem are within the
    /// epsilon. Limited discrepancy search tests them between its iterations instead.
    fn stops_globally(&self) -> bool {
        self.epsilon > 0.0 && !self.lds
    }

    /// The time since the run started
    pub(crate) fn elapsed(&self) -> std::time::Duration {
        self.start.elapsed()
    }
}

pub(crate) enum GenericSolver<S> {
    Search(Solver<S, false, false>),
    LogSearch(Solver<S, true, false>),
    Compiler(Solver<S, false, true>),
    LogCompiler(Solver<S, true, true>),
}

/// Preprocesses `problem`, its values labelled by `labels` (see `crate::preprocess`), and records
/// in the data log what preprocessing left of it. An unsatisfiable problem records an empty search,
/// with the statistics of a search that explored nothing.
pub(crate) fn preprocessed<S: OrderedSemiring>(
    problem: &Problem,
    labels: &Labels<S>,
    parameters: &SolverParameters,
) -> Preprocessing<S> {
    let preprocessing = preprocess(problem, labels);
    match &preprocessing {
        Preprocessing::Unsatisfiable => {
            if diagnostics::is_enabled() {
                Logger::<true>::default().log_search(parameters.elapsed());
            }
        }
        Preprocessing::Reduced(reduced) => data_log!(
            "preprocessing",
            probability_in = reduced.factor.0.diagnostic_value(),
            variables_before = problem.number_variables(),
            clauses_before = problem.number_clauses(),
            distributions_before = problem.number_distributions(),
            variables_after = reduced.problem.number_variables(),
            clauses_after = reduced.problem.number_clauses(),
            distributions_after = reduced.problem.number_distributions(),
            elapsed_s = parameters.elapsed().as_secs_f64(),
        ),
    }
    preprocessing
}

/// The solver of the problem that preprocessing left, `reduced`, its values labelled by `labels`,
/// for the given caching, heuristic and mode. Statistics are collected only if `statistics`.
pub(crate) fn generic_solver<S: OrderedSemiring>(
    reduced: Reduced<S>,
    labels: &Labels<S>,
    caching: Caching,
    branching: Branching,
    compile: bool,
    statistics: bool,
    learning: bool,
) -> GenericSolver<S> {
    let branching: Box<dyn BranchingDecision<S>> = match branching {
        Branching::MinInDegree => Box::<MinInDegree>::default(),
        Branching::MinOutDegree => Box::<MinOutDegree>::default(),
        Branching::BeamFrontier => Box::<BeamFrontier>::default(),
    };
    match (compile, statistics) {
        (false, false) => {
            GenericSolver::Search(Solver::new(reduced, labels, caching, branching, learning))
        }
        (false, true) => {
            GenericSolver::LogSearch(Solver::new(reduced, labels, caching, branching, learning))
        }
        (true, false) => {
            GenericSolver::Compiler(Solver::new(reduced, labels, caching, branching, learning))
        }
        (true, true) => {
            GenericSolver::LogCompiler(Solver::new(reduced, labels, caching, branching, learning))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::LogProbability;

    #[test]
    fn the_global_bounds_add_up_the_frames_with_their_path_factors() {
        // Two frames above the deepest sub-problem, of bounds [l, u] = [0.25, 0.5]:
        // bounds = R_0 + P_0 (R_1 + P_1 b) = R_0 + P_0 R_1 + P_0 P_1 b, so the factor of R_1 is
        // G_1 = P_0 and that of the deepest bounds G_2 = P_0 P_1
        let w = LogProbability::from_linear;
        let frames = [
            Frame {
                lower_rest: w(0.125),
                upper_rest: w(0.25),
                lower_factor: w(0.5),
                upper_factor: w(0.25),
            },
            Frame {
                lower_rest: w(0.125),
                upper_rest: w(0.5),
                lower_factor: LogProbability::ZERO,
                upper_factor: w(0.75),
            },
        ];
        let (lower, upper) = global_bounds(&frames, w(0.25), w(0.5));
        let (expected_lower, expected_upper): (f64, f64) = (
            0.125 + 0.5 * 0.125 + 0.5 * 0.0 * 0.25,
            0.25 + 0.25 * 0.5 + 0.25 * 0.75 * 0.5,
        );
        // Rounded down and up, within a few ulps
        assert!(lower.ln() <= expected_lower.ln() && expected_lower.ln() - lower.ln() < 1e-14);
        assert!(upper.ln() >= expected_upper.ln() && upper.ln() - expected_upper.ln() < 1e-14);
        // Without frames, the bounds of the deepest sub-problem are those of the root
        assert_eq!((w(0.25), w(0.5)), global_bounds(&[], w(0.25), w(0.5)));
    }

    #[test]
    fn the_epsilon_split_keeps_the_product_within_the_epsilon() {
        for epsilon in [0.0, 0.05, 0.3, 1.0, 3.0] {
            assert!((epsilon - split_epsilon(epsilon, 1)).abs() < 1e-12);
            for k in 2..6 {
                let share = split_epsilon(epsilon, k);
                // (1 + share)^(2k) = (1 + epsilon)^2, and a share is at most the epsilon
                let product = (1.0 + share).powi(2 * k as i32);
                assert!(
                    (product - (1.0 + epsilon).powi(2)).abs() < 1e-12,
                    "{epsilon} {k}"
                );
                assert!(0.0 <= share && share <= epsilon);
            }
        }
        // The split the solver used before, epsilon^(1/k), is larger than the epsilon below 1
        assert!(0.3f64.powf(0.5) > 0.3 && split_epsilon(0.3, 2) < 0.15);
    }

    /// K = {1: 0.6, 2: 0.4}, X = {3, 4, 5}, Y = {6, 7, 8}, Z = {9, 10, 11}, W = {12, 13, 14}, the
    /// existential d = 15, and the clauses
    ///     not (3 and 7)                     A = X, Y
    ///     not (1 and 2 and 3)               ties K to A until K is decided
    ///     d <- 1                            k1 sets d
    ///     not (d and z and w), for each z of Z and w of W: B = Z, W has no model with d
    /// With k1, B has no model, and the search has to branch to find out; with k2, d is free and
    /// B always has one. The count is P(k2) P(A) = 0.4 (1 - 0.5 * 0.3) = 0.34.
    /// An entry whose compilation record holds `values` lists of `leaves` leaves each
    fn entry(values: usize, leaves: usize) -> CacheEntry<LogProbability> {
        let mut entry = CacheEntry::new(0);
        entry.set_record(
            vec![],
            (0..values).map(|_| Vec::with_capacity(leaves)).collect(),
        );
        entry
    }

    #[test]
    fn the_cache_counts_the_memory_of_its_keys_and_entries() {
        let mut cache = Cache::<LogProbability>::new();
        assert_eq!(0, cache.bytes());
        let slot = size_of::<(CacheKey, CacheEntry<LogProbability>)>() + 1;
        // The record of an entry is boxed: its size, and the heap behind its lists
        let leaves = |values: usize, leaves: usize| {
            if values == 0 {
                0
            } else {
                size_of::<CompileRecord>()
                    + values * size_of::<Vec<Leaf>>()
                    + values * leaves * size_of::<Leaf>()
            }
        };
        // The bytes of the encoded keys
        let (short, long) = (
            CacheKey::of(vec![1; 10]).heap_bytes(),
            CacheKey::of(vec![2; 100]).heap_bytes(),
        );
        assert!(0 < short && short < long);
        // A key of 10 words and an entry with 2 lists of 3 leaves
        cache.insert(CacheKey::of(vec![1; 10]), entry(2, 3));
        let table = cache.map.capacity() * slot;
        assert_eq!(table + short + leaves(2, 3), cache.bytes());
        // Replacing the entry of the key counts the key once, and the new entry only
        cache.insert(CacheKey::of(vec![1; 10]), entry(1, 5));
        assert_eq!(table + short + leaves(1, 5), cache.bytes());
        // A longer key counts more
        cache.insert(CacheKey::of(vec![2; 100]), entry(0, 0));
        let table = cache.map.capacity() * slot;
        assert_eq!(table + short + long + leaves(1, 5), cache.bytes());
        // Taking the entries out leaves the table alone, and emptying the cache frees it
        let taken = cache.remove(&CacheKey::of(vec![1; 10])).unwrap();
        assert_eq!(1, taken.others().len());
        assert!(cache.remove(&CacheKey::of(vec![3])).is_none());
        cache.remove(&CacheKey::of(vec![2; 100]));
        assert_eq!(table, cache.bytes());
        cache.insert(CacheKey::of(vec![1; 10]), entry(2, 3));
        cache.clear();
        assert_eq!(0, cache.bytes());
    }

    #[test]
    fn the_undo_log_counts_its_keys_and_entries() {
        let w = poisoning_problem();
        let Preprocessing::Reduced(reduced) = preprocess(&w.problem, &w.labels) else {
            panic!("a conflict");
        };
        let mut solver = Solver::<LogProbability, false, false>::new(
            reduced,
            &w.labels,
            Caching::Hybrid,
            Box::<MinInDegree>::default(),
            true,
        );
        let empty = solver.cache_bytes();
        solver.push_undo(CacheKey::of(vec![1; 10]), Some(entry(2, 3)));
        solver.push_undo(CacheKey::of(vec![1; 5]), None);
        let log =
            solver.undo.capacity() * size_of::<(CacheKey, Option<CacheEntry<LogProbability>>)>();
        let entry_bytes =
            size_of::<CompileRecord>() + 2 * size_of::<Vec<Leaf>>() + 6 * size_of::<Leaf>();
        let keys = CacheKey::of(vec![1; 10]).heap_bytes() + CacheKey::of(vec![1; 5]).heap_bytes();
        assert_eq!(empty + log + keys + entry_bytes, solver.cache_bytes());
        // Undoing gives the entries back to the cache, which counts them instead
        solver.undo_since(0);
        assert_eq!(0, solver.undo_heap_bytes);
        solver.empty_cache();
        assert_eq!(0, solver.cache_bytes());
    }

    #[test]
    fn a_search_records_the_peak_memory_of_its_cache() {
        let w = poisoning_problem();
        let Preprocessing::Reduced(reduced) = preprocess(&w.problem, &w.labels) else {
            panic!("a conflict");
        };
        let mut solver = Solver::<LogProbability, false, false>::new(
            reduced,
            &w.labels,
            Caching::Hybrid,
            Box::<MinInDegree>::default(),
            false,
        );
        let parameters = SolverParameters::new(u64::MAX, 0.0, u64::MAX, false, false);
        solver.search(&parameters);
        assert!(solver.peak_cache_bytes > 0);
    }

    #[test]
    fn a_search_whose_table_cannot_grow_empties_its_cache_and_counts_the_same() {
        let search = |full: bool, learning: bool| {
            let w = poisoning_problem();
            let Preprocessing::Reduced(reduced) = preprocess(&w.problem, &w.labels) else {
                panic!("a conflict");
            };
            let mut solver = Solver::<LogProbability, false, false>::new(
                reduced,
                &w.labels,
                Caching::Hybrid,
                Box::<MinInDegree>::default(),
                learning,
            );
            solver.cache.full = full;
            let parameters = SolverParameters::new(u64::MAX, 0.0, u64::MAX, false, false);
            let (lower, upper) = solver.search(&parameters).into_bounds();
            (lower.to_linear(), upper.to_linear(), solver.emptied)
        };
        for learning in [false, true] {
            let (lower, upper, never) = search(false, learning);
            let (full_lower, full_upper, emptied) = search(true, learning);
            assert!((lower - full_lower).abs() < 1e-12 && (upper - full_upper).abs() < 1e-12);
            // When the table was full, the cache was emptied rather than grown
            assert_eq!(0, never);
            assert!(emptied > 0);
        }
    }

    #[test]
    fn the_entries_of_a_search_are_small() {
        // The bounds (16 bytes), the epsilon, the boxed record of a compilation, three u32 and a
        // bool: the table of the cache takes 73 bytes per slot with the key
        assert_eq!(48, size_of::<CacheEntry<LogProbability>>());
        assert_eq!(24, size_of::<CacheKey>());
    }

    fn poisoning_problem() -> crate::modelling::problem::examples::Weighted {
        let mut clauses = vec![vec![-3, -7], vec![-1, -2, -3], vec![15, -1]];
        for z in 9..=11 {
            for w in 12..=14 {
                clauses.push(vec![-15, -z, -w]);
            }
        }
        crate::modelling::problem::examples::weighted(
            &[
                vec![0.6, 0.4],
                vec![0.5, 0.3, 0.2],
                vec![0.5, 0.3, 0.2],
                vec![0.4, 0.35, 0.25],
                vec![0.4, 0.35, 0.25],
            ],
            &clauses,
        )
    }

    /// The bounds of the search of `poisoning_problem`, with the learned clause
    /// not 1 or not 3 or not 6 given to the search before it starts, and the cache rule of clause
    /// learning if `undo`
    fn search_poisoned(undo: bool) -> (f64, f64) {
        let w = poisoning_problem();
        let Preprocessing::Reduced(reduced) = preprocess(&w.problem, &w.labels) else {
            panic!("a conflict");
        };
        // Nothing is removed and the labels are decreasing: the variables keep their numbers
        assert_eq!(15, reduced.problem.number_variables());
        let lit = |v: isize| {
            crate::modelling::literal::Literal::from_variable(
                VariableIndex(v.unsigned_abs() - 1),
                v > 0,
            )
        };
        let mut solver = Solver::<LogProbability, false, false>::new(
            reduced,
            &w.labels,
            Caching::Hybrid,
            Box::<MinInDegree>::default(),
            true,
        );
        // Implied: with 1, B has no model. Under 1, it is not 3 or not 6, on the variables of A
        // only, and removes the models of A with 3 and 6.
        solver
            .state
            .add_learned(vec![lit(-1), lit(-3), lit(-6)], [0, 1]);
        if !undo {
            solver.learning = false;
        }
        let parameters = SolverParameters::new(u64::MAX, 0.0, u64::MAX, false, false);
        let solution = solver.search(&parameters);
        let (lower, upper) = solution.into_bounds();
        (lower.to_linear(), upper.to_linear())
    }

    #[test]
    fn a_learned_clause_does_not_poison_the_cache() {
        // With k1, A is explored before B (its clause comes first), with the learned clause
        // forcing not 6 after 3: its count, 0.85 - 0.5 * 0.5 = 0.6, is too small, and the branch
        // is 0 anyway. With k2, A comes again with the same key.
        let (lower, upper) = search_poisoned(true);
        assert!(
            (lower - 0.34).abs() < 1e-9 && (upper - 0.34).abs() < 1e-9,
            "{lower} {upper}"
        );
        // Without the cache rule, k2 reuses the count of A found under k1: 0.4 * 0.6 = 0.24
        let (lower, upper) = search_poisoned(false);
        assert!(
            (lower - 0.24).abs() < 1e-9 && (upper - 0.24).abs() < 1e-9,
            "{lower} {upper}"
        );
    }
}
