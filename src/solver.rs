use crate::search_state::SearchState;
use rustc_hash::FxHashMap;
use search_trail::SaveAndRestore;
use std::sync::Arc;

use crate::ac::ArithmeticCircuit;
use crate::ac::circuit::{Leaf, NodeIndex};
use crate::branching::{
    BranchingDecision, MinDomain, MinInDegree, MinMaxOccurrences, MinOutDegree,
};
use crate::caching::{CacheKey, CachingScheme};
use crate::common::*;
use crate::components::{ComponentExtractor, ComponentIndex};
use crate::diagnostics::data_log;
use crate::logger::Logger;
use crate::logger::PEAK_ALLOC;
use crate::modelling::index::{DistributionIndex, VariableIndex};
use crate::modelling::labels::Labels;
use crate::modelling::problem::Problem;
use crate::preprocess::{Preprocessor, reduce};
use crate::propagator::Propagator;
use crate::semiring::LogProbability;
use std::time::Instant;

/// A value that propagation set to true
type DistributionChoice = Leaf;
/// The values left in a distribution that propagation left in no clause
type UnconstrainedDistribution = Vec<Leaf>;

/// This structure represent a general solver in Schlandals. It stores a representation of the
/// problem and various structure that are used when solving it.
/// It has two solving strategies:
///     1. A modified DPLL search over the distributions of the problem
///     2. A compiler which run the DPLL search but store the trace as an arithemtic circuit.
/// It is also possible to run the solver in an hybrid mode. That is, the solver starts with a
/// compilation part and then switch to a search for some sub-problems.
///
/// The solver supports epsilon-approximation for the search, providing an approximate probability
/// with bounded error.
/// Given a probability $p$ and an approximate probability $\hat{p}$, $\hat{p}$ is an
/// $\varepsilon$-bounded approximation iff
/// $$\frac{p}{1 + \varepsilon} \le \hat{p} \le p (1 + \varepsilon).$$
///
/// Finally, the compiler is able to create an arithmetic circuit for any semi-ring. Currently
/// implemented are the probability semi-ring (the default) and tensor semi-ring, which uses torch
/// tensors (useful for automatic differentiation in learning).
pub(crate) struct Solver<const S: bool, const C: bool> {
    /// Implication problem of the (Horn) clauses in the input
    problem: Arc<Problem>,
    /// The labels of the values, in the order of the input: the search state of the reduced
    /// problem takes them again
    labels: Labels<LogProbability>,
    /// Manages (save/restore) the states (e.g., reversible primitive types)
    state: SearchState,
    /// Extracts the connected components in the problem
    component_extractor: ComponentExtractor,
    /// Heuristics that decide on which distribution to branch next
    branching_heuristic: Box<dyn BranchingDecision>,
    /// Runs Boolean Unit Propagation and Schlandals' specific propagation at each decision node
    propagator: Propagator,
    cache: FxHashMap<CacheKey, CacheEntry>,
    /// Statistics gathered during the solving
    statistics: Logger<S>,
    /// Product of the labels of the values that preprocessing set to true, and of the remaining
    /// mass of the distributions that it left in no clause, rounded down and up
    preproc_in: Option<(LogProbability, LogProbability)>,
    /// Whether the last discrepancy iteration explored the whole problem
    last_complete: bool,
    /// The sub-problems being explored, from the root, when the search stops on the global
    /// bounds (see `Frame`)
    frames: Vec<Frame>,
    /// Whether the global bounds are within the epsilon: every sub-problem being explored then
    /// stops at its next value
    stopped: bool,
    /// When compiling, the explorations cut by the end of the search that did not replace an
    /// earlier one in the cache, by their index in `cache_keys`
    cut_explorations: FxHashMap<usize, CacheEntry>,
    /// The global bounds when the search stopped on them, of the problem left by preprocessing
    stop_bounds: Option<(LogProbability, LogProbability)>,
    /// The caches present in the cache. Used during compilation to reconstruct the AC from the
    /// cache (follow the children of a node)
    cache_keys: Vec<CacheKey>,
}

impl<const S: bool, const C: bool> Solver<S, C> {
    pub(crate) fn new(
        problem: Arc<Problem>,
        labels: Labels<LogProbability>,
        state: SearchState,
        component_extractor: ComponentExtractor,
        branching_heuristic: Box<dyn BranchingDecision>,
        propagator: Propagator,
    ) -> Self {
        Self {
            problem,
            labels,
            state,
            component_extractor,
            branching_heuristic,
            propagator,
            cache: FxHashMap::default(),
            statistics: Logger::default(),
            preproc_in: None,
            last_complete: true,
            frames: vec![],
            stopped: false,
            stop_bounds: None,
            cut_explorations: FxHashMap::default(),
            cache_keys: vec![],
        }
    }

    /// Restores the state of the solver to the previous state
    fn restore(&mut self) {
        self.propagator.restore(&self.state);
        self.state.restore_state();
    }

    /// Solves the problem represented by this solver using a DPLL-search based method.
    pub(crate) fn search(&mut self, parameters: &SolverParameters) -> Solution {
        self.state.save_state();
        if let Some(sol) = self.preprocess() {
            self.statistics.log_search(parameters.start.elapsed());
            return sol;
        }
        let all_mass = self.all_mass();
        self.restructure_after_preprocess(parameters);

        if self.problem.number_clauses() == 0 {
            return Solution::new(all_mass.0, all_mass.1);
        }
        if !parameters.lds {
            let sol = self.do_discrepancy_iteration(usize::MAX, parameters.epsilon, parameters);
            self.statistics.peak_memory(PEAK_ALLOC.peak_usage_as_mb());
            self.statistics.lower_bound(sol.bounds().0);
            self.statistics.upper_bound(sol.bounds().1);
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
                    lower_bound = solution.bounds().0,
                    upper_bound = solution.bounds().1,
                    epsilon = solution.epsilon(),
                    elapsed_s = parameters.start.elapsed().as_secs_f64(),
                );
                if solution.epsilon() < 0.01 {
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
                    self.statistics.peak_memory(PEAK_ALLOC.peak_usage_as_mb());
                    self.statistics.lower_bound(sol.bounds().0);
                    self.statistics.upper_bound(sol.bounds().1);
                    self.statistics.log_search(parameters.start.elapsed());
                    return sol;
                }
            }
        }
    }

    /// Preprocesses the problem. Returns the solution if preprocessing found the problem
    /// unsatisfiable, and `None` otherwise, with the mass of the propagation in `preproc_in`.
    fn preprocess(&mut self) -> Option<Solution> {
        self.propagator.init(self.problem.number_clauses());
        let mut preprocessor = Preprocessor::new(
            &self.problem,
            &mut self.state,
            &mut self.propagator,
            &mut self.component_extractor,
        );
        match preprocessor.preprocess() {
            None => Some(Solution::new(LogProbability::ZERO, LogProbability::ZERO)),
            Some(mass) => {
                self.preproc_in = Some(mass);
                None
            }
        }
    }

    /// The product of the remaining masses of all the distributions, rounded down and up: the
    /// count of the problem once preprocessing left no clause
    fn all_mass(&self) -> (LogProbability, LogProbability) {
        let distributions = || self.problem.distributions_iter();
        (
            LogProbability::product_down(distributions().map(|d| self.state.remaining_down(d))),
            LogProbability::product_up(distributions().map(|d| self.state.remaining_up(d))),
        )
    }

    /// Replaces the problem by what preprocessing left of it, and starts a new search state on
    /// it. The distributions keep the values that preprocessing left them, and so their mass.
    fn restructure_after_preprocess(&mut self, parameters: &SolverParameters) {
        let before = (
            self.problem.number_variables(),
            self.problem.number_clauses(),
            self.problem.number_distributions(),
        );
        let reduction = reduce(&self.problem, &self.state);
        self.problem = Arc::new(reduction.problem);
        self.state = SearchState::new(&self.problem, &self.labels);
        let max_probability = LogProbability::product_up(
            self.problem
                .distributions_iter()
                .map(|d| self.state.remaining_up(d)),
        );
        self.component_extractor
            .reset(&self.problem, &mut self.state, max_probability);
        self.propagator
            .reset(&mut self.state, self.problem.number_clauses());

        // Init the various structures
        self.branching_heuristic.init(&self.problem, &self.state);

        data_log!(
            "preprocessing",
            probability_in = self.preproc_in.map(|(down, _)| down.to_linear()),
            variables_before = before.0,
            clauses_before = before.1,
            distributions_before = before.2,
            variables_after = self.problem.number_variables(),
            clauses_after = self.problem.number_clauses(),
            distributions_after = self.problem.number_distributions(),
            elapsed_s = parameters.start.elapsed().as_secs_f64(),
        );
    }

    pub(crate) fn do_discrepancy_iteration(
        &mut self,
        discrepancy: usize,
        eps: f64,
        parameters: &SolverParameters,
    ) -> Solution {
        // An assignment of the original problem that preprocessing did not falsify is the values
        // it forced, a value of each distribution it left in no clause, and an assignment of the
        // reduced problem; so its mass is `preproc_in` times that of the reduced assignment, and
        // the bounds of the problem are `preproc_in` times those of the reduced one (see the
        // documentation of `compilation`).
        let result = self.pwmc(ComponentIndex(0), discrepancy, eps, parameters);
        self.last_complete = result.complete;
        let (in_down, in_up) = self.preproc_in.unwrap();
        let (lower, upper) = result.bounds;
        // The search returns the global bounds it stopped on, or tighter ones, in the problem
        // left by preprocessing (up to the rounding of the two computations)
        if let Some((stop_lower, stop_upper)) = self.stop_bounds {
            debug_assert!(stop_lower.ln() <= lower.ln() + 1e-9);
            debug_assert!(upper.ln() <= stop_upper.ln() + 1e-9);
        }
        Solution::new(in_down.mul_down(lower), in_up.mul_up(upper))
    }

    fn pwmc(
        &mut self,
        component: ComponentIndex,
        discrepancy: usize,
        eps: f64,
        parameters: &SolverParameters,
    ) -> SearchResult {
        if PEAK_ALLOC.current_usage_as_mb() as u64 >= parameters.memory_limit {
            self.cache.clear();
        }
        let cache_key = self.component_extractor[component].get_cache_key();
        self.statistics.cache_access();
        let mut cache_entry = self.cache.remove(&cache_key).unwrap_or_else(|| {
            self.statistics.cache_miss();
            let cache_key_index = self.cache_keys.len();
            if C {
                self.cache_keys.push(cache_key.clone());
            }
            CacheEntry::new(cache_key_index)
        });
        if cache_entry.distribution.is_none() {
            self.statistics.or_node();
            cache_entry.distribution = self.branching_heuristic.branch_on(
                &self.problem,
                &mut self.state,
                &self.component_extractor,
                component,
            );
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
            && (cache_entry.discrepancy < discrepancy || eps < cache_entry.epsilon)
            && !(stopping && cache_entry.discrepancy > 0);
        let mut complete = cache_entry.is_complete() || explore;
        if explore {
            let distribution = cache_entry.distribution.unwrap();
            // When compiling, the record of this exploration (see `CacheEntry`)
            let mut branches = vec![];
            let mut others = vec![];
            // The bounds of the sub-problem, built as in the documentation of `compilation`:
            // `lower` sums the values explored, `explored_upper` the upper bounds of the values
            // explored, and a value not explored counts its label times `other_mass`, the mass of
            // the other distributions
            let mut lower = LogProbability::ZERO;
            let mut explored_upper = LogProbability::ZERO;
            let other_mass = LogProbability::product_up(
                self.component_extractor
                    .component_distribution_iter(component)
                    .filter(|d| *d != distribution)
                    .map(|d| self.state.remaining_up(d)),
            );
            let values = self.problem[distribution]
                .iter_variables()
                .filter(|v| !self.state.is_fixed(*v))
                .collect::<Vec<VariableIndex>>();
            let labels = values
                .iter()
                .map(|v| self.state.label_up(*v))
                .collect::<Vec<LogProbability>>();
            // The upper bound when the values from `first` on are not explored
            let upper_from = |explored_upper: LogProbability, first: usize| {
                explored_upper.add_up(
                    LogProbability::sum_up(labels[first..].iter().copied()).mul_up(other_mass),
                )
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
                    && upper_from(explored_upper, explored).is_within(lower, eps)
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
                        let (forced_distribution_var, unconstrained_distribution_var) = if C {
                            self.forced_from_propagation()
                        } else {
                            (vec![], vec![])
                        };
                        let mut branch =
                            Branch::new(forced_distribution_var, unconstrained_distribution_var);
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
                            let mut masses_after = vec![LogProbability::ONE; sub_components.len()];
                            if parameters.stops_globally() {
                                for i in (0..sub_components.len().saturating_sub(1)).rev() {
                                    masses_after[i] = masses_after[i + 1].mul_up(
                                        self.component_extractor[sub_components[i + 1]]
                                            .max_probability(),
                                    );
                                }
                            }
                            for (i, sub_component) in sub_components.iter().copied().enumerate() {
                                let sub_mass =
                                    self.component_extractor[sub_component].max_probability();
                                if branch_lower.is_zero() {
                                    // The lower bound of the branch is already 0. The
                                    // sub-component is not explored, and its count is bounded
                                    // from above by its mass.
                                    branch_upper = branch_upper.mul_up(sub_mass);
                                    if C {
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
                                        lower_rest: lower,
                                        upper_rest: upper_from(explored_upper, explored + 1),
                                        lower_factor: if last {
                                            branch_lower
                                        } else {
                                            LogProbability::ZERO
                                        },
                                        upper_factor: branch_upper.mul_up(masses_after[i]),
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
                                branch_lower = branch_lower.mul_down(sub_solution.bounds.0);
                                branch_upper = branch_upper.mul_up(sub_solution.bounds.1);
                                if C {
                                    branch.children_keys.push(sub_solution.cache_index);
                                }
                            }
                        }
                        if C {
                            branch.in_lower = !branch_lower.is_zero();
                            branch.in_upper = !branch_upper.is_zero();
                            if branch.in_upper {
                                branches.push(ValueRecord::Explored(branch));
                            }
                        }
                        lower = lower.add_down(branch_lower);
                        explored_upper = explored_upper.add_up(branch_upper);
                        self.restore();
                    }
                }
                self.restore();
                explored += 1;
                if parameters.stops_globally() && !self.stopped {
                    let (global_lower, global_upper) =
                        global_bounds(&self.frames, lower, upper_from(explored_upper, explored));
                    if global_upper.is_within(global_lower, parameters.epsilon) {
                        self.stopped = true;
                        self.stop_bounds = Some((global_lower, global_upper));
                    }
                }
            }
            let upper = upper_from(explored_upper, explored);
            // The values not explored are counted as models in the upper bound, with any value
            // of the other distributions of the sub-problem
            if C && explored < values.len() {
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
            if interrupted && cache_entry.discrepancy > 0 {
                let bounds = (lower, upper);
                let mut cache_index = cache_entry.cache_key_index;
                if C {
                    cache_index = self.cache_keys.len();
                    self.cache_keys.push(cache_key.clone());
                    let mut record = CacheEntry::new(cache_index);
                    record.bounds = bounds;
                    record.branches = branches;
                    record.others = others;
                    self.cut_explorations.insert(cache_index, record);
                }
                self.cache.insert(cache_key, cache_entry);
                return SearchResult {
                    bounds,
                    cache_index,
                    complete,
                };
            }
            cache_entry.discrepancy = discrepancy;
            cache_entry.epsilon = eps;
            cache_entry.bounds = (lower, upper);
            cache_entry.branches = branches;
            cache_entry.others = others;
        }
        let result = SearchResult {
            bounds: cache_entry.bounds,
            cache_index: cache_entry.cache_key_index,
            complete,
        };
        if complete {
            cache_entry.completed();
        }
        self.cache.insert(cache_key, cache_entry);
        result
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

impl<const S: bool, const C: bool> Solver<S, C> {
    /// The circuits of the problem: the lower-bound circuit, and the upper-bound one if the search
    /// did not explore the whole problem (it was stopped by the time limit, the epsilon or the
    /// discrepancy). When it did, the lower-bound circuit is exact. See [`crate::compilation`] for
    /// how the two are built.
    pub(crate) fn compile(
        &mut self,
        parameters: &SolverParameters,
    ) -> (ArithmeticCircuit, Option<ArithmeticCircuit>) {
        self.state.save_state();
        // Preprocessing that finds the formula unsatisfiable leaves nothing to reduce: the
        // circuit is empty, of value 0 whatever the weights
        if self.preprocess().is_some() {
            return (ArithmeticCircuit::default(), None);
        }
        // Create the DAC and add elements from the preprocessing
        let forced_by_propagation = self.forced_from_propagation();
        self.restructure_after_preprocess(parameters);
        // Perform the actual search that will fill the cache
        if self.problem.number_clauses() == 0 {
            return (self.build_ac(&forced_by_propagation, false), None);
        }
        if !parameters.lds {
            let sol = self.do_discrepancy_iteration(usize::MAX, parameters.epsilon, parameters);
            self.statistics.peak_memory(PEAK_ALLOC.peak_usage_as_mb());
            self.statistics.lower_bound(sol.bounds().0);
            self.statistics.upper_bound(sol.bounds().1);
            self.statistics.log_search(parameters.start.elapsed());
            self.circuits(&forced_by_propagation)
        } else {
            // As the search, keeps the circuits of the last iteration that ended within the time
            // limit (or of the first one)
            let mut discrepancy = 1;
            let mut last = None;
            loop {
                let solution = self.do_discrepancy_iteration(discrepancy, 0.0, parameters);
                if parameters.start.elapsed().as_secs() < parameters.timeout || last.is_none() {
                    last = Some((solution, self.circuits(&forced_by_propagation)));
                }
                let (sol, _) = last.as_ref().unwrap();
                if parameters.start.elapsed().as_secs() >= parameters.timeout
                    || self.last_complete
                    || sol.has_converged(parameters.epsilon)
                {
                    let (sol, circuits) = last.unwrap();
                    self.statistics.peak_memory(PEAK_ALLOC.peak_usage_as_mb());
                    self.statistics.lower_bound(sol.bounds().0);
                    self.statistics.upper_bound(sol.bounds().1);
                    self.statistics.log_search(parameters.start.elapsed());
                    return circuits;
                }
                discrepancy += 1;
            }
        }
    }

    /// The circuits of the last iteration of the search: the lower-bound one, and the upper-bound
    /// one if the iteration did not explore the whole problem
    fn circuits(
        &self,
        forced_by_propagation: &(Vec<DistributionChoice>, Vec<UnconstrainedDistribution>),
    ) -> (ArithmeticCircuit, Option<ArithmeticCircuit>) {
        let lower = self.build_ac(forced_by_propagation, false);
        let upper = (!self.last_complete).then(|| self.build_ac(forced_by_propagation, true));
        (lower, upper)
    }

    /// The lower-bound circuit of the cache, or its upper-bound one if `upper`. At the root, the
    /// values that preprocessing forced and the distributions it left in no clause multiply the
    /// circuit of the search.
    fn build_ac(
        &self,
        forced_by_propagation: &(Vec<DistributionChoice>, Vec<UnconstrainedDistribution>),
        upper: bool,
    ) -> ArithmeticCircuit {
        let mut dac = ArithmeticCircuit::new();

        let has_node_search = self
            .cache
            .contains_key(&self.component_extractor[ComponentIndex(0)].get_cache_key());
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
    fn explore_cache(
        &self,
        dac: &mut ArithmeticCircuit,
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
            .branches
            .iter()
            .filter(|record| record.counts_in(upper))
            .collect::<Vec<&ValueRecord>>();
        let sum_node = dac.sum_node(records.len());
        for (i, record) in records.into_iter().enumerate() {
            let id = match record {
                // The value, with any value of the other distributions
                ValueRecord::Unexplored(leaf) => {
                    let prod_node = dac.prod_node(1 + current.others.len());
                    let mut child_id = prod_node.input_start();
                    let id = dac.leaf(leaf);
                    dac.add_input(child_id, id);
                    for values in current.others.iter() {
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

    /// Returns the choices (i.e., assignments to the distributions) made during the propagation as
    /// well as the distributions that are not constrained anymore.
    /// A choice for a distribution is a pair (d, i) = (DistributionIndex, usize) that indicates that
    /// the i-th value of disitribution d is true.
    /// An unconstrained distribution is a pair (d, v) = (DistributionIndex, Vec<usize>) that
    /// indicates that distribution d does not appear in any clauses and its values in v are not
    /// set yet.
    fn forced_from_propagation(
        &mut self,
    ) -> (Vec<DistributionChoice>, Vec<UnconstrainedDistribution>) {
        let mut forced_distribution_variables: Vec<DistributionChoice> = vec![];
        let mut unconstrained_distribution_variables: Vec<UnconstrainedDistribution> = vec![];

        if self.propagator.has_assignments(&self.state)
            || self.propagator.has_unconstrained_distribution()
        {
            // First, we look at the assignments
            for literal in self.propagator.assignments_iter(&self.state) {
                let variable = literal.to_variable();
                // Only take probabilistic variables set to true. A value of weight 1 is kept too:
                // the circuit may be evaluated for other weights (learning).
                if self.problem[variable].is_probabilitic() && literal.is_positive() {
                    forced_distribution_variables.push(Leaf::of(&self.problem, variable));
                }
            }

            // Then, for each distribution that the propagation left in no clause, the sum of its
            // remaining values. It is added even when its value is 1 (no value removed and weights
            // that sum to 1), so that the circuit has a leaf of every distribution in every model
            // and is right for any weights (see the documentation of `ac`): the sum is built once
            // per set of values.
            for distribution in self.propagator.unconstrained_distributions_iter() {
                let values = self.problem[distribution]
                    .iter_variables()
                    .filter(|v| !self.state.is_fixed(*v))
                    .map(|v| Leaf::of(&self.problem, v))
                    .collect::<Vec<Leaf>>();
                unconstrained_distribution_variables.push(values);
            }
        }
        (
            forced_distribution_variables,
            unconstrained_distribution_variables,
        )
    }
}

/// A sub-problem $C_j$ being explored, as the global bounds see it (see the module documentation of
/// `search`): its bounds are `lower_rest + lower_factor * l` and `upper_rest + upper_factor * u`,
/// with $[l, u]$ the bounds of the sub-component $C_{j+1}$ being explored in the branch in
/// progress.
struct Frame {
    /// $R^\ell_j$: the lower bound of the values finished, rounded down
    lower_rest: LogProbability,
    /// $R^u_j$: the upper bound of the values finished and of those not explored yet, rounded up
    upper_rest: LogProbability,
    /// $P^\ell_j$: the propagated mass of the branch times the lower bounds of the sub-components
    /// explored before $C_{j+1}$, and 0 if some are not reached yet; rounded down
    lower_factor: LogProbability,
    /// $P^u_j$: the propagated mass of the branch times the upper bounds of the sub-components
    /// explored before $C_{j+1}$ and the mass of those not reached yet; rounded up
    upper_factor: LogProbability,
}

/// The bounds of the root from those of the deepest sub-problem being explored, `lower` and
/// `upper`, going up `frames` (the root first): at each frame,
/// $\ell \leftarrow R^\ell_j + P^\ell_j \ell$ and $u \leftarrow R^u_j + P^u_j u$, rounded down
/// and up.
fn global_bounds(
    frames: &[Frame],
    lower: LogProbability,
    upper: LogProbability,
) -> (LogProbability, LogProbability) {
    frames
        .iter()
        .rev()
        .fold((lower, upper), |(lower, upper), frame| {
            (
                frame
                    .lower_rest
                    .add_down(frame.lower_factor.mul_down(lower)),
                frame.upper_rest.add_up(frame.upper_factor.mul_up(upper)),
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

/// An entry in the cache for the search. It contains the bounds computed when the sub-problem was
/// explored as well as various informations used by the solvers.
#[derive(Clone)]
pub(crate) struct CacheEntry {
    /// The current bounds on the count of the sub-problem, rounded down and up
    bounds: (LogProbability, LogProbability),
    /// Maximum discrepancy used for that node
    discrepancy: usize,
    /// The epsilon of the last exploration of the sub-problem (infinite before the first)
    epsilon: f64,
    /// The distribution on which to branch in this problem
    distribution: Option<DistributionIndex>,
    /// When compiling, what the last exploration found for each value of `distribution`, in the
    /// order they were explored. The values whose propagation failed, and the explored values
    /// with an upper bound of 0, are not recorded.
    branches: Vec<ValueRecord>,
    /// When compiling and a value was not explored, the remaining values of each other
    /// distribution of the sub-problem
    others: Vec<Vec<Leaf>>,
    cache_key_index: usize,
    complete: bool,
}

impl CacheEntry {
    /// The entry of a sub-problem not explored yet, at the index `cache_key_index` of the keys
    pub(crate) fn new(cache_key_index: usize) -> Self {
        Self {
            bounds: (LogProbability::ZERO, LogProbability::ZERO),
            discrepancy: 0,
            epsilon: f64::INFINITY,
            distribution: None,
            branches: vec![],
            others: vec![],
            cache_key_index,
            complete: false,
        }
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

struct SearchResult {
    bounds: (LogProbability, LogProbability),
    cache_index: usize,
    complete: bool,
}

pub(crate) struct SolverParameters {
    /// Memory limit for the solving, in megabytes. When reached, the cache is cleared. Note that
    /// this parameter should not be used for compilation.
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

pub(crate) enum GenericSolver {
    Search(Solver<false, false>),
    LogSearch(Solver<true, false>),
    Compiler(Solver<false, true>),
    LogCompiler(Solver<true, true>),
}

/// The solver of `problem`, its values labelled by `labels`, for the given caching, heuristic and
/// mode, with a new search state. Statistics are collected only if `statistics`.
pub(crate) fn generic_solver(
    problem: Arc<Problem>,
    labels: &Labels<LogProbability>,
    caching: Caching,
    branching: Branching,
    compile: bool,
    statistics: bool,
) -> GenericSolver {
    let mut state = SearchState::new(&problem, labels);
    let propagator = Propagator::new(&mut state);
    let component_extractor =
        ComponentExtractor::new(&problem, CachingScheme::new(caching), &mut state);
    let labels = labels.clone();
    let branching: Box<dyn BranchingDecision> = match branching {
        Branching::MinInDegree => Box::<MinInDegree>::default(),
        Branching::MinOutDegree => Box::<MinOutDegree>::default(),
        Branching::MinDomain => Box::<MinDomain>::default(),
        Branching::MinMaxOccurrences => Box::<MinMaxOccurrences>::default(),
    };
    if !compile && !statistics {
        let solver = Solver::<false, false>::new(
            problem,
            labels,
            state,
            component_extractor,
            branching,
            propagator,
        );
        GenericSolver::Search(solver)
    } else if !compile && statistics {
        let solver = Solver::<true, false>::new(
            problem,
            labels,
            state,
            component_extractor,
            branching,
            propagator,
        );
        GenericSolver::LogSearch(solver)
    } else if compile && !statistics {
        let solver = Solver::<false, true>::new(
            problem,
            labels,
            state,
            component_extractor,
            branching,
            propagator,
        );
        GenericSolver::Compiler(solver)
    } else {
        let solver = Solver::<true, true>::new(
            problem,
            labels,
            state,
            component_extractor,
            branching,
            propagator,
        );
        GenericSolver::LogCompiler(solver)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
