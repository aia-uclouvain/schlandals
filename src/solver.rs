use crate::search_state::SearchState;
use rustc_hash::FxHashMap;
use search_trail::SaveAndRestore;
use std::sync::Arc;

use crate::ac::ArithmeticCircuit;
use crate::ac::circuit::{Leaf, NodeIndex};
use crate::branching::{
    BranchingDecision, MinDomain, MinInDegree, MinMaxOccurrences, MinOutDegree,
};
use crate::caching::CacheKey;
use crate::common::*;
use crate::components::{ComponentExtractor, ComponentIndex};
use crate::diagnostics::data_log;
use crate::logger::Logger;
use crate::logger::PEAK_ALLOC;
use crate::modelling::index::{DistributionIndex, VariableIndex};
use crate::modelling::problem::Problem;
use crate::preprocess::{Preprocessor, reduce};
use crate::propagator::Propagator;
use malachite::rational::Rational;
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
    /// Mass of all the assignments of the problem, before preprocessing
    total_mass: Option<Rational>,
    /// Product of the weights of the values that preprocessing set to true, and of the remaining
    /// mass of the distributions that it left in no clause
    preproc_in: Option<Rational>,
    /// Mass of the assignments that preprocessing found to falsify the formula
    preproc_out: Option<Rational>,
    /// Whether the last discrepancy iteration explored the whole problem
    last_complete: bool,
    /// The caches present in the cache. Used during compilation to reconstruct the AC from the
    /// cache (follow the children of a node)
    cache_keys: Vec<CacheKey>,
}

impl<const S: bool, const C: bool> Solver<S, C> {
    pub(crate) fn new(
        problem: Arc<Problem>,
        state: SearchState,
        component_extractor: ComponentExtractor,
        branching_heuristic: Box<dyn BranchingDecision>,
        propagator: Propagator,
    ) -> Self {
        Self {
            problem,
            state,
            component_extractor,
            branching_heuristic,
            propagator,
            cache: FxHashMap::default(),
            statistics: Logger::default(),
            total_mass: None,
            preproc_in: None,
            preproc_out: None,
            last_complete: true,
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
        let max = self
            .problem
            .distributions_iter()
            .map(|d| rational(self.state.remaining(d)))
            .product::<Rational>();
        self.state.save_state();
        if let Some(sol) = self.preprocess(&max) {
            self.statistics.log_search(parameters.start.elapsed());
            return sol;
        }
        self.restructure_after_preprocess(parameters);

        if self.problem.number_clauses() == 0 {
            let p = max - self.preproc_out.clone().unwrap();
            return Solution::new(p.clone(), p);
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
                if parameters.start.elapsed().as_secs() >= parameters.timeout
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

    /// Preprocess the problem, if the problem is solved during the preprocess, return a solution.
    /// Returns None otherwise
    fn preprocess(&mut self, max: &Rational) -> Option<Solution> {
        self.propagator.init(self.problem.number_clauses());
        let mut preprocessor = Preprocessor::new(
            &self.problem,
            &mut self.state,
            &mut self.propagator,
            &mut self.component_extractor,
        );
        let preproc = preprocessor.preprocess();
        if preproc.is_none() {
            return Some(Solution::new(rational(0.0), rational(0.0)));
        }
        self.preproc_in = Some(preproc.unwrap());
        let max_after_preproc = self
            .problem
            .distributions_iter()
            .map(|d| rational(self.state.remaining(d)))
            .product::<Rational>();
        self.total_mass = Some(max.clone());
        self.preproc_out = Some(max - max_after_preproc);
        None
    }

    /// Replaces the problem by what preprocessing left of it, and starts a new search state on
    /// it. The distributions keep the mass that preprocessing left them.
    fn restructure_after_preprocess(&mut self, parameters: &SolverParameters) {
        let before = (
            self.problem.number_variables(),
            self.problem.number_clauses(),
            self.problem.number_distributions(),
        );
        let reduction = reduce(&self.problem, &self.state);
        let distribution_max = reduction
            .old_distributions
            .iter()
            .map(|d| rational(self.state.remaining(*d)))
            .collect::<Vec<Rational>>();
        self.problem = Arc::new(reduction.problem);
        self.state = SearchState::new(&self.problem);
        for (id, distribution) in self.problem.distributions_iter().enumerate() {
            self.state
                .set_remaining(distribution, distribution_max[id].clone());
        }
        let max_probability = distribution_max.iter().product::<Rational>();
        self.component_extractor
            .reset(&self.problem, &mut self.state, max_probability);
        self.propagator
            .reset(&mut self.state, self.problem.number_clauses());

        // Init the various structures
        self.branching_heuristic.init(&self.problem, &self.state);

        data_log!(
            "preprocessing",
            probability_in = self.preproc_in.as_ref().map(rational_to_f64),
            probability_out = self.preproc_out.as_ref().map(rational_to_f64),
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
        // The search found the mass `p_in` of models and `p_out` of non-models of the reduced
        // problem. An assignment of the original problem that preprocessing did not falsify is the
        // values it forced, a value of each distribution it left in no clause, and an assignment
        // of the reduced problem; so its mass is `preproc_in` times that of the reduced
        // assignment. Hence lb = preproc_in * p_in and, the non-models being those preprocessing
        // found and the extensions of the reduced ones,
        // ub = total_mass - (preproc_out + preproc_in * p_out).
        let result = self.pwmc(ComponentIndex(0), discrepancy, eps, parameters);
        self.last_complete = result.complete;
        let preproc_in = self.preproc_in.clone().unwrap();
        let lb = result.bounds.0 * &preproc_in;
        let ub = self.total_mass.clone().unwrap()
            - (self.preproc_out.clone().unwrap() + result.bounds.1 * preproc_in);
        Solution::new(lb, ub)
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
        // complete if it was explored completely, or until the new exploration stops.
        let explore = !cache_entry.is_complete()
            && (cache_entry.discrepancy < discrepancy || eps < cache_entry.epsilon);
        let mut complete = cache_entry.is_complete() || explore;
        if explore {
            let mut new_p_in = rational(0.0);
            let mut new_p_out = rational(0.0);
            let distribution = cache_entry.distribution.unwrap();
            // The circuit records only the last exploration of the sub-problem
            if C {
                cache_entry.branches.clear();
                cache_entry.others.clear();
            }
            let unsat_factor = self
                .component_extractor
                .component_distribution_iter(component)
                .filter(|d| *d != distribution)
                .map(|d| rational(self.state.remaining(d)))
                .product::<Rational>();
            let max_probability = self
                .component_extractor
                .component_distribution_iter(component)
                .map(|d| rational(self.state.remaining(d)))
                .product::<Rational>();
            let values = self.problem[distribution]
                .iter_variables()
                .filter(|v| !self.state.is_fixed(*v))
                .collect::<Vec<VariableIndex>>();
            // The number of values explored, in order
            let mut explored = 0;
            for variable in values.iter().copied() {
                if parameters.start.elapsed().as_secs() >= parameters.timeout
                    || explored == discrepancy
                {
                    complete = false;
                    break;
                }
                if parameters.approx_subproblems {
                    let ub = max_probability.clone() - new_p_out.clone();
                    let lb = new_p_in.clone();
                    if ub <= lb * rational((1.0 + eps) * (1.0 + eps)) {
                        complete = false;
                        break;
                    }
                }
                let v_weight = self.problem[variable].weight().unwrap();
                self.state.save_state();
                match self.propagator.propagate_variable(
                    variable,
                    true,
                    &self.problem,
                    &mut self.state,
                    component,
                    &mut self.component_extractor,
                ) {
                    Err(_) => {
                        self.statistics.unsat();
                        new_p_out += v_weight * unsat_factor.clone();
                    }
                    Ok(_) => {
                        let p = self.propagator.get_propagation_prob();
                        let removed = unsat_factor.clone()
                            - self
                                .component_extractor
                                .component_distribution_iter(component)
                                .filter(|d| *d != distribution)
                                .map(|d| rational(self.state.remaining(d)))
                                .product::<Rational>();
                        new_p_out += removed * v_weight;

                        // Decomposing into independent components. `prod_p_in` is the product
                        // of their lower bounds, `prod_p_out` that of their upper bounds.
                        let mut prod_p_in = rational(1.0);
                        let mut prod_p_out = rational(1.0);
                        let prod_maximum_probability = self
                            .component_extractor
                            .component_distribution_iter(component)
                            .filter(|d| self.state.is_constrained(*d))
                            .map(|d| rational(self.state.remaining(d)))
                            .product::<Rational>();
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
                            for sub_component in
                                self.component_extractor.components_iter(&self.state)
                            {
                                let sub_maximum_probability =
                                    self.component_extractor[sub_component].max_probability();
                                if prod_p_in == 0.0 {
                                    // The lower bound of the branch is already 0. The
                                    // sub-component is not explored, and its count is bounded
                                    // from above by its mass.
                                    prod_p_out *= sub_maximum_probability;
                                    if C {
                                        branch
                                            .unexplored
                                            .extend(self.distribution_leaves(sub_component, None));
                                    }
                                    continue;
                                }
                                let sub_solution = self.pwmc(
                                    sub_component,
                                    discrepancy - explored,
                                    new_eps,
                                    parameters,
                                );
                                if !sub_solution.complete {
                                    complete = false;
                                }
                                prod_p_in *= &sub_solution.bounds.0;
                                prod_p_out *= sub_maximum_probability - &sub_solution.bounds.1;
                                if C {
                                    branch.children_keys.push(sub_solution.cache_index);
                                }
                            }
                        }
                        if C {
                            branch.in_lower = prod_p_in > 0.0;
                            branch.in_upper = prod_p_out > 0.0;
                            if branch.in_upper {
                                cache_entry.branches.push(ValueRecord::Explored(branch));
                            }
                        }
                        prod_p_out = prod_maximum_probability - prod_p_out;
                        new_p_in += prod_p_in * &p;
                        new_p_out += prod_p_out * &p;
                        self.restore();
                    }
                }
                self.restore();
                explored += 1;
            }
            // The values not explored are counted as models in the upper bound, with any value
            // of the other distributions of the sub-problem
            if C && explored < values.len() {
                for variable in values[explored..].iter().copied() {
                    cache_entry
                        .branches
                        .push(ValueRecord::Unexplored(Leaf::of(&self.problem, variable)));
                }
                cache_entry.others = self.distribution_leaves(component, Some(distribution));
            }
            cache_entry.discrepancy = discrepancy;
            cache_entry.epsilon = eps;
            cache_entry.bounds = (new_p_in, new_p_out);
        }
        let result = SearchResult {
            bounds: cache_entry.bounds.clone(),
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
        let max = self
            .problem
            .distributions_iter()
            .map(|d| rational(self.state.remaining(d)))
            .product::<Rational>();
        self.state.save_state();
        // Preprocessing that finds the formula unsatisfiable leaves nothing to reduce: the
        // circuit is empty, of value 0 whatever the weights
        if self.preprocess(&max).is_some() {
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
        let current = self.cache.get(&self.cache_keys[cache_key_index]).unwrap();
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
    /// The current bounds on the sub-problem
    bounds: Bounds,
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
            bounds: (rational(0.0), rational(0.0)),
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
    bounds: (Rational, Rational),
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

/// The solver for the given heuristic and mode. Statistics are collected only if `statistics`.
pub(crate) fn generic_solver(
    problem: Arc<Problem>,
    state: SearchState,
    component_extractor: ComponentExtractor,
    propagator: Propagator,
    branching: Branching,
    compile: bool,
    statistics: bool,
) -> GenericSolver {
    let branching: Box<dyn BranchingDecision> = match branching {
        Branching::MinInDegree => Box::<MinInDegree>::default(),
        Branching::MinOutDegree => Box::<MinOutDegree>::default(),
        Branching::MinDomain => Box::<MinDomain>::default(),
        Branching::MinMaxOccurrences => Box::<MinMaxOccurrences>::default(),
    };
    if !compile && !statistics {
        let solver =
            Solver::<false, false>::new(problem, state, component_extractor, branching, propagator);
        GenericSolver::Search(solver)
    } else if !compile && statistics {
        let solver =
            Solver::<true, false>::new(problem, state, component_extractor, branching, propagator);
        GenericSolver::LogSearch(solver)
    } else if compile && !statistics {
        let solver =
            Solver::<false, true>::new(problem, state, component_extractor, branching, propagator);
        GenericSolver::Compiler(solver)
    } else {
        let solver =
            Solver::<true, true>::new(problem, state, component_extractor, branching, propagator);
        GenericSolver::LogCompiler(solver)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
