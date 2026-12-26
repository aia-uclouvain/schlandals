//! The connected components of the active clauses, found by a depth-first search after each
//! propagation, with their cache keys.
//!
//! Two active clauses are connected when
//!     1. the head of one is in the body of the other (an edge of the implication graph, see
//!        `crate::search_state`), or
//!     2. they have unfixed values of the same distribution.
//!
//! The search goes through the variables rather than from clause to clause: a clause visited for
//! the first time visits its unfixed variables, and a variable visited for the first time adds
//! the active clauses in which it appears. Each variable is visited once, so the work is linear
//! in the occurrences of the component, where the edges of the implication graph can be
//! quadratic (a variable that is the head of $h$ clauses and in the body of $b$ clauses gives
//! $h \times b$ edges). This is how the component-caching model counters find the components,
//! from the occurrence lists of the variables (Thurley, "sharpSAT – Counting Models with Advanced
//! Component Caching and Implicit BCP", SAT 2006). The components are those of the rules above:
//!
//! - an existential variable $v$ adds its clauses only if it is the head of an active clause and
//!   in the body of another. Its edges join its heads $H$ to its bodies $B$, so they connect all
//!   of $H \cup B$ when neither is empty, and nothing otherwise: two bodies of $v$ without an
//!   active head are not connected through $v$;
//! - a probabilistic variable adds the active clauses of all the unfixed values of its
//!   distribution, the first time the distribution is met (rule 2, which also covers the edges
//!   through a probabilistic head).
//!
//! During the search, the hash of each component is computed too: a XOR of the random bit strings
//! of its clauses and variables, drawn when the problem is created.
//!
//! # Equivalent existential variables in the keys
//!
//! An implication $u \rightarrow v$ is an active clause whose only unfixed literals are an
//! existential body variable $u$ and an existential head $v$ (on a graph, $v \leftarrow u, e$ once
//! the edge $e$ is present). Two variables with implications both ways are equivalent, and the
//! classes are the transitive closure of these pairs (directed cycles longer than two are not
//! detected). A clause is internal when its head and one of its unfixed body variables are in one
//! class: the equivalences satisfy it. An existential variable is external when it is in a
//! clause that is not internal.
//!
//! When a component has two equivalent variables, its key leaves out its internal clauses, and
//! replaces each existential variable of the other clauses by the label of its class: its
//! smallest anchored external member, if it has one, else its smallest external member, where an
//! anchored variable is in a clause that is not internal and has an unfixed probabilistic
//! variable. The key lists the probabilistic variables and the labels, the clauses unchanged by
//! the labels as before, and the others written out with their labels. Two sub-problems that
//! differ only by parts tied up by equivalences get the same key: on a graph, by how the decided
//! edges join the nodes not reached, or by which targets of a query are left in the class of a
//! node of the frontier (the anchored labels are the nodes of the frontier, whatever the targets).
//!
//! This is sound. Let $N$ be the clauses that are not internal, $I$ the internal ones, $Eq$ the
//! equalities of the classes, and $N[r]$ the clauses $N$ with each existential variable replaced
//! by the label of its class.
//!
//! 1. $I$ implies $Eq$: the two implications of each equivalent pair are clauses of $I$, so $I$
//!    makes the pair equal, and the classes by transitivity.
//! 2. $Eq$ implies $I$: each internal clause has its head equal to one of its body variables.
//! 3. So the clauses are equivalent to $N \wedge Eq$, and to $N[r] \wedge Eq$: under $Eq$, each
//!    variable has the value of its label.
//! 4. A model of the probabilistic variables extends to the existential ones in $N[r] \wedge Eq$
//!    if and only if it extends in $N[r]$: a model of $N[r]$ gives its value to each label, the
//!    other members of the class take it, which satisfies $Eq$, and they are in no clause of
//!    $N[r]$. The classes with no external member are in no clause of $N$ at all.
//!
//! So the count of the component depends only on $N[r]$ and on its distributions, which the key
//! gives: the written-out clauses directly; an unchanged clause by its index if it is modified;
//! an unmodified clause, which has all its literals, is in $N$ exactly when its variables are in
//! the key (two of them, as distinct labels, are not in one class, so it is not internal). If no
//! clause is changed by the labels, the key is the one of the component without the parts left
//! out, so it is shared with the sub-problems where these parts were never there. The
//! equivalences are computed from the active clauses each time a key is made, so they need no
//! undo.

use crate::caching::*;
use crate::modelling::index::{ClauseIndex, DistributionIndex, VariableIndex};
use crate::modelling::problem::Problem;
use crate::search_state::SearchState;
use crate::semiring::OrderedSemiring;
use rustc_hash::FxHashSet;
use search_trail::{ReversibleUsize, UsizeManager};

/// Abstraction used as a typesafe way of retrieving a `Component`
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ComponentIndex(pub(crate) usize);

/// This structure is an extractor of component that works by doing a DFS on the component to
/// extract sub-components. It keeps all the `ClauseIndex` in a single vector (the `clauses`
/// vector) and maintain the property that all the clauses of a component are in a contiguous
/// part of the vectors. The components can then be identified by two usize
///     1. The index of the first clause in the component
///     2. The size of the component
///
/// A second vector, `positions`, is used to keep track of the position of each clause in `clauses`
/// (since they are swapped from their initial position).
/// For instance let us assume that we have two components, the `clauses` vector might looks like
/// [0, 2, 4, 1 | 5, 7 ] (the | is the separation between the two components, and integers
/// represent the clauses).
/// If now the first component is split in two, the clauses are moved in the sub-vectors spanning the
/// first four indexes. Thus (assuming 0 and 1 are in the same component and 2 and 4 in another),
/// this is a valid representation of the new vector [0, 1 | 2, 4 | 5, 7] while this is not
/// [2, 4 | 5, 7 | 0, 1].
pub(crate) struct ComponentExtractor<S> {
    /// The vector containing the clauses. All clauses in a component are in a contiguous part of this
    /// vector
    clauses: Vec<ClauseIndex>,
    /// The vector mapping for each `ClauseIndex` its position in `clauses`
    clause_positions: Vec<usize>,
    /// Holds the components computed by the extractor during the search
    components: Vec<Component<S>>,
    /// The index of the first component of the current node in the search tree
    base: ReversibleUsize,
    /// The first index which is not a component of the current node in the search tree
    limit: ReversibleUsize,
    /// For each variable, the last detection that visited it: it is visited in the current one
    /// when this is `epoch`, so the marks are cleared in $O(1)$ at each detection
    seen_var: Vec<u32>,
    /// The number of the current detection
    epoch: u32,
    /// Vector to store the distributions of each component. As for the clause, a distribution can be in only one component at a time
    distributions: Vec<DistributionIndex>,
    /// Vector to store the position of each distribution in the vector
    distribution_positions: Vec<usize>,
    /// Stack for clause to process during exploration
    exploration_stack: Vec<ClauseIndex>,
    caching_scheme: CachingScheme<S>,
    clauses_cache: Vec<ClauseIndex>,
    variables_cache: Vec<VariableIndex>,
    /// The values set to false of the distributions of the component being explored
    removed_cache: Vec<VariableIndex>,
    /// The implications (u, v), u -> v, of the component being explored
    implications: Vec<(VariableIndex, VariableIndex)>,
    /// The union-find of the equivalent variables, the identity outside a key made with them
    class_parent: Vec<usize>,
    /// The variables whose `class_parent` changed, to reset it
    class_touched: Vec<usize>,
    /// For each variable, the last detection in which it was found external
    external: Vec<u32>,
    /// For each variable, the last detection in which it was found anchored
    anchored: Vec<u32>,
    /// For each class representative, the last detection in which its class was labelled, and its
    /// label then
    labelled: Vec<u32>,
    class_label: Vec<VariableIndex>,
    /// For each clause, the last detection in which it was found internal
    internal: Vec<u32>,
}

/// The implication u -> v of `clause` if its only unfixed literals are an existential body
/// variable u and an existential head v (see the module documentation)
fn implication<S: OrderedSemiring>(
    g: &Problem,
    state: &SearchState<S>,
    clause: ClauseIndex,
) -> Option<(VariableIndex, VariableIndex)> {
    let (mut head, mut body, mut unfixed) = (None, None, 0);
    for literal in g[clause].iter() {
        let variable = literal.to_variable();
        if state.is_fixed(variable) {
            continue;
        }
        unfixed += 1;
        if unfixed > 2 || g[variable].is_probabilitic() {
            return None;
        }
        if literal.is_positive() {
            head = Some(variable);
        } else {
            body = Some(variable);
        }
    }
    Some((body?, head?))
}

/// A Component is identified by two integers. The first is the index in the vector of clauses at
/// which the component starts, and the second is the size of the component.
pub(crate) struct Component<S> {
    /// First index of the component
    start: usize,
    /// Size of the component
    size: usize,
    /// First index of the distribution
    distribution_start: usize,
    /// Number of distribution in the component
    number_distribution: usize,
    /// The mass of the sub-problem represented by the component, rounded up: the $\otimes$ of the
    /// remaining masses of its distributions, an upper bound on its count
    mass: S,
    /// Representation of the component for hash
    key: CacheKey,
}

impl<S> Component<S> {
    /// The mass of the component, rounded up: an upper bound on its count
    pub(crate) fn mass(&self) -> &S {
        &self.mass
    }

    pub(crate) fn get_cache_key(&self) -> CacheKey {
        self.key.clone()
    }
}

impl<S: OrderedSemiring> ComponentExtractor<S> {
    /// Creates a new component extractor for the problem `g`: a single root component, holding
    /// every clause and distribution, of mass the $\otimes$ of the remaining masses of the
    /// distributions, rounded up
    pub(crate) fn new(
        g: &Problem,
        caching_scheme: CachingScheme<S>,
        state: &mut SearchState<S>,
    ) -> Self {
        let mut extractor = Self {
            clauses: vec![],
            clause_positions: vec![],
            components: vec![],
            base: state.trail_mut().manage_usize(0),
            limit: state.trail_mut().manage_usize(1),
            seen_var: vec![],
            epoch: 1,
            distributions: vec![],
            distribution_positions: vec![],
            exploration_stack: vec![],
            caching_scheme,
            clauses_cache: vec![],
            variables_cache: vec![],
            removed_cache: vec![],
            implications: vec![],
            class_parent: (0..g.number_variables()).collect(),
            class_touched: vec![],
            external: vec![0; g.number_variables()],
            anchored: vec![0; g.number_variables()],
            labelled: vec![0; g.number_variables()],
            class_label: vec![VariableIndex(0); g.number_variables()],
            internal: vec![0; g.number_clauses()],
        };
        let mass = S::product_up(
            g.distributions_iter()
                .map(|d| state.remaining_up(d).clone()),
        );
        extractor.reset_layout(g, mass);
        extractor
            .caching_scheme
            .init(g.number_clauses(), g.number_variables());
        extractor
    }

    /// A single root component holding every clause and distribution of `g`
    fn reset_layout(&mut self, g: &Problem, mass: S) {
        self.clauses = (0..g.number_clauses()).map(ClauseIndex).collect();
        self.clause_positions = (0..g.number_clauses()).collect();
        self.distributions = (0..g.number_distributions())
            .map(DistributionIndex)
            .collect();
        self.distribution_positions = (0..g.number_distributions()).collect();
        self.seen_var = vec![0; g.number_variables()];
        self.external = vec![0; g.number_variables()];
        self.anchored = vec![0; g.number_variables()];
        self.labelled = vec![0; g.number_variables()];
        self.internal = vec![0; g.number_clauses()];
        self.epoch = 1;
        self.components = vec![Component {
            start: 0,
            size: g.number_clauses(),
            distribution_start: 0,
            number_distribution: g.number_distributions(),
            mass,
            key: CacheKey::default(),
        }];
    }

    /// Returns true if and only if:
    ///     1. The clause is constrained
    ///     2. It is part of the current component being splitted in sub-components
    ///     3. It has not yet been added to the component
    fn is_node_visitable(
        &self,
        clause: ClauseIndex,
        comp_start: usize,
        comp_size: &usize,
        state: &SearchState<S>,
    ) -> bool {
        // if the clause has already been visited, then its position in the component must
        // be between [start..(start + size)].
        let clause_pos = self.clause_positions[clause.0];
        state.is_active(clause)
            && !(comp_start <= clause_pos && clause_pos < (comp_start + *comp_size))
    }

    /// Returns true if the distribution has not yet been visited during the component exploration
    fn is_distribution_visitable(
        &self,
        distribution: DistributionIndex,
        distribution_start: usize,
        distribution_size: &usize,
    ) -> bool {
        let distribution_pos = self.distribution_positions[distribution.0];
        !(distribution_start <= distribution_pos
            && distribution_pos < (distribution_start + *distribution_size))
    }

    /// Adds the clauses of the exploration stack to the component, and through their variables
    /// the clauses connected to them (see the module documentation). A clause that is inactive
    /// or already in the component is skipped.
    // Too many arguments: reworked when the component state is separated from the problem.
    #[allow(clippy::too_many_arguments)]
    fn explore_component(
        &mut self,
        g: &Problem,
        comp_start: usize,
        comp_size: &mut usize,
        comp_distribution_start: usize,
        comp_number_distribution: &mut usize,
        hash: &mut u64,
        mass: &mut S,
        state: &SearchState<S>,
    ) {
        while let Some(clause) = self.exploration_stack.pop() {
            if self.is_node_visitable(clause, comp_start, comp_size, state) {
                *hash ^= g[clause].hash();
                if state.is_modified(clause) {
                    self.clauses_cache.push(clause);
                }
                self.implications.extend(implication(g, state, clause));
                // The clause is swap with the clause at position comp_sart + comp_size
                let current_pos = self.clause_positions[clause.0];
                let new_pos = comp_start + *comp_size;
                // Only move the nodes if it is not already in position
                // Not sure if this optimization is worth in practice
                if new_pos != current_pos {
                    let moved_node = self.clauses[new_pos];
                    self.clauses.as_mut_slice().swap(new_pos, current_pos);
                    self.clause_positions[clause.0] = new_pos;
                    self.clause_positions[moved_node.0] = current_pos;
                }
                *comp_size += 1;

                // Adds the variable to the hash if they have not yet been seen
                for variable in g[clause].iter_variables() {
                    if !state.is_fixed(variable) && self.seen_var[variable.0] != self.epoch {
                        self.seen_var[variable.0] = self.epoch;
                        *hash ^= g[variable].hash();
                        self.variables_cache.push(variable);
                        if g[variable].is_probabilitic() {
                            let distribution = g[variable].distribution().unwrap();
                            if state.is_constrained(distribution)
                                && self.is_distribution_visitable(
                                    distribution,
                                    comp_distribution_start,
                                    comp_number_distribution,
                                )
                            {
                                let current_d_pos = self.distribution_positions[distribution.0];
                                let new_d_pos = comp_distribution_start + *comp_number_distribution;
                                if current_d_pos != new_d_pos {
                                    let moved_d = self.distributions[new_d_pos];
                                    self.distributions
                                        .as_mut_slice()
                                        .swap(new_d_pos, current_d_pos);
                                    self.distribution_positions[distribution.0] = new_d_pos;
                                    self.distribution_positions[moved_d.0] = current_d_pos;
                                }
                                *mass = mass.mul_up(state.remaining_up(distribution));
                                *comp_number_distribution += 1;
                                for v in g[distribution].iter_variables() {
                                    // The values set to false are in the key: they decide the
                                    // mass of the distribution, and may be in no clause.
                                    if state.value(v) == Some(false) {
                                        *hash ^= g[v].hash().rotate_left(32);
                                        self.removed_cache.push(v);
                                    }
                                    if !state.is_fixed(v) {
                                        self.push_occurrences(state, v);
                                    }
                                }
                            }
                        } else if state.positive_occurrences(variable).next().is_some()
                            && state.negative_occurrences(variable).next().is_some()
                        {
                            // A head and a body: the variable connects all its clauses
                            self.push_occurrences(state, variable);
                        }
                    }
                }
            }
        }
    }

    /// The representative of the class of `variable` in the union-find of the equivalences
    fn class(&self, variable: VariableIndex) -> usize {
        let mut v = variable.0;
        while self.class_parent[v] != v {
            v = self.class_parent[v];
        }
        v
    }

    /// The key of the component of the clauses `start..start + size` that leaves out the parts
    /// tied up by equivalences, `None` if it has no two equivalent variables (see the module
    /// documentation)
    fn equivalent_key(
        &mut self,
        g: &Problem,
        state: &SearchState<S>,
        start: usize,
        size: usize,
    ) -> Option<CacheKey> {
        if self.implications.is_empty() {
            return None;
        }
        let pairs: FxHashSet<(VariableIndex, VariableIndex)> =
            self.implications.iter().copied().collect();
        for &(u, v) in &self.implications {
            if u < v && pairs.contains(&(v, u)) {
                let (a, b) = (self.class(u), self.class(v));
                if a != b {
                    self.class_parent[a.max(b)] = a.min(b);
                    self.class_touched.push(a.max(b));
                }
            }
        }
        if self.class_touched.is_empty() {
            return None;
        }
        let epoch = self.epoch;
        // The internal clauses; the external variables, and those anchored: in a clause that is
        // not internal and has an unfixed probabilistic variable
        let unfixed_existential = |v: VariableIndex| !state.is_fixed(v) && !g[v].is_probabilitic();
        for &clause in &self.clauses[start..start + size] {
            let head = g[clause]
                .iter()
                .find(|l| l.is_positive() && !state.is_fixed(l.to_variable()))
                .map(|l| l.to_variable())
                .filter(|&h| !g[h].is_probabilitic());
            let internal = head.is_some_and(|h| {
                g[clause].iter().any(|l| {
                    !l.is_positive()
                        && unfixed_existential(l.to_variable())
                        && self.class(l.to_variable()) == self.class(h)
                })
            });
            if internal {
                self.internal[clause.0] = epoch;
                continue;
            }
            let open = g[clause]
                .iter_variables()
                .any(|v| !state.is_fixed(v) && g[v].is_probabilitic());
            for v in g[clause].iter_variables() {
                if unfixed_existential(v) {
                    self.external[v.0] = epoch;
                    if open {
                        self.anchored[v.0] = epoch;
                    }
                }
            }
        }
        // The label of each class: its smallest anchored external member, else its smallest
        // external member (the variables are sorted)
        for anchored_only in [true, false] {
            for i in 0..self.variables_cache.len() {
                let v = self.variables_cache[i];
                if g[v].is_probabilitic()
                    || self.external[v.0] != epoch
                    || (anchored_only && self.anchored[v.0] != epoch)
                {
                    continue;
                }
                let class = self.class(v);
                if self.labelled[class] != epoch {
                    self.labelled[class] = epoch;
                    self.class_label[class] = v;
                }
            }
        }
        let label = |v: VariableIndex| -> VariableIndex {
            if g[v].is_probabilitic() {
                v
            } else {
                self.class_label[self.class(v)]
            }
        };
        // The clauses that are not internal, with each variable replaced by its label: written
        // out, as (index, number of heads, head, number of bodies, bodies), when this changes one
        let mut hash = 0u64;
        let mut rewritten: Vec<(ClauseIndex, Vec<u32>)> = vec![];
        for &clause in &self.clauses[start..start + size] {
            if self.internal[clause.0] == epoch {
                continue;
            }
            let unfixed = || {
                g[clause]
                    .iter()
                    .filter(|l| !state.is_fixed(l.to_variable()))
            };
            if unfixed().all(|l| label(l.to_variable()) == l.to_variable()) {
                hash ^= g[clause].hash();
                continue;
            }
            let head: Vec<VariableIndex> = unfixed()
                .filter(|l| l.is_positive())
                .map(|l| label(l.to_variable()))
                .collect();
            let mut body: Vec<VariableIndex> = unfixed()
                .filter(|l| !l.is_positive())
                .map(|l| label(l.to_variable()))
                .collect();
            body.sort_unstable();
            body.dedup();
            let mix = g[clause].hash() | 1;
            hash ^= g[clause].hash().rotate_left(16);
            for h in &head {
                hash ^= g[*h].hash().wrapping_mul(mix).rotate_left(1);
            }
            for b in &body {
                hash ^= g[*b].hash().wrapping_mul(mix);
            }
            let mut entry = vec![clause.0 as u32, head.len() as u32];
            entry.extend(head.iter().map(|v| v.0 as u32));
            entry.push(body.len() as u32);
            entry.extend(body.iter().map(|v| v.0 as u32));
            rewritten.push((clause, entry));
        }
        rewritten.sort_unstable_by_key(|(c, _)| *c);
        let clauses: Vec<ClauseIndex> = self
            .clauses_cache
            .iter()
            .copied()
            .filter(|c| {
                self.internal[c.0] != epoch
                    && rewritten.binary_search_by_key(c, |(r, _)| *r).is_err()
            })
            .collect();
        // The probabilistic variables and the labels
        let variables: Vec<VariableIndex> = self
            .variables_cache
            .iter()
            .copied()
            .filter(|&v| g[v].is_probabilitic() || (self.external[v.0] == epoch && label(v) == v))
            .collect();
        for v in &variables {
            hash ^= g[*v].hash();
        }
        for v in &self.removed_cache {
            hash ^= g[*v].hash().rotate_left(32);
        }
        let rewritten: Vec<u32> = rewritten.into_iter().flat_map(|(_, e)| e).collect();
        for v in self.class_touched.drain(..) {
            self.class_parent[v] = v;
        }
        Some(self.caching_scheme.get_key(
            g,
            &clauses,
            &variables,
            &self.removed_cache,
            (!rewritten.is_empty()).then_some(rewritten.as_slice()),
            hash,
            state,
        ))
    }

    /// Pushes the active clauses of `variable` on the exploration stack
    fn push_occurrences(&mut self, state: &SearchState<S>, variable: VariableIndex) {
        self.exploration_stack
            .extend(state.negative_occurrences(variable));
        self.exploration_stack
            .extend(state.positive_occurrences(variable));
    }

    /// This function is responsible of updating the data structure with the new connected
    /// components in `g` given its current assignments.
    /// Returns true iff at least one component has been detected and it contains one distribution
    pub(crate) fn detect_components(
        &mut self,
        g: &Problem,
        state: &mut SearchState<S>,
        component: ComponentIndex,
    ) -> bool {
        let end = state.trail().get_usize(self.limit);
        // If we backtracked, then there are component that are not needed anymore, we truncate
        // them
        self.components.truncate(end);
        self.exploration_stack.clear();
        // The variables seen by the previous detection are not seen in this one. The components of
        // a detection share no variable, so one epoch serves all of them.
        if self.epoch == u32::MAX {
            self.seen_var.fill(0);
            self.external.fill(0);
            self.anchored.fill(0);
            self.labelled.fill(0);
            self.internal.fill(0);
            self.epoch = 0;
        }
        self.epoch += 1;
        state.trail_mut().set_usize(self.base, end);
        let super_comp = &self.components[component.0];
        let mut start = super_comp.start;
        let mut distribution_start = super_comp.distribution_start;
        let end = start + super_comp.size;
        // We iterate over all the clause in the current component. When we encounter a constrained clause, we start
        // a component from it
        while start < end {
            let clause = self.clauses[start];
            if state.is_active(clause) {
                // If the clause is active, then we start a new component from it
                let mut size = 0;
                let mut hash: u64 = 0;
                let mut number_distribution = 0;
                let mut mass = S::one();
                self.exploration_stack.push(clause);
                self.clauses_cache.clear();
                self.variables_cache.clear();
                self.removed_cache.clear();
                self.implications.clear();
                self.explore_component(
                    g,
                    start,
                    &mut size,
                    distribution_start,
                    &mut number_distribution,
                    &mut hash,
                    &mut mass,
                    state,
                );
                if number_distribution > 0 {
                    // Distinct indexes: an unstable sort gives the same order
                    self.clauses_cache.sort_unstable();
                    self.variables_cache.sort_unstable();
                    self.removed_cache.sort_unstable();
                    let key = self
                        .equivalent_key(g, state, start, size)
                        .unwrap_or_else(|| {
                            self.caching_scheme.get_key(
                                g,
                                &self.clauses_cache,
                                &self.variables_cache,
                                &self.removed_cache,
                                None,
                                hash,
                                state,
                            )
                        });
                    self.components.push(Component {
                        start,
                        size,
                        distribution_start,
                        number_distribution,
                        mass,
                        key,
                    });
                }
                distribution_start += number_distribution;
                start += size;
            } else {
                start += 1;
            }
        }
        state
            .trail_mut()
            .set_usize(self.limit, self.components.len());
        self.number_components(state) > 0
    }

    /// Returns an iterator over the component detected by the last `detect_components` call.
    /// Note that this code is safe with the recursive nature of the solver. Since the components are
    /// added in the vector at the end, we never overwrite the components information by subsequent calls.
    /// It is only overwrite when backtracking in the search tree.
    pub(crate) fn components_iter(&self, state: &SearchState<S>) -> ComponentIterator {
        let start = state.trail().get_usize(self.base);
        let limit = state.trail().get_usize(self.limit);
        ComponentIterator { limit, next: start }
    }

    /// Returns an iterator on the clauses of the given component
    pub(crate) fn component_iter(
        &self,
        component: ComponentIndex,
    ) -> impl Iterator<Item = ClauseIndex> + '_ {
        let start = self.components[component.0].start;
        let end = start + self.components[component.0].size;
        self.clauses[start..end].iter().copied()
    }

    /// Returns the number of components
    pub(crate) fn number_components(&self, state: &SearchState<S>) -> usize {
        state.trail().get_usize(self.limit) - state.trail().get_usize(self.base)
    }

    /// Whether `variable` is in `component`: its distribution, for a probabilistic variable, or
    /// one of its clauses, for an existential one
    pub(crate) fn contains(
        &self,
        g: &Problem,
        component: ComponentIndex,
        variable: VariableIndex,
    ) -> bool {
        let c = &self.components[component.0];
        match g[variable].distribution() {
            Some(d) => {
                let position = self.distribution_positions[d.0];
                c.distribution_start <= position
                    && position < c.distribution_start + c.number_distribution
            }
            None => g[variable]
                .clauses_positive()
                .iter()
                .chain(g[variable].clauses_negative())
                .any(|clause| {
                    let position = self.clause_positions[clause.0];
                    c.start <= position && position < c.start + c.size
                }),
        }
    }

    /// Returns an iterator on the distribution of a component
    pub(crate) fn component_distribution_iter(
        &self,
        component: ComponentIndex,
    ) -> impl Iterator<Item = DistributionIndex> + '_ {
        let start = self.components[component.0].distribution_start;
        let end = start + self.components[component.0].number_distribution;
        self.distributions[start..end].iter().copied()
    }
}

impl<S> std::ops::Index<ComponentIndex> for ComponentExtractor<S> {
    type Output = Component<S>;

    fn index(&self, index: ComponentIndex) -> &Self::Output {
        &self.components[index.0]
    }
}

impl<S> std::ops::IndexMut<ComponentIndex> for ComponentExtractor<S> {
    fn index_mut(&mut self, index: ComponentIndex) -> &mut Self::Output {
        &mut self.components[index.0]
    }
}

pub(crate) struct ComponentIterator {
    limit: usize,
    next: usize,
}

impl Iterator for ComponentIterator {
    type Item = ComponentIndex;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next == self.limit {
            None
        } else {
            self.next += 1;
            Some(ComponentIndex(self.next - 1))
        }
    }
}

#[cfg(test)]
mod detection_tests {
    use super::*;
    use crate::common::Caching;
    use crate::modelling::builder::ProblemBuilder;
    use crate::modelling::problem::examples::labels;
    use crate::semiring::LogProbability;
    use search_trail::SaveAndRestore;

    /// The problem of three binary distributions A = {1, 2}, B = {3, 4}, C = {5, 6} and the
    /// `clauses`, in which 7 and 8 are existential
    fn problem(clauses: &[Vec<isize>]) -> (Problem, SearchState<LogProbability>) {
        let mut builder = ProblemBuilder::new();
        for _ in 0..3 {
            builder.add_distribution(2).unwrap();
        }
        builder.declare_existential_variables_of(clauses);
        for clause in clauses {
            builder.add_clause(clause.clone()).unwrap();
        }
        let problem = builder.build();
        let labels = labels(&problem, &[vec![0.5, 0.5], vec![0.5, 0.5], vec![0.5, 0.5]]);
        let state = SearchState::new(&problem, &labels);
        (problem, state)
    }

    /// The clauses of each component found in the whole problem, sorted
    fn components(problem: &Problem, state: &mut SearchState<LogProbability>) -> Vec<Vec<usize>> {
        let mut extractor =
            ComponentExtractor::new(problem, CachingScheme::new(Caching::Hybrid), state);
        extractor.detect_components(problem, state, ComponentIndex(0));
        let mut found = extractor
            .components_iter(state)
            .map(|c| {
                let mut clauses = extractor.component_iter(c).map(|c| c.0).collect::<Vec<_>>();
                clauses.sort();
                clauses
            })
            .collect::<Vec<_>>();
        found.sort();
        found
    }

    #[test]
    fn a_variable_with_heads_and_no_body_connects_nothing() {
        // 7 <- 1 and 7 <- 3: no clause uses 7, so there is no edge between them
        let (problem, mut state) = problem(&[vec![7, -1], vec![7, -3]]);
        assert_eq!(vec![vec![0], vec![1]], components(&problem, &mut state));
    }

    #[test]
    fn a_variable_in_bodies_and_no_head_connects_nothing() {
        // not (7 and 1) and not (7 and 3): no clause produces 7
        let (problem, mut state) = problem(&[vec![-7, -1], vec![-7, -3]]);
        assert_eq!(vec![vec![0], vec![1]], components(&problem, &mut state));
    }

    #[test]
    fn a_variable_with_a_head_and_bodies_connects_all_of_them() {
        // 7 <- 1, not (7 and 3), not (7 and 5): the two bodies are joined through the head
        let (problem, mut state) = problem(&[vec![7, -1], vec![-7, -3], vec![-7, -5]]);
        assert_eq!(vec![vec![0, 1, 2]], components(&problem, &mut state));
        // Without the head (satisfied), the bodies are apart
        state.save_state();
        state.deactivate(ClauseIndex(0));
        assert_eq!(vec![vec![1], vec![2]], components(&problem, &mut state));
        state.restore_state();
        assert_eq!(vec![vec![0, 1, 2]], components(&problem, &mut state));
    }

    #[test]
    fn values_of_one_distribution_connect_their_clauses() {
        // 7 <- 1 and 8 <- 2 share A; 8 <- 3 has only B, and 8 has no body
        let (problem, mut state) = problem(&[vec![7, -1], vec![8, -2], vec![8, -3]]);
        assert_eq!(vec![vec![0, 1], vec![2]], components(&problem, &mut state));
    }

    #[test]
    fn a_chain_through_existential_and_probabilistic_variables_is_one_component() {
        // 7 <- 1, 8 <- 7 and 3, not (8 and 5), and 7 <- 6: C joins the last clause too
        let (problem, mut state) =
            problem(&[vec![7, -1], vec![8, -7, -3], vec![-8, -5], vec![7, -6]]);
        assert_eq!(vec![vec![0, 1, 2, 3]], components(&problem, &mut state));
    }
}

#[cfg(test)]
mod cache_key_tests {
    use super::*;
    use crate::common::Caching;
    use crate::modelling::builder::ProblemBuilder;
    use crate::modelling::problem::examples::labels;
    use crate::semiring::LogProbability;

    /// A = {1: 0.5, 2: 0.3, 3: 0.2}, B = {4: 0.5, 5: 0.5}, and the clauses 6 <- 1, 4 and not 6:
    /// the values 2, 3 and 5 are in no clause. The variable `v` is the index `v - 1`.
    fn problem() -> Problem {
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(3).unwrap();
        builder.add_distribution(2).unwrap();
        builder.add_existential_variable();
        for clause in [vec![6, -1, -4], vec![-6]] {
            builder.add_clause(clause).unwrap();
        }
        builder.build()
    }

    /// The key and the mass of the component that holds the two clauses
    fn component(problem: &Problem, state: &mut SearchState<LogProbability>) -> (CacheKey, f64) {
        let mut extractor =
            ComponentExtractor::new(problem, CachingScheme::new(Caching::Hybrid), state);
        assert!(extractor.detect_components(problem, state, ComponentIndex(0)));
        let found = extractor.components_iter(state).collect::<Vec<_>>();
        assert_eq!(1, found.len());
        let component = &extractor[found[0]];
        (component.get_cache_key(), component.mass().to_linear())
    }

    #[test]
    fn the_key_tells_apart_sub_problems_that_differ_by_a_value_in_no_clause() {
        // Value 3 of A is in no clause; setting it to false leaves the same clauses and the same
        // variables in them, but the mass of the sub-problem goes from 1 to 0.8, so its bounds
        // differ: the two keys must differ too.
        let problem = problem();
        let labels = labels(&problem, &[vec![0.5, 0.3, 0.2], vec![0.5, 0.5]]);
        let mut state = SearchState::new(&problem, &labels);
        let (full, full_mass) = component(&problem, &mut state);
        let mut state = SearchState::new(&problem, &labels);
        state.set_variable(&problem, VariableIndex(2), false);
        let (reduced, reduced_mass) = component(&problem, &mut state);
        assert!((full_mass - 1.0).abs() < 1e-12);
        assert!((reduced_mass - 0.8).abs() < 1e-12);
        assert!(full != reduced);
    }

    /// A graph query part: the nodes a, b, w1, w2 and x (variables 13 to 17) and the edges
    /// e1 = a-w1, e2 = w1-b, e3 = a-w2, e4 = w2-b, f = a-x, g = b-x (distributions {present,
    /// absent}, values 1 to 12), each the clauses v <- u, e and u <- v, e, and not x
    fn graph() -> Problem {
        let mut builder = ProblemBuilder::new();
        for _ in 0..6 {
            builder.add_distribution(2).unwrap();
        }
        builder.add_existential_variables(5);
        let (a, b, w1, w2, x) = (13, 14, 15, 16, 17);
        let edges = [(a, w1), (w1, b), (a, w2), (w2, b), (a, x), (b, x)];
        for (i, &(u, v)) in edges.iter().enumerate() {
            let present = 2 * i as isize + 1;
            builder.add_clause(vec![v, -u, -present]).unwrap();
            builder.add_clause(vec![u, -v, -present]).unwrap();
        }
        builder.add_clause(vec![-x]).unwrap();
        builder.build()
    }

    /// The key of the component of `graph` once the edges e1 to e4 are set present (true) or
    /// absent (false), as the propagation would leave the state: the value set and the other set
    /// false, the clauses of an absent edge satisfied, those of a present one modified
    fn graph_key(edges: [bool; 4]) -> CacheKey {
        let problem = graph();
        let labels = labels(&problem, &vec![vec![0.5, 0.5]; 6]);
        let mut state = SearchState::new(&problem, &labels);
        for (i, &present) in edges.iter().enumerate() {
            let (p, q) = (VariableIndex(2 * i), VariableIndex(2 * i + 1));
            state.set_variable(&problem, p, present);
            state.set_variable(&problem, q, !present);
            for clause in [ClauseIndex(2 * i), ClauseIndex(2 * i + 1)] {
                if present {
                    state.set_modified_occurrences(p);
                } else {
                    state.deactivate(clause);
                }
            }
        }
        component(&problem, &mut state).0
    }

    #[test]
    fn parts_tied_up_by_equivalences_are_left_out_of_the_key() {
        // a and b joined through w1, or through w2: the same sub-problem for x, f and g
        let through_w1 = graph_key([true, true, false, false]);
        let through_w2 = graph_key([false, false, true, true]);
        assert!(through_w1 == through_w2);
        // a joined to w1 only: a and b are apart, another sub-problem
        let apart = graph_key([true, false, false, false]);
        assert!(apart != through_w1);
        // ... which is the one where w1 never was: w1 tied to a is left out, and no class has two
        // members in the key, so the key is the plain one
        let alone = graph_key([false, false, false, false]);
        assert!(apart == alone);
    }

    /// A query that not both targets t1 and t2 are reached, at a node w of the frontier: the
    /// existentials w, t1, t2, z (variables 7 to 10), the edges e1 = w-t1, e2 = w-t2 and f = w-z
    /// (distributions {present, absent}, values 1 to 6), each the clauses v <- u, e and u <- v, e,
    /// and not (t1 and t2). The key once `reached` is reached and the edge to the other target is
    /// present (or absent, if `tied` is false), the edge to `reached` absent, and f undecided
    fn query_key(reached: usize, tied: bool) -> CacheKey {
        let mut builder = ProblemBuilder::new();
        for _ in 0..3 {
            builder.add_distribution(2).unwrap();
        }
        builder.add_existential_variables(4);
        let (w, t1, t2, z) = (7, 8, 9, 10);
        for (i, &(u, v)) in [(w, t1), (w, t2), (w, z)].iter().enumerate() {
            let present = 2 * i as isize + 1;
            builder.add_clause(vec![v, -u, -present]).unwrap();
            builder.add_clause(vec![u, -v, -present]).unwrap();
        }
        builder.add_clause(vec![-t1, -t2]).unwrap();
        let problem = builder.build();
        let labels = labels(&problem, &vec![vec![0.5, 0.5]; 3]);
        let mut state = SearchState::new(&problem, &labels);
        // Target 1 is t1, its edge e1 (values 0, 1, clauses 0, 1); target 2 is t2, e2 (2, 3; 2, 3)
        let edge = |target: usize| (VariableIndex(2 * target - 2), 2 * target - 2);
        let other = 3 - reached;
        // The edge to the reached target absent: its clauses satisfied
        let (value, clause) = edge(reached);
        state.set_variable(&problem, value, false);
        state.set_variable(&problem, VariableIndex(value.0 + 1), true);
        state.deactivate(ClauseIndex(clause));
        state.deactivate(ClauseIndex(clause + 1));
        // The edge to the other target
        let (value, clause) = edge(other);
        state.set_variable(&problem, value, tied);
        state.set_variable(&problem, VariableIndex(value.0 + 1), !tied);
        if tied {
            state.set_modified_occurrences(value);
        } else {
            state.deactivate(ClauseIndex(clause));
            state.deactivate(ClauseIndex(clause + 1));
        }
        // The reached target true: the query loses it
        let target = VariableIndex(6 + reached);
        state.set_variable(&problem, target, true);
        state.set_modified_occurrences(target);
        component(&problem, &mut state).0
    }

    #[test]
    fn which_target_is_left_in_the_class_of_a_frontier_node_is_not_in_the_key() {
        // t1 reached and t2 tied to w, or t2 reached and t1 tied to w: the query is "not w" for
        // both, w is anchored by f
        assert!(query_key(1, true) == query_key(2, true));
        // The target left alone, not tied to w: another sub-problem
        assert!(query_key(1, true) != query_key(1, false));
    }

    #[test]
    fn only_clauses_whose_head_is_equivalent_to_their_body_are_internal() {
        // A = {1, 2}, B = {3, 4}; 5 <- 6 and 6 <- 5 make 5 and 6 equivalent. With 2 set to true,
        // C2 = 5 <- 3, 2 becomes the root 5 <- 3 and C3 = not (5 and 6 and 3 and 2) the clause
        // without head not (5 and 6 and 3): neither is internal, so removing either changes the
        // key (3 stays in the other, so the variables do not change)
        let key = |deactivated: Option<usize>| {
            let mut builder = ProblemBuilder::new();
            builder.add_distribution(2).unwrap();
            builder.add_distribution(2).unwrap();
            builder.add_existential_variables(2);
            for clause in [
                vec![5, -6],
                vec![6, -5],
                vec![5, -3, -2],
                vec![-5, -6, -3, -2],
            ] {
                builder.add_clause(clause).unwrap();
            }
            let problem = builder.build();
            let labels = labels(&problem, &[vec![0.5, 0.5], vec![0.5, 0.5]]);
            let mut state = SearchState::new(&problem, &labels);
            state.set_variable(&problem, VariableIndex(1), true);
            state.set_variable(&problem, VariableIndex(0), false);
            state.set_modified_occurrences(VariableIndex(1));
            if let Some(c) = deactivated {
                state.deactivate(ClauseIndex(c));
            }
            component(&problem, &mut state).0
        };
        let all = key(None);
        assert!(all != key(Some(2)));
        assert!(all != key(Some(3)));
    }
}
