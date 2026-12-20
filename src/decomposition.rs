//! The structure of a problem as a graph: the existential graph of its clauses, and an order of
//! its vertices with a small frontier, which the `BeamFrontier` branching follows.
//!
//! # The existential graph
//!
//! One vertex per existential variable; two are adjacent when they appear in a clause together, or
//! in clauses that share a distribution. It is the primal graph of the clauses (a vertex per
//! variable, adjacent when in a clause together, the values of a distribution as one vertex) with
//! the distributions eliminated. For a probabilistic graph after preprocessing (the source a fact,
//! the target false), where an edge $(u, v)$ is the clause $v \leftarrow u, e$, it is the input
//! graph without the source and the target.
//!
//! The roots are the heads of the clauses with no existential variable in their body: where a
//! search that descends the implication graph starts (on a graph, the neighbours of the source).
//!
//! # Orders with a small frontier
//!
//! The frontier of a prefix of an order is the set of its vertices with a neighbour outside it;
//! the width of the order is its largest frontier, its vertex separation number, whose minimum
//! over the orders is the pathwidth (Kinnersley, "The vertex separation number of a graph equals
//! its path-width", IPL 1992). A search that decides the problem along the order, with caching,
//! meets sub-problems that differ only by the state of the frontier. The order is found by beam
//! search from the roots: each prefix kept is extended by each vertex next to it (by a vertex of
//! smallest degree, then index, when none is next to it), and the `beam` best extensions are kept
//! (smallest width, then frontier, then set of vertices). This is the edge-ordering problem of the
//! frontier-based search of network reliability (Hardy, Lucet and Limnios, "K-terminal network
//! reliability measures with binary decision diagrams", IEEE Transactions on Reliability, 2007).

use crate::modelling::index::{ClauseIndex, VariableIndex};
use crate::modelling::problem::Problem;
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

/// An undirected graph without loops or parallel edges, on the vertices `0..n`
#[derive(Debug, Clone)]
pub(crate) struct Graph {
    /// The neighbours of each vertex, sorted
    adjacency: Vec<Vec<usize>>,
}

impl Graph {
    /// The graph on `n` vertices with the `edges` (loops and repeated edges are ignored)
    pub(crate) fn new(n: usize, edges: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut adjacency = vec![vec![]; n];
        for (u, v) in edges {
            if u != v {
                adjacency[u].push(v);
                adjacency[v].push(u);
            }
        }
        for neighbours in adjacency.iter_mut() {
            neighbours.sort_unstable();
            neighbours.dedup();
        }
        Self { adjacency }
    }

    pub(crate) fn number_vertices(&self) -> usize {
        self.adjacency.len()
    }

    pub(crate) fn neighbours(&self, v: usize) -> &[usize] {
        &self.adjacency[v]
    }
}

/// The existential graph of a problem (see the module documentation)
pub(crate) struct ExistentialGraph {
    pub(crate) graph: Graph,
    /// The vertex of each variable, `None` for a probabilistic one
    vertex_of: Vec<Option<usize>>,
    /// The roots, sorted
    pub(crate) roots: Vec<usize>,
}

impl ExistentialGraph {
    /// The vertices are the existential variables, in their order
    pub(crate) fn of(problem: &Problem) -> Self {
        let mut next = 0;
        let vertex_of: Vec<Option<usize>> = problem
            .variables_iter()
            .map(|v| {
                (!problem[v].is_probabilitic()).then(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect();
        let existentials = |c: ClauseIndex| -> Vec<usize> {
            problem[c]
                .iter_variables()
                .filter_map(|v: VariableIndex| vertex_of[v.0])
                .collect()
        };
        let mut edges = vec![];
        let mut clique = |vertices: &[usize]| {
            for (i, &u) in vertices.iter().enumerate() {
                for &v in &vertices[i + 1..] {
                    edges.push((u, v));
                }
            }
        };
        for clause in problem.clauses_iter() {
            clique(&existentials(clause));
        }
        // The existential variables of the clauses of each distribution
        for distribution in problem.distributions_iter() {
            let mut vertices: Vec<usize> = problem[distribution]
                .iter_variables()
                .flat_map(|v| {
                    let variable = &problem[v];
                    variable
                        .clauses_positive()
                        .iter()
                        .chain(variable.clauses_negative())
                        .flat_map(|&c| existentials(c))
                        .collect::<Vec<_>>()
                })
                .collect();
            vertices.sort_unstable();
            vertices.dedup();
            clique(&vertices);
        }
        let mut roots: Vec<usize> = problem
            .clauses_iter()
            .filter(|&c| problem[c].initial_number_existential_in_body() == 0)
            .filter_map(|c| {
                problem[c]
                    .iter()
                    .find(|l| l.is_positive())
                    .and_then(|head| vertex_of[head.to_variable().0])
            })
            .collect();
        roots.sort_unstable();
        roots.dedup();
        Self {
            graph: Graph::new(next, edges),
            vertex_of,
            roots,
        }
    }

    /// The vertex of `variable`, `None` if it is probabilistic
    pub(crate) fn vertex(&self, variable: VariableIndex) -> Option<usize> {
        self.vertex_of[variable.0]
    }
}

/// The beam of `beam_order` for a graph of `n` vertices: 64, reduced on large graphs so that the
/// search stays about linear (`beam * n` at most 200 000), down to 1 (a greedy order)
pub(crate) fn default_beam(n: usize) -> usize {
    (200_000 / n.max(1)).clamp(1, 64)
}

/// A prefix of the beam search: its width, frontier and vertices (bit sets), and its last vertex in
/// the arena of the orders
#[derive(Clone)]
struct Prefix {
    width: usize,
    frontier_size: usize,
    placed: Vec<u64>,
    frontier: Vec<u64>,
    last: usize,
}

fn has(set: &[u64], v: usize) -> bool {
    set[v / 64] >> (v % 64) & 1 == 1
}

fn insert(set: &mut [u64], v: usize) {
    set[v / 64] |= 1 << (v % 64);
}

fn remove(set: &mut [u64], v: usize) {
    set[v / 64] &= !(1 << (v % 64));
}

/// The elements of a bit set, in increasing order
fn members(set: &[u64]) -> impl Iterator<Item = usize> + '_ {
    set.iter().enumerate().flat_map(|(i, &word)| {
        let mut bits = word;
        std::iter::from_fn(move || {
            (bits != 0).then(|| {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                64 * i + bit
            })
        })
    })
}

/// An order of the vertices of `graph` with a small frontier, by beam search from `roots` (see the
/// module documentation), and its width
pub(crate) fn beam_order(graph: &Graph, roots: &[usize], beam: usize) -> (Vec<usize>, usize) {
    let n = graph.number_vertices();
    let words = n.div_ceil(64);
    // The orders, as linked lists of (vertex, previous) shared by the prefixes
    let mut arena: Vec<(usize, usize)> = vec![];
    let none = usize::MAX;
    let extend = |prefix: &Prefix, v: usize, arena: &mut Vec<(usize, usize)>| -> Prefix {
        let mut next = prefix.clone();
        insert(&mut next.placed, v);
        let placed = &next.placed;
        if graph.neighbours(v).iter().any(|&w| !has(placed, w)) {
            insert(&mut next.frontier, v);
            next.frontier_size += 1;
        }
        for &w in graph.neighbours(v) {
            if has(&next.frontier, w) && graph.neighbours(w).iter().all(|&x| has(placed, x)) {
                remove(&mut next.frontier, w);
                next.frontier_size -= 1;
            }
        }
        next.width = next.width.max(next.frontier_size);
        arena.push((v, prefix.last));
        next.last = arena.len() - 1;
        next
    };
    let mut prefixes = vec![Prefix {
        width: 0,
        frontier_size: 0,
        placed: vec![0; words],
        frontier: vec![0; words],
        last: none,
    }];
    let degree = |v: usize| graph.neighbours(v).len();
    for _ in 0..n {
        let mut extensions: FxHashMap<Vec<u64>, Prefix> = FxHashMap::default();
        for prefix in &prefixes {
            // The vertices next to the prefix, or the roots at the start
            let mut candidates: BTreeSet<usize> = if prefix.last == none {
                roots.iter().copied().collect()
            } else {
                members(&prefix.frontier)
                    .flat_map(|v| graph.neighbours(v).iter().copied())
                    .filter(|&w| !has(&prefix.placed, w))
                    .collect()
            };
            if candidates.is_empty() {
                let next = (0..n)
                    .filter(|&v| !has(&prefix.placed, v))
                    .min_by_key(|&v| (degree(v), v));
                candidates.extend(next);
            }
            for v in candidates {
                let next = extend(prefix, v, &mut arena);
                let better = |old: &Prefix| {
                    (next.width, next.frontier_size) < (old.width, old.frontier_size)
                };
                if extensions.get(&next.placed).is_none_or(better) {
                    extensions.insert(next.placed.clone(), next);
                }
            }
        }
        let mut kept: Vec<Prefix> = extensions.into_values().collect();
        kept.sort_by(|a, b| {
            (a.width, a.frontier_size, &a.placed).cmp(&(b.width, b.frontier_size, &b.placed))
        });
        kept.truncate(beam.max(1));
        prefixes = kept;
    }
    let best = &prefixes[0];
    let mut order = Vec::with_capacity(n);
    let mut at = best.last;
    while at != none {
        order.push(arena[at].0);
        at = arena[at].1;
    }
    order.reverse();
    (order, best.width)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::modelling::builder::ProblemBuilder;
    use rustc_hash::FxHashSet;

    fn path(n: usize) -> Graph {
        Graph::new(n, (1..n).map(|i| (i - 1, i)))
    }

    fn cycle(n: usize) -> Graph {
        Graph::new(n, (0..n).map(|i| (i, (i + 1) % n)))
    }

    fn grid(rows: usize, columns: usize) -> Graph {
        let at = |r: usize, c: usize| r * columns + c;
        let mut edges = vec![];
        for r in 0..rows {
            for c in 0..columns {
                if r + 1 < rows {
                    edges.push((at(r, c), at(r + 1, c)));
                }
                if c + 1 < columns {
                    edges.push((at(r, c), at(r, c + 1)));
                }
            }
        }
        Graph::new(rows * columns, edges)
    }

    fn clique(n: usize) -> Graph {
        Graph::new(n, (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))))
    }

    /// The width of `order` in `graph`, computed directly from the definition
    fn width_of(graph: &Graph, order: &[usize]) -> usize {
        (1..=order.len())
            .map(|i| {
                let prefix: FxHashSet<usize> = order[..i].iter().copied().collect();
                prefix
                    .iter()
                    .filter(|&&v| graph.neighbours(v).iter().any(|w| !prefix.contains(w)))
                    .count()
            })
            .max()
            .unwrap_or(0)
    }

    fn checked(graph: &Graph, roots: &[usize], beam: usize) -> (Vec<usize>, usize) {
        let (order, width) = beam_order(graph, roots, beam);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!((0..graph.number_vertices()).collect::<Vec<_>>(), sorted);
        assert_eq!(width_of(graph, &order), width);
        (order, width)
    }

    #[test]
    fn beam_orders_have_small_frontiers() {
        // From an end of a path, one vertex at a time is in the frontier
        assert_eq!(((0..8).collect::<Vec<_>>(), 1), checked(&path(8), &[0], 1));
        // From the middle, both directions are open at once
        assert_eq!(2, checked(&path(8), &[4], 64).1);
        assert_eq!(2, checked(&cycle(9), &[0], 64).1);
        assert_eq!(5, checked(&clique(6), &[0], 64).1);
        // A 3 x 7 grid from a corner: a column at a time, and one more while it moves on
        assert_eq!(3, checked(&grid(3, 7), &[0], 64).1);
        // No root, several components, and no vertex
        assert_eq!(
            1,
            checked(&Graph::new(6, [(0, 1), (2, 3), (4, 5)]), &[], 4).1
        );
        assert_eq!((vec![], 0), checked(&Graph::new(0, []), &[], 4));
    }

    #[test]
    fn a_wider_beam_finds_smaller_frontiers() {
        // A 6 x 6 grid from the middle of a side: the greedy order spreads, the beam does better
        let g = grid(6, 6);
        let greedy = checked(&g, &[2], 1).1;
        let wide = checked(&g, &[2], 64).1;
        assert!(wide <= greedy && wide >= 6, "{wide} {greedy}");
        // The same order each time
        assert_eq!(checked(&g, &[2], 16), checked(&g, &[2], 16));
    }

    #[test]
    fn the_beam_is_reduced_on_large_graphs() {
        assert_eq!(64, default_beam(0));
        assert_eq!(64, default_beam(3000));
        assert_eq!(20, default_beam(10_000));
        assert_eq!(1, default_beam(1_000_000));
    }

    /// The problem of an undirected graph query, encoded as `schlandals.read_graph` does: a
    /// distribution {present, absent} per edge (values 2i + 1, 2i + 2), a variable per node, the
    /// clauses v <- u, e and u <- v, e of each edge, the source a fact and the target false. The
    /// nodes are 0..n, their variables numbered from 2 |edges| + 1.
    pub(crate) fn graph_query(n: usize, edges: &[(usize, usize)], s: usize, t: usize) -> Problem {
        let mut builder = ProblemBuilder::new();
        for _ in edges {
            builder.add_distribution(2).unwrap();
        }
        let node = |v: usize| (2 * edges.len() + v + 1) as isize;
        builder.add_existential_variables(n);
        for (i, &(u, v)) in edges.iter().enumerate() {
            let present = (2 * i + 1) as isize;
            builder
                .add_clause(vec![node(v), -node(u), -present])
                .unwrap();
            builder
                .add_clause(vec![node(u), -node(v), -present])
                .unwrap();
        }
        builder.add_clause(vec![node(s)]).unwrap();
        builder.add_clause(vec![-node(t)]).unwrap();
        builder.build()
    }

    #[test]
    fn the_existential_graph_of_a_graph_query_is_the_graph() {
        // A square 0 - 1 - 2 - 3 - 0 and the diagonal 1 - 3
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)];
        let problem = graph_query(4, &edges, 0, 2);
        let g = ExistentialGraph::of(&problem);
        assert_eq!(4, g.graph.number_vertices());
        assert_eq!(&[1, 3], g.graph.neighbours(0));
        assert_eq!(&[0, 2, 3], g.graph.neighbours(1));
        assert_eq!(&[1, 3], g.graph.neighbours(2));
        assert_eq!(&[0, 1, 2], g.graph.neighbours(3));
        // Before preprocessing, the source is a fact: the head of a clause with an empty body
        assert_eq!(vec![0], g.roots);
        assert_eq!(None, g.vertex(VariableIndex(0)));
        assert_eq!(Some(2), g.vertex(VariableIndex(12)));
    }

    #[test]
    fn a_distribution_joins_the_variables_of_its_clauses() {
        // A = {1, 2}; existentials 3, 4, 5, 6; 3 <- 1; 4 <- 3, 1; 5 <- 2; 6 <- 5, 2. The clauses
        // of value 1 join 3 and 4, those of value 2 join 5 and 6, and A joins them all
        let mut builder = ProblemBuilder::new();
        builder.add_distribution(2).unwrap();
        builder.add_existential_variables(4);
        for clause in [vec![3, -1], vec![4, -3, -1], vec![5, -2], vec![6, -5, -2]] {
            builder.add_clause(clause).unwrap();
        }
        let g = ExistentialGraph::of(&builder.build());
        for v in 0..4 {
            let others: Vec<usize> = (0..4).filter(|&w| w != v).collect();
            assert_eq!(others, g.graph.neighbours(v));
        }
        assert_eq!(vec![0, 2], g.roots);
    }
}
