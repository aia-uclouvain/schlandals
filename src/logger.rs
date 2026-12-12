use crate::diagnostics::data_log;
use peak_alloc::PeakAlloc;

/// The allocator of the crate, which records the peak memory reported in the statistics.
#[global_allocator]
pub(crate) static PEAK_ALLOC: PeakAlloc = PeakAlloc;

/// Implements a bunch of statistics that are collected during the search
#[derive(Default)]
pub(crate) struct Logger<const B: bool> {
    cache_miss: usize,
    cache_access: usize,
    number_or_nodes: usize,
    number_and_nodes: usize,
    total_and_decompositions: usize,
    number_unsat: usize,
    peak_memory: f32,
    lower_bound: Option<f64>,
    upper_bound: Option<f64>,
    learned_clauses: usize,
}

impl<const B: bool> Logger<B> {
    pub(crate) fn cache_miss(&mut self) {
        if B {
            self.cache_miss += 1;
        }
    }

    pub(crate) fn cache_access(&mut self) {
        if B {
            self.cache_access += 1;
        }
    }

    pub(crate) fn or_node(&mut self) {
        if B {
            self.number_or_nodes += 1;
        }
    }

    pub(crate) fn and_node(&mut self) {
        if B {
            self.number_and_nodes += 1;
        }
    }

    pub(crate) fn decomposition(&mut self, number_components: usize) {
        if B {
            self.total_and_decompositions += number_components;
            if number_components > 1 {
                self.and_node();
            }
        }
    }

    pub(crate) fn unsat(&mut self) {
        if B {
            self.number_unsat += 1;
        }
    }

    pub(crate) fn peak_memory(&mut self, peak_memory: f32) {
        if B {
            self.peak_memory = peak_memory;
        }
    }

    pub(crate) fn lower_bound(&mut self, lower_bound: Option<f64>) {
        if B {
            self.lower_bound = lower_bound;
        }
    }

    pub(crate) fn learned_clauses(&mut self, learned_clauses: usize) {
        if B {
            self.learned_clauses = learned_clauses;
        }
    }

    pub(crate) fn upper_bound(&mut self, upper_bound: Option<f64>) {
        if B {
            self.upper_bound = upper_bound;
        }
    }

    /// Records the `search` event of the data log (see `crate::diagnostics`) with the statistics
    /// collected so far, `elapsed` being the time since the start of the run.
    pub(crate) fn log_search(&self, elapsed: std::time::Duration) {
        if B {
            let cache_hit_rate =
                100f64 - (self.cache_miss as f64 / self.cache_access as f64) * 100.0;
            let mean_decomposition = if self.number_and_nodes > 1 {
                (self.total_and_decompositions as f64) / (self.number_and_nodes as f64)
            } else {
                1.0
            };
            data_log!(
                "search",
                lower_bound = self.lower_bound,
                upper_bound = self.upper_bound,
                or_nodes = self.number_or_nodes,
                and_nodes = self.number_and_nodes,
                cache_hit_rate = cache_hit_rate,
                mean_decomposition = mean_decomposition,
                unsat = self.number_unsat,
                learned_clauses = self.learned_clauses,
                peak_memory_mb = self.peak_memory,
                elapsed_s = elapsed.as_secs_f64(),
            );
        }
    }
}
