use crate::common::rational;
use crate::components::{ComponentExtractor, ComponentIndex};
use crate::core::problem::*;
use crate::propagator::Propagator;
use crate::search_state::SearchState;
use malachite::rational::Rational;

pub struct Preprocessor<'b> {
    /// Implication problem of the input CNF formula
    problem: &'b mut Problem,
    /// State manager that allows to retrieve previous values when backtracking in the search tree
    state: &'b mut SearchState,
    /// The propagator
    propagator: &'b mut Propagator,
    /// component extractor
    component_extractor: &'b mut ComponentExtractor,
}

impl<'b> Preprocessor<'b> {
    pub fn new(
        problem: &'b mut Problem,
        state: &'b mut SearchState,
        propagator: &'b mut Propagator,
        component_extractor: &'b mut ComponentExtractor,
    ) -> Self {
        Self {
            problem,
            state,
            propagator,
            component_extractor,
        }
    }

    pub fn preprocess(&mut self) -> Option<Rational> {
        let mut p = rational(1.0);

        for variable in self.problem.variables_iter() {
            if self.problem[variable].is_probabilitic()
                && self.problem[variable].weight().unwrap() == 0.0
            {
                self.propagator.add_to_propagation_stack(variable, false);
            }
        }

        // Find unit clauses
        for clause in self.problem.clauses_iter() {
            if self.state.is_unit(self.problem, clause) {
                let l = self.state.unit_literal(self.problem, clause);
                self.propagator
                    .add_to_propagation_stack(l.to_variable(), l.is_positive());
            }
        }

        for l in self
            .problem
            .clauses_iter()
            .filter(|c| self.state.is_unit(self.problem, *c))
            .map(|c| self.state.unit_literal(self.problem, c))
        {
            self.propagator
                .add_to_propagation_stack(l.to_variable(), l.is_positive());
        }

        match self.propagator.propagate(
            self.problem,
            self.state,
            ComponentIndex(0),
            self.component_extractor,
        ) {
            Err(_) => return None,
            Ok(_) => {
                p *= self.propagator.get_propagation_prob();
            }
        };
        Some(p)
    }
}
