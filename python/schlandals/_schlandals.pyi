"""Types of the extension module (see `src/bindings` for the documentation)."""

import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

Weights = Sequence[Sequence[float]]

__version__: str

class InvalidProblemError(ValueError): ...
class InvalidArgumentError(ValueError): ...
class IncompleteError(RuntimeError): ...

class Problem:
    @property
    def number_clauses(self) -> int: ...
    @property
    def number_variables(self) -> int: ...
    @property
    def number_distributions(self) -> int: ...
    @property
    def domain_sizes(self) -> List[int]: ...

class ProblemBuilder:
    def __init__(self, seed: Optional[int] = None) -> None: ...
    def add_distribution(self, values: int) -> range: ...
    def add_existential_variable(self) -> int: ...
    def add_existential_variables(self, number: int) -> range: ...
    def add_clause(self, literals: Sequence[int]) -> None: ...
    def build(self) -> Problem: ...

class Branching:
    MIN_IN_DEGREE: "Branching"
    MIN_OUT_DEGREE: "Branching"
    BEAM_FRONTIER: "Branching"

class Caching:
    HYBRID: "Caching"
    OMIT_BINARY: "Caching"
    OMIT_IMPLICIT: "Caching"

class SearchConfig:
    branching: Branching
    caching: Caching
    epsilon: float
    time_limit: Optional[int]
    memory_limit: Optional[int]
    lds: bool
    approximate_subproblems: bool
    clause_learning: bool
    def __init__(
        self,
        *,
        branching: Branching = ...,
        caching: Caching = ...,
        epsilon: float = 0.0,
        time_limit: Optional[int] = None,
        memory_limit: Optional[int] = None,
        lds: bool = False,
        approximate_subproblems: bool = False,
        clause_learning: bool = False,
    ) -> None: ...

class CompilationConfig:
    branching: Branching
    caching: Caching
    epsilon: float
    time_limit: Optional[int]
    lds: bool
    approximate_subproblems: bool
    clause_learning: bool
    def __init__(
        self,
        *,
        branching: Branching = ...,
        caching: Caching = ...,
        epsilon: float = 0.0,
        time_limit: Optional[int] = None,
        lds: bool = False,
        approximate_subproblems: bool = False,
        clause_learning: bool = False,
    ) -> None: ...

class Solution:
    @property
    def lower(self) -> float: ...
    @property
    def upper(self) -> float: ...
    @property
    def log_lower(self) -> float: ...
    @property
    def log_upper(self) -> float: ...
    @property
    def estimate(self) -> float: ...
    @property
    def log_estimate(self) -> float: ...
    @property
    def epsilon(self) -> float: ...

class Circuit:
    @property
    def number_nodes(self) -> int: ...
    def value(self, *, log: bool = False) -> float: ...
    def evaluate(
        self,
        weights: Optional[Weights] = None,
        *,
        log_weights: Optional[Weights] = None,
        semiring: str = "probability",
        log: bool = False,
    ) -> float: ...
    def evaluate_bound(
        self, weights: Optional[Weights] = None, *, log_weights: Optional[Weights] = None, log: bool = False
    ) -> float: ...
    def outside(
        self,
        weights: Optional[Weights] = None,
        *,
        log_weights: Optional[Weights] = None,
        semiring: str = "probability",
        log: bool = False,
    ) -> Tuple[float, List[List[float]]]: ...
    def best_model(
        self, weights: Optional[Weights] = None, *, log_weights: Optional[Weights] = None
    ) -> Optional[List[int]]: ...
    def to_dot(self) -> str: ...

class Compilation:
    @property
    def is_exact(self) -> bool: ...
    @property
    def exact(self) -> Circuit: ...
    @property
    def lower(self) -> Circuit: ...
    @property
    def upper(self) -> Circuit: ...
    def best_model(
        self, weights: Optional[Weights] = None, *, log_weights: Optional[Weights] = None
    ) -> Optional[List[int]]: ...

class Queries:
    def __init__(
        self,
        problems: Sequence[Problem],
        weights: Optional[Sequence[Weights]] = None,
        *,
        log_weights: Optional[Sequence[Weights]] = None,
        config: Optional[CompilationConfig] = None,
    ) -> None: ...
    def __len__(self) -> int: ...
    def compilation(self, query: int) -> Compilation: ...
    def forward(
        self, log_weights: Sequence[Weights], queries: Optional[Sequence[int]] = None
    ) -> Tuple[List[Tuple[float, float]], List[List[List[float]]], List[List[List[float]]]]: ...

def solve(
    problem: Problem,
    weights: Optional[Weights] = None,
    *,
    log_weights: Optional[Weights] = None,
    config: Optional[SearchConfig] = None,
    semiring: str = "probability",
) -> Solution: ...
def structure(
    problem: Problem,
    weights: Optional[Weights] = None,
    *,
    log_weights: Optional[Weights] = None,
) -> Optional[Dict[str, int]]: ...
def compile(
    problem: Problem,
    weights: Optional[Weights] = None,
    *,
    log_weights: Optional[Weights] = None,
    config: Optional[CompilationConfig] = None,
) -> Compilation: ...
def set_num_threads(n: int) -> None: ...
def num_threads() -> int: ...
def set_data_log(path: Union[str, os.PathLike, None]) -> None: ...
