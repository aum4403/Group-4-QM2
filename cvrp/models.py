"""Core data structures for CVRP instances, solutions, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CVRPInstance:
    """Parsed classical single-depot CVRP instance."""

    name: str
    dimension: int
    capacity: int
    edge_weight_type: str
    depot_id: int
    node_ids: tuple[int, ...]
    coords: dict[int, tuple[float, float]]
    demands: dict[int, int]
    customer_ids: tuple[int, ...]

    @property
    def total_demand(self) -> int:
        """Return total customer demand."""
        return sum(self.demands[cid] for cid in self.customer_ids)


@dataclass
class CVRPSolution:
    """Container for a CVRP solution and run metadata."""

    routes: list[list[int]]
    total_distance: int
    elapsed_time: float
    best_found_time: float
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationReport:
    """Independent validation result for a CVRP solution."""

    is_valid: bool
    violations: list[str]
    recomputed_total_distance: int
    route_distances: list[int]
    route_loads: list[int]
    customers_visited: int
    vehicles_used: int
