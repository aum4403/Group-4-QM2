"""Deadline-aware CVRP solver entry point."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from cvrp.algorithms.clarke_wright import clarke_wright_parallel
from cvrp.algorithms.two_opt import two_opt_route
from cvrp.distance import compute_distance_matrix
from cvrp.models import CVRPInstance, CVRPSolution


class DeadlineTracker:
    """Monotonic wall-clock timer and deadline enforcer using time.perf_counter."""

    def __init__(self, time_limit: float) -> None:
        if time_limit <= 0:
            raise ValueError(f"time_limit must be positive, got {time_limit}.")
        self.time_limit = float(time_limit)
        self.start_time = time.perf_counter()
        self.deadline = self.start_time + self.time_limit

    def elapsed(self) -> float:
        """Return elapsed seconds since start_time."""
        return time.perf_counter() - self.start_time

    def remaining(self) -> float:
        """Return remaining seconds before deadline (clamped at 0.0)."""
        return max(0.0, self.deadline - time.perf_counter())

    def expired(self) -> bool:
        """Return True if the monotonic deadline has been reached."""
        return time.perf_counter() >= self.deadline


def _routes_distance(routes: list[list[int]], dist_matrix: np.ndarray) -> int:
    total = 0
    for r in routes:
        for k in range(len(r) - 1):
            total += int(dist_matrix[r[k], r[k + 1]])
    return total


def solve(
    instance: CVRPInstance,
    time_limit: float = 30.0,
    seed: int = 42,
) -> CVRPSolution:
    """Solve a single-depot CVRP instance within time_limit seconds.

    Default benchmark mode:
    - original capacity
    - unrestricted homogeneous fleet
    - total integer EUC_2D distance
    - no optional constraints
    - 30-second monotonic limit, seed 42
    """
    tracker = DeadlineTracker(time_limit)

    is_default_benchmark = float(time_limit) == 30.0 and int(seed) == 42
    settings: dict[str, Any] = {
        "mode": "default_benchmark" if is_default_benchmark else "custom",
        "method": "clarke_wright_parallel_2opt",
        "capacity": instance.capacity,
        "fleet": "unrestricted_homogeneous",
        "objective": "total_integer_distance",
        "optional_constraints": None,
        "time_limit": float(time_limit),
        "seed": int(seed),
        "randomness_handling": "deterministic (Clarke-Wright savings + 2-opt)",
    }

    # Distance-matrix construction is inside the timed optimization budget.
    dist_matrix = compute_distance_matrix(instance)

    idx_to_id = instance.node_ids
    id_to_idx = {nid: idx for idx, nid in enumerate(idx_to_id)}
    depot_idx = id_to_idx[instance.depot_id]
    demands_arr = np.array([instance.demands[nid] for nid in idx_to_id], dtype=np.int64)

    # Phase 1: Parallel Clarke-Wright savings construction.
    interior_routes = clarke_wright_parallel(
        dist_matrix=dist_matrix,
        demands=demands_arr,
        depot_idx=depot_idx,
        capacity=instance.capacity,
        is_expired=tracker.expired,
    )

    idx_routes = [[depot_idx, *r, depot_idx] for r in interior_routes]
    best_dist = _routes_distance(idx_routes, dist_matrix)
    best_idx_routes = [list(r) for r in idx_routes]
    best_found_time = tracker.elapsed()

    # Phase 2: Intra-route 2-opt improvement.
    if not tracker.expired():
        current_routes = [list(r) for r in best_idx_routes]
        current_dist = best_dist
        for r_i, route in enumerate(current_routes):
            if tracker.expired():
                break
            improved_route, delta = two_opt_route(
                route=route,
                dist_matrix=dist_matrix,
                is_expired=tracker.expired,
            )
            if delta < 0:
                current_routes[r_i] = improved_route
                current_dist += delta
                if current_dist < best_dist:
                    best_dist = current_dist
                    best_idx_routes = [list(r) for r in current_routes]
                    best_found_time = tracker.elapsed()

    final_routes = [[idx_to_id[idx] for idx in r] for r in best_idx_routes]
    elapsed_time = tracker.elapsed()

    return CVRPSolution(
        routes=final_routes,
        total_distance=best_dist,
        elapsed_time=elapsed_time,
        best_found_time=best_found_time,
        settings=settings,
    )
