"""Local search (2-opt, k-nearest relocate, k-nearest swap) with delta evaluation."""

from __future__ import annotations

from typing import Callable

import numpy as np

from cvrp.algorithms.two_opt import two_opt_route


def build_nearest_neighbors(
    dist_matrix: np.ndarray,
    depot_idx: int,
    k: int = 20,
) -> dict[int, list[int]]:
    """Precompute the k nearest customer neighbors for each customer node index."""
    n = dist_matrix.shape[0]
    customers = [i for i in range(n) if i != depot_idx]
    if not customers or k <= 0:
        return {c: [] for c in customers}

    k_eff = min(k, len(customers) - 1)
    if k_eff <= 0:
        return {c: [] for c in customers}

    cust_arr = np.array(customers, dtype=np.int64)
    neighbors: dict[int, list[int]] = {}
    for c in customers:
        dists = dist_matrix[c, cust_arr]
        order = np.argsort(dists, kind="mergesort")
        nn_list = [int(cust_arr[idx]) for idx in order if int(cust_arr[idx]) != c][:k_eff]
        neighbors[c] = nn_list
    return neighbors


def improve_routes(
    routes: list[list[int]],
    dist_matrix: np.ndarray,
    demands: np.ndarray,
    depot_idx: int,
    capacity: int,
    k_neighbors: int = 20,
    is_expired: Callable[[], bool] | None = None,
    on_improvement: Callable[[list[list[int]], int], None] | None = None,
) -> tuple[list[list[int]], int]:
    """Improve CVRP routes using 2-opt, inter-route relocate, and inter-route swap.

    Relocate and swap are restricted to each customer's k nearest customer neighbors
    and use O(1) incremental delta evaluation for distance and route load.
    """
    active_routes = [list(r) for r in routes if len(r) > 2]
    route_loads = [sum(int(demands[node]) for node in r[1:-1]) for r in active_routes]
    total_dist = sum(
        sum(int(dist_matrix[r[i], r[i + 1]]) for i in range(len(r) - 1))
        for r in active_routes
    )

    nn_map = build_nearest_neighbors(dist_matrix, depot_idx, k=k_neighbors)
    cust_pos: dict[int, tuple[int, int]] = {}

    def _rebuild_positions() -> None:
        cust_pos.clear()
        for r_idx, r in enumerate(active_routes):
            for p_idx in range(1, len(r) - 1):
                cust_pos[r[p_idx]] = (r_idx, p_idx)

    # Initial 2-opt pass on all routes.
    for r_idx, r in enumerate(active_routes):
        if is_expired is not None and is_expired():
            return active_routes, total_dist
        improved_r, delta = two_opt_route(r, dist_matrix, is_expired=is_expired)
        if delta < 0:
            active_routes[r_idx] = improved_r
            total_dist += delta
            if on_improvement is not None:
                on_improvement([list(rt) for rt in active_routes], total_dist)

    _rebuild_positions()
    customers = list(nn_map.keys())

    while True:
        if is_expired is not None and is_expired():
            break

        improved_in_pass = False
        dirty_routes: set[int] = set()

        # 1. Inter-route Relocate (k-nearest neighbor restricted)
        for u in customers:
            if is_expired is not None and is_expired():
                return [r for r in active_routes if len(r) > 2], total_dist

            ru, pos_u = cust_pos[u]
            route_u = active_routes[ru]
            dem_u = int(demands[u])

            prev_u = route_u[pos_u - 1]
            next_u = route_u[pos_u + 1]
            delta_remove = (
                int(dist_matrix[prev_u, next_u])
                - int(dist_matrix[prev_u, u])
                - int(dist_matrix[u, next_u])
            )

            best_delta = 0
            best_target: tuple[int, int] | None = None

            for v in nn_map[u]:
                rv, pos_v = cust_pos[v]
                if rv == ru:
                    continue
                if route_loads[rv] + dem_u > capacity:
                    continue

                route_v = active_routes[rv]
                # Try inserting u before v (between route_v[pos_v-1] and v)
                p_before = route_v[pos_v - 1]
                d_before = (
                    delta_remove
                    + int(dist_matrix[p_before, u])
                    + int(dist_matrix[u, v])
                    - int(dist_matrix[p_before, v])
                )
                if d_before < best_delta:
                    best_delta = d_before
                    best_target = (rv, pos_v)

                # Try inserting u after v (between v and route_v[pos_v+1])
                q_after = route_v[pos_v + 1]
                d_after = (
                    delta_remove
                    + int(dist_matrix[v, u])
                    + int(dist_matrix[u, q_after])
                    - int(dist_matrix[v, q_after])
                )
                if d_after < best_delta:
                    best_delta = d_after
                    best_target = (rv, pos_v + 1)

            if best_target is not None:
                rv, ins_pos = best_target
                route_u.pop(pos_u)
                active_routes[rv].insert(ins_pos, u)
                route_loads[ru] -= dem_u
                route_loads[rv] += dem_u
                total_dist += best_delta
                improved_in_pass = True
                dirty_routes.add(ru)
                dirty_routes.add(rv)

                # Update positions for ru and rv (or prune if ru became empty).
                if len(route_u) <= 2:
                    active_routes.pop(ru)
                    route_loads.pop(ru)
                    dirty_routes = {
                        (idx - 1 if idx > ru else idx)
                        for idx in dirty_routes
                        if idx != ru
                    }
                    _rebuild_positions()
                else:
                    for p_idx in range(1, len(route_u) - 1):
                        cust_pos[route_u[p_idx]] = (ru, p_idx)
                    route_v = active_routes[rv]
                    for p_idx in range(1, len(route_v) - 1):
                        cust_pos[route_v[p_idx]] = (rv, p_idx)

                if on_improvement is not None:
                    on_improvement([list(rt) for rt in active_routes], total_dist)

        # 2. Inter-route Swap (k-nearest neighbor restricted)
        for u in customers:
            if is_expired is not None and is_expired():
                return [r for r in active_routes if len(r) > 2], total_dist

            ru, pos_u = cust_pos[u]
            route_u = active_routes[ru]
            dem_u = int(demands[u])
            pu = route_u[pos_u - 1]
            nu = route_u[pos_u + 1]
            cur_u_cost = int(dist_matrix[pu, u]) + int(dist_matrix[u, nu])

            best_delta = 0
            best_v: int | None = None

            for v in nn_map[u]:
                rv, pos_v = cust_pos[v]
                if rv == ru:
                    continue
                dem_v = int(demands[v])
                if route_loads[ru] - dem_u + dem_v > capacity:
                    continue
                if route_loads[rv] - dem_v + dem_u > capacity:
                    continue

                route_v = active_routes[rv]
                pv = route_v[pos_v - 1]
                nv = route_v[pos_v + 1]

                delta = (
                    int(dist_matrix[pu, v])
                    + int(dist_matrix[v, nu])
                    - cur_u_cost
                    + int(dist_matrix[pv, u])
                    + int(dist_matrix[u, nv])
                    - int(dist_matrix[pv, v])
                    - int(dist_matrix[v, nv])
                )
                if delta < best_delta:
                    best_delta = delta
                    best_v = v

            if best_v is not None:
                rv, pos_v = cust_pos[best_v]
                route_v = active_routes[rv]
                dem_v = int(demands[best_v])

                route_u[pos_u] = best_v
                route_v[pos_v] = u
                cust_pos[best_v] = (ru, pos_u)
                cust_pos[u] = (rv, pos_v)

                route_loads[ru] += dem_v - dem_u
                route_loads[rv] += dem_u - dem_v
                total_dist += best_delta
                improved_in_pass = True
                dirty_routes.add(ru)
                dirty_routes.add(rv)

                if on_improvement is not None:
                    on_improvement([list(rt) for rt in active_routes], total_dist)

        # 3. Re-optimize any routes modified by relocate/swap using 2-opt.
        if dirty_routes:
            for r_idx in sorted(dirty_routes):
                if is_expired is not None and is_expired():
                    return [r for r in active_routes if len(r) > 2], total_dist
                if r_idx >= len(active_routes) or len(active_routes[r_idx]) < 5:
                    continue
                improved_r, delta = two_opt_route(
                    active_routes[r_idx], dist_matrix, is_expired=is_expired
                )
                if delta < 0:
                    active_routes[r_idx] = improved_r
                    total_dist += delta
                    improved_in_pass = True
                    for p_idx in range(1, len(improved_r) - 1):
                        cust_pos[improved_r[p_idx]] = (r_idx, p_idx)
                    if on_improvement is not None:
                        on_improvement([list(rt) for rt in active_routes], total_dist)

        if not improved_in_pass:
            break

    return [r for r in active_routes if len(r) > 2], total_dist
