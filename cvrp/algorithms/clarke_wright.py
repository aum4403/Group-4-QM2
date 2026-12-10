"""Parallel Clarke-Wright savings construction heuristic for CVRP."""

from __future__ import annotations

from typing import Callable

import numpy as np


def clarke_wright_parallel(
    dist_matrix: np.ndarray,
    demands: np.ndarray,
    depot_idx: int,
    capacity: int,
    is_expired: Callable[[], bool] | None = None,
) -> list[list[int]]:
    """Construct feasible CVRP routes using parallel Clarke-Wright savings.

    Indices in the returned routes are matrix indices (excluding depot endpoints).
    Capacity is checked on every merge.
    """
    n = dist_matrix.shape[0]
    customers = np.array([i for i in range(n) if i != depot_idx], dtype=np.int64)
    if customers.size == 0:
        return []

    # Initial state: one route per customer.
    routes: dict[int, list[int]] = {int(c): [int(c)] for c in customers}
    route_load: dict[int, int] = {int(c): int(demands[c]) for c in customers}
    cust_route: list[int] = list(range(n))

    if customers.size >= 2:
        # Compute savings s(i, j) = d(0, i) + d(0, j) - d(i, j) for upper triangle i < j.
        c_idx = customers
        d0 = dist_matrix[depot_idx, c_idx]
        sub_d = dist_matrix[np.ix_(c_idx, c_idx)]
        savings_mat = d0[:, None] + d0[None, :] - sub_d

        iu, ju = np.triu_indices(len(c_idx), k=1)
        sav = savings_mat[iu, ju]
        pos_mask = sav > 0
        if np.any(pos_mask):
            sav_pos = sav[pos_mask]
            i_pos = c_idx[iu[pos_mask]]
            j_pos = c_idx[ju[pos_mask]]
            # Sort descending by savings (stable sort for deterministic tie-breaking).
            order = np.argsort(-sav_pos, kind="mergesort")

            for step, k in enumerate(order):
                if is_expired is not None and (step & 1023) == 0 and is_expired():
                    break

                u = int(i_pos[k])
                v = int(j_pos[k])
                ru = cust_route[u]
                rv = cust_route[v]
                if ru == rv:
                    continue

                if route_load[ru] + route_load[rv] > capacity:
                    continue

                list_u = routes[ru]
                list_v = routes[rv]
                if (u != list_u[0] and u != list_u[-1]) or (
                    v != list_v[0] and v != list_v[-1]
                ):
                    continue

                # Orient list_u so u is at the tail, and list_v so v is at the head.
                if list_u[0] == u:
                    list_u.reverse()
                if list_v[-1] == v:
                    list_v.reverse()

                list_u.extend(list_v)
                route_load[ru] += route_load[rv]
                for node in list_v:
                    cust_route[node] = ru
                del routes[rv]
                del route_load[rv]

    return list(routes.values())
