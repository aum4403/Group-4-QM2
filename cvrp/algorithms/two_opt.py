"""Intra-route 2-opt local search for symmetric EUC_2D CVRP routes."""

from __future__ import annotations

from typing import Callable

import numpy as np


def two_opt_route(
    route: list[int],
    dist_matrix: np.ndarray,
    is_expired: Callable[[], bool] | None = None,
) -> tuple[list[int], int]:
    """Improve a single route [depot, ..., depot] using first-improvement 2-opt.

    Returns the improved route (same endpoints) and total delta (< 0 if improved).
    """
    m = len(route)
    if m < 5:
        # Fewer than 3 customers: 2-opt cannot change tour length.
        return route, 0

    best = list(route)
    total_delta = 0
    improved = True

    while improved:
        improved = False
        if is_expired is not None and is_expired():
            break

        for i in range(1, m - 2):
            if is_expired is not None and is_expired():
                return best, total_delta
            a = best[i - 1]
            b = best[i]
            d_ab = int(dist_matrix[a, b])

            for j in range(i + 1, m - 1):
                c = best[j]
                d = best[j + 1]
                delta = (
                    int(dist_matrix[a, c])
                    + int(dist_matrix[b, d])
                    - d_ab
                    - int(dist_matrix[c, d])
                )
                if delta < 0:
                    best[i : j + 1] = reversed(best[i : j + 1])
                    total_delta += delta
                    improved = True
                    b = best[i]
                    d_ab = int(dist_matrix[a, b])

    return best, total_delta
