"""TSPLIB EUC_2D integer distance helpers."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from cvrp.models import CVRPInstance


def euc_2d_distance(x1: float, y1: float, x2: float, y2: float) -> int:
    """Compute TSPLIB EUC_2D integer edge distance: floor(sqrt(dx^2 + dy^2) + 0.5)."""
    return math.floor(math.hypot(x1 - x2, y1 - y2) + 0.5)


def route_distance(route: Sequence[int], coords: Mapping[int, tuple[float, float]]) -> int:
    """Sum integer EUC_2D edge distances along a sequence of node IDs."""
    if len(route) < 2:
        return 0
    total = 0
    for i in range(len(route) - 1):
        x1, y1 = coords[route[i]]
        x2, y2 = coords[route[i + 1]]
        total += euc_2d_distance(x1, y1, x2, y2)
    return total


def compute_distance_matrix(instance: CVRPInstance) -> np.ndarray:
    """Build an integer EUC_2D distance matrix indexed by position in instance.node_ids."""
    xy = np.array([instance.coords[nid] for nid in instance.node_ids], dtype=np.float64)
    dx = xy[:, 0:1] - xy[:, 0:1].T
    dy = xy[:, 1:2] - xy[:, 1:2].T
    mat = np.floor(np.hypot(dx, dy) + 0.5).astype(np.int64)
    np.fill_diagonal(mat, 0)
    return mat
