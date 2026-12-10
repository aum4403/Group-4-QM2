"""Tests for the CVRP solver (Clarke-Wright + 2-opt + relocate + swap) and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cvrp import parse_vrp, solve, validate_solution
from cvrp.algorithms.local_search import improve_routes
from cvrp.cli import main as cli_main
from cvrp.distance import compute_distance_matrix

SAMPLE_VRP = """\
NAME : sample-5
TYPE : CVRP
DIMENSION : 5
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 10 0
3 10 10
4 0 10
5 5 5
DEMAND_SECTION
1 0
2 4
3 4
4 4
5 4
DEPOT_SECTION
1
-1
EOF
"""


def test_solve_default_benchmark_and_valid() -> None:
    inst = parse_vrp(SAMPLE_VRP)
    sol = solve(inst, time_limit=30.0, seed=42)
    report = validate_solution(inst, sol)

    assert report.is_valid, report.violations
    assert sol.settings["mode"] == "default_benchmark"
    assert sol.settings["seed"] == 42
    assert sol.settings["time_limit"] == 30.0
    assert sol.settings["k_neighbors"] == 20
    assert 0.0 <= sol.best_found_time <= sol.elapsed_time < 30.0


def test_relocate_and_swap_improve_routes_respecting_capacity() -> None:
    # Depot at (0,0), route A has (10,0) and (-10,0), route B has (-10,1)
    # Moving (-10,0) to route B or swapping improves total distance.
    vrp_text = """\
NAME : ls-test
TYPE : CVRP
DIMENSION : 5
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 10 0
3 -10 0
4 -10 1
5 10 1
DEMAND_SECTION
1 0
2 5
3 4
4 5
5 4
DEPOT_SECTION
1
-1
EOF
"""
    inst = parse_vrp(vrp_text)
    dmat = compute_distance_matrix(inst)
    demands = np.array([inst.demands[nid] for nid in inst.node_ids], dtype=np.int64)

    # Deliberately crossed routes: [0, 1, 2, 0] (load 9) and [0, 3, 4, 0] (load 9)
    initial_routes = [[0, 1, 2, 0], [0, 3, 4, 0]]
    initial_dist = sum(
        sum(int(dmat[r[i], r[i + 1]]) for i in range(len(r) - 1))
        for r in initial_routes
    )
    improved_routes, improved_dist = improve_routes(
        routes=initial_routes,
        dist_matrix=dmat,
        demands=demands,
        depot_idx=0,
        capacity=inst.capacity,
        k_neighbors=20,
    )
    assert improved_dist < initial_dist
    for r in improved_routes:
        assert sum(int(demands[c]) for c in r[1:-1]) <= inst.capacity


def test_cli_runs_and_writes_json(tmp_path: Path) -> None:
    vrp_path = tmp_path / "sample.vrp"
    out_path = tmp_path / "out.json"
    vrp_path.write_text(SAMPLE_VRP, encoding="utf-8")

    rc = cli_main([str(vrp_path), "--time", "30", "--seed", "42", "--out", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["validation"]["is_valid"] is True
    assert data["settings"]["mode"] == "default_benchmark"
    assert data["total_distance"] == data["validation"]["recomputed_total_distance"]
