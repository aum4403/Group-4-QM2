"""Tests for the MVP CVRP solver (Clarke-Wright + 2-opt), deadline, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from cvrp import parse_vrp, solve, validate_solution
from cvrp.cli import main as cli_main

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
    assert 0.0 <= sol.best_found_time <= sol.elapsed_time < 30.0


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
