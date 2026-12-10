"""Automated tests for app.py helpers and Streamlit UI logic."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import _build_route_figure, _build_route_table_rows, _routes_to_csv_bytes
from cvrp import CVRPParseError, parse_vrp, solve, validate_solution

ROOT = Path(__file__).resolve().parent.parent


def test_app_initial_render_no_upload() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert any("Upload a `.vrp` file" in info.value for info in at.info)


def test_app_pipeline_valid_and_renamed_and_invalid() -> None:
    for path in (
        ROOT / "Instance_1.vrp",
        ROOT / "Instance_2.vrp",
        ROOT / "Instance_3.vrp",
        ROOT / "results" / "renamed_test_input.vrp",
    ):
        raw = path.read_bytes()
        inst = parse_vrp(raw)
        sol = solve(inst, time_limit=30.0, seed=42)
        rep = validate_solution(inst, sol)
        assert rep.is_valid, rep.violations

        fig = _build_route_figure(inst, sol)
        assert len(fig.data) >= len(sol.routes) + 1

        rows = _build_route_table_rows(inst, sol, rep)
        assert len(rows) == rep.vehicles_used

        csv_bytes = _routes_to_csv_bytes(rows)
        assert csv_bytes.startswith(b"Vehicle,Visit Sequence,Stops,Load,Capacity,Capacity Utilization (%),Route Distance")

    invalid_bytes = (ROOT / "results" / "invalid_test.vrp").read_bytes()
    try:
        parse_vrp(invalid_bytes)
        raise AssertionError("Expected CVRPParseError for invalid_test.vrp")
    except CVRPParseError:
        pass
