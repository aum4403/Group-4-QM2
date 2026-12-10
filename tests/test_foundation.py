"""Tests for the CVRP data foundation (parser, distance, solution, validator)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cvrp import (
    CVRPParseError,
    CVRPSolution,
    euc_2d_distance,
    parse_vrp,
    parse_vrp_file,
    route_distance,
    validate_solution,
)

ROOT = Path(__file__).resolve().parent.parent

SAMPLE_VRP = """\
NAME : sample-4
COMMENT : Test instance
TYPE : CVRP
DIMENSION: 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
  10  0   0
  20  3   4
  30  0   5
  40  6   8
DEMAND_SECTION
  10  0
  20  4
  30  5
  40  6
DEPOT_SECTION
  10
  -1
EOF
"""


def test_parse_str_and_bytes_with_custom_node_ids() -> None:
    inst_str = parse_vrp(SAMPLE_VRP)
    inst_bytes = parse_vrp(SAMPLE_VRP.encode("utf-8"))
    assert inst_str == inst_bytes
    assert inst_str.name == "sample-4"
    assert inst_str.dimension == 4
    assert inst_str.capacity == 10
    assert inst_str.depot_id == 10
    assert inst_str.customer_ids == (20, 30, 40)
    assert inst_str.total_demand == 15


def test_reject_non_euc_2d_and_malformed() -> None:
    bad_weight = SAMPLE_VRP.replace("EUC_2D", "EXPLICIT")
    with pytest.raises(CVRPParseError, match="EUC_2D"):
        parse_vrp(bad_weight)

    no_terminator = SAMPLE_VRP.replace("  -1\n", "")
    with pytest.raises(CVRPParseError, match="-1"):
        parse_vrp(no_terminator)

    bad_header = "NAME : broken\nDIMENSION : 3\n"
    with pytest.raises(CVRPParseError):
        parse_vrp(bad_header)


def test_euc_2d_rounding_and_route_distance() -> None:
    # sqrt(1^2 + 1^2) = 1.4142 -> floor(1.9142) = 1
    assert euc_2d_distance(0, 0, 1, 1) == 1
    # sqrt(1^2 + 2^2) = 2.2360 -> floor(2.7360) = 2
    assert euc_2d_distance(0, 0, 1, 2) == 2
    # Exact 3-4-5 triangle
    assert euc_2d_distance(0, 0, 3, 4) == 5

    inst = parse_vrp(SAMPLE_VRP)
    # 10(0,0) -> 20(3,4) [5] -> 10(0,0) [5] = 10
    assert route_distance([10, 20, 10], inst.coords) == 10


def _build_trivial_solution(inst) -> CVRPSolution:
    routes = [[inst.depot_id, cid, inst.depot_id] for cid in inst.customer_ids]
    total = sum(route_distance(r, inst.coords) for r in routes)
    return CVRPSolution(
        routes=routes,
        total_distance=total,
        elapsed_time=0.0,
        best_found_time=0.0,
        settings={"mode": "trivial_one_customer_per_route"},
    )


def test_validator_trivial_and_broken_on_sample() -> None:
    inst = parse_vrp(SAMPLE_VRP)
    sol = _build_trivial_solution(inst)
    report = validate_solution(inst, sol)
    assert report.is_valid
    assert report.violations == []
    assert report.customers_visited == 3
    assert report.vehicles_used == 3

    # Missing customer
    missing_sol = CVRPSolution(
        routes=sol.routes[:-1],
        total_distance=sum(route_distance(r, inst.coords) for r in sol.routes[:-1]),
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    r_missing = validate_solution(inst, missing_sol)
    assert not r_missing.is_valid
    assert any("Missing" in v for v in r_missing.violations)

    # Duplicate visit
    dup_routes = sol.routes + [[10, 20, 10]]
    dup_sol = CVRPSolution(
        routes=dup_routes,
        total_distance=sum(route_distance(r, inst.coords) for r in dup_routes),
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    r_dup = validate_solution(inst, dup_sol)
    assert not r_dup.is_valid
    assert any("Duplicate" in v for v in r_dup.violations)

    # Capacity overload (4 + 5 + 6 = 15 > 10)
    over_routes = [[10, 20, 30, 40, 10]]
    over_sol = CVRPSolution(
        routes=over_routes,
        total_distance=route_distance(over_routes[0], inst.coords),
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    r_over = validate_solution(inst, over_sol)
    assert not r_over.is_valid
    assert any("exceeds capacity" in v for v in r_over.violations)

    # Wrong total distance
    wrong_total_sol = CVRPSolution(
        routes=sol.routes,
        total_distance=sol.total_distance + 1,
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    r_wrong = validate_solution(inst, wrong_total_sol)
    assert not r_wrong.is_valid
    assert any("does not match" in v for v in r_wrong.violations)


@pytest.mark.parametrize("filename", ["Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp"])
def test_instructor_instances_trivial_and_broken(filename: str) -> None:
    path = ROOT / filename
    inst = parse_vrp_file(path)
    assert inst.edge_weight_type == "EUC_2D"
    assert inst.dimension > 1
    assert inst.capacity > 0
    assert max(inst.demands[c] for c in inst.customer_ids) <= inst.capacity

    trivial = _build_trivial_solution(inst)
    ok_report = validate_solution(inst, trivial)
    assert ok_report.is_valid, ok_report.violations
    assert ok_report.customers_visited == len(inst.customer_ids)

    # Missing customer
    miss_routes = trivial.routes[:-1]
    miss_sol = CVRPSolution(
        routes=miss_routes,
        total_distance=sum(route_distance(r, inst.coords) for r in miss_routes),
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    assert any("Missing" in v for v in validate_solution(inst, miss_sol).violations)

    # Duplicate visit
    dup_routes = trivial.routes + [trivial.routes[0]]
    dup_sol = CVRPSolution(
        routes=dup_routes,
        total_distance=sum(route_distance(r, inst.coords) for r in dup_routes),
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    assert any("Duplicate" in v for v in validate_solution(inst, dup_sol).violations)

    # Overload: pack customers until load > capacity
    packed: list[int] = [inst.depot_id]
    load = 0
    idx = 0
    while load <= inst.capacity and idx < len(inst.customer_ids):
        cid = inst.customer_ids[idx]
        packed.append(cid)
        load += inst.demands[cid]
        idx += 1
    packed.append(inst.depot_id)
    remaining_routes = [[inst.depot_id, cid, inst.depot_id] for cid in inst.customer_ids[idx:]]
    over_routes = [packed] + remaining_routes
    over_sol = CVRPSolution(
        routes=over_routes,
        total_distance=sum(route_distance(r, inst.coords) for r in over_routes),
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    assert any("exceeds capacity" in v for v in validate_solution(inst, over_sol).violations)

    # Wrong total distance
    wrong_sol = CVRPSolution(
        routes=trivial.routes,
        total_distance=trivial.total_distance + 10,
        elapsed_time=0.0,
        best_found_time=0.0,
    )
    assert any("does not match" in v for v in validate_solution(inst, wrong_sol).violations)
