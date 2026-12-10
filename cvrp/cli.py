"""Command-line entry point for the CVRP solver."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Sequence

from cvrp.parser import parse_vrp_file
from cvrp.solver import solve
from cvrp.validator import validate_solution


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CVRP solver on a .vrp file, validate, print summary, and optionally save JSON."""
    parser = argparse.ArgumentParser(
        prog="python -m cvrp.cli",
        description="Solve a single-depot EUC_2D CVRP instance.",
    )
    parser.add_argument("vrp_file", type=Path, help="Path to the .vrp instance file.")
    parser.add_argument(
        "--time",
        type=float,
        default=30.0,
        help="Wall-clock optimization time limit in seconds (default: 30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON file path.",
    )
    args = parser.parse_args(argv)

    # Parsing stays outside the timed optimization section.
    instance = parse_vrp_file(args.vrp_file)
    vehicle_lb = math.ceil(instance.total_demand / instance.capacity)

    # Timed optimization section.
    solution = solve(instance, time_limit=args.time, seed=args.seed)

    # Post-run independent validation stays outside the timed section.
    report = validate_solution(instance, solution)

    mode_label = solution.settings.get("mode", "unknown")
    print(f"Instance        : {instance.name} ({args.vrp_file.name})")
    print(f"Benchmark Mode  : {mode_label}")
    print(f"Method          : {solution.settings.get('method')}")
    print(f"Total Distance  : {solution.total_distance}")
    print(f"Vehicles Used   : {report.vehicles_used} (Lower Bound: {vehicle_lb})")
    print(f"Elapsed Time    : {solution.elapsed_time:.6f} s (limit: {args.time:.2f} s)")
    print(f"Best Found Time : {solution.best_found_time:.6f} s")
    print(f"Validator       : {'PASS (feasible)' if report.is_valid else 'FAIL (infeasible)'}")
    if report.violations:
        for v in report.violations:
            print(f"  - VIOLATION: {v}")

    print("\nRoutes:")
    for idx, (route, dist, load) in enumerate(
        zip(solution.routes, report.route_distances, report.route_loads), start=1
    ):
        seq = " -> ".join(str(nid) for nid in route)
        print(f"  Route {idx:02d} (load {load}/{instance.capacity}, dist {dist}): {seq}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "instance": {
                "name": instance.name,
                "file": args.vrp_file.name,
                "dimension": instance.dimension,
                "capacity": instance.capacity,
                "total_demand": instance.total_demand,
                "vehicle_lower_bound": vehicle_lb,
            },
            "settings": solution.settings,
            "total_distance": solution.total_distance,
            "vehicles_used": report.vehicles_used,
            "elapsed_time_s": solution.elapsed_time,
            "best_found_time_s": solution.best_found_time,
            "routes": solution.routes,
            "validation": {
                "is_valid": report.is_valid,
                "violations": report.violations,
                "recomputed_total_distance": report.recomputed_total_distance,
                "route_distances": report.route_distances,
                "route_loads": report.route_loads,
                "customers_visited": report.customers_visited,
            },
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON result to: {args.out}")

    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
