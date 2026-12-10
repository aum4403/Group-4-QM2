"""Independent post-run validator for classical single-depot CVRP solutions."""

from __future__ import annotations

from collections import Counter

from cvrp.distance import euc_2d_distance
from cvrp.models import CVRPInstance, CVRPSolution, ValidationReport


def validate_solution(instance: CVRPInstance, solution: CVRPSolution) -> ValidationReport:
    """Independently recompute and verify every feasibility and distance requirement."""
    violations: list[str] = []
    valid_nodes = set(instance.node_ids)
    depot = instance.depot_id

    visit_counts: Counter[int] = Counter()
    route_distances: list[int] = []
    route_loads: list[int] = []
    recomputed_total = 0

    for idx, route in enumerate(solution.routes, start=1):
        if not route:
            violations.append(f"Route {idx} is empty.")
            route_distances.append(0)
            route_loads.append(0)
            continue

        unknown_nodes = [nid for nid in route if nid not in valid_nodes]
        if unknown_nodes:
            violations.append(
                f"Route {idx} contains unknown node ID(s): {unknown_nodes}."
            )

        if route[0] != depot or route[-1] != depot:
            violations.append(
                f"Route {idx} must start and end at depot {depot} "
                f"(got start={route[0]}, end={route[-1]})."
            )

        if len(route) < 3:
            violations.append(
                f"Route {idx} has no customer visits (length {len(route)})."
            )

        interior = route[1:-1] if len(route) >= 2 else []
        if depot in interior:
            violations.append(
                f"Route {idx} visits depot {depot} as an intermediate stop."
            )

        for nid in interior:
            if nid in valid_nodes and nid != depot:
                visit_counts[nid] += 1

        load = sum(instance.demands[nid] for nid in interior if nid in valid_nodes)
        route_loads.append(load)
        if load > instance.capacity:
            violations.append(
                f"Route {idx} exceeds capacity: load {load} > capacity {instance.capacity}."
            )

        if not unknown_nodes:
            dist = 0
            for i in range(len(route) - 1):
                x1, y1 = instance.coords[route[i]]
                x2, y2 = instance.coords[route[i + 1]]
                dist += euc_2d_distance(x1, y1, x2, y2)
        else:
            dist = 0
        route_distances.append(dist)
        recomputed_total += dist

    expected_customers = set(instance.customer_ids)
    missing = sorted(expected_customers - set(visit_counts.keys()))
    if missing:
        sample = missing[:10]
        suffix = f" (and {len(missing) - 10} more)" if len(missing) > 10 else ""
        violations.append(
            f"Missing {len(missing)} customer(s): {sample}{suffix}."
        )

    duplicates = sorted(cid for cid, cnt in visit_counts.items() if cnt > 1)
    if duplicates:
        dup_desc = ", ".join(f"{cid} (x{visit_counts[cid]})" for cid in duplicates[:10])
        violations.append(f"Duplicate customer visit(s): {dup_desc}.")

    if solution.total_distance != recomputed_total:
        violations.append(
            f"Reported total distance {solution.total_distance} does not match "
            f"recomputed total distance {recomputed_total}."
        )

    return ValidationReport(
        is_valid=len(violations) == 0,
        violations=violations,
        recomputed_total_distance=recomputed_total,
        route_distances=route_distances,
        route_loads=route_loads,
        customers_visited=sum(visit_counts.values()),
        vehicles_used=len(solution.routes),
    )
