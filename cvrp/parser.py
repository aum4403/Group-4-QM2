"""TSPLIB-format CVRP parser supporting EUC_2D instances from text or bytes."""

from __future__ import annotations

from pathlib import Path

from cvrp.models import CVRPInstance


class CVRPParseError(ValueError):
    """Raised when a .vrp input is malformed or unsupported."""


_SECTION_HEADERS = {
    "NODE_COORD_SECTION",
    "DEMAND_SECTION",
    "DEPOT_SECTION",
    "EOF",
}


def parse_vrp_file(path: str | Path) -> CVRPInstance:
    """Read and parse a .vrp file from disk."""
    raw = Path(path).read_bytes()
    return parse_vrp(raw)


def parse_vrp(source: str | bytes) -> CVRPInstance:
    """Parse TSPLIB CVRP content from raw text or bytes."""
    if isinstance(source, bytes):
        try:
            text = source.decode("utf-8")
        except UnicodeDecodeError:
            text = source.decode("latin-1")
    elif isinstance(source, str):
        text = source
    else:
        raise CVRPParseError(f"Expected str or bytes, got {type(source).__name__}.")

    if not text.strip():
        raise CVRPParseError("Input .vrp content is empty.")

    headers: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    node_ids: list[int] = []
    depot_candidates: list[int] = []
    seen_sections: set[str] = set()
    depot_terminated = False
    section: str | None = None

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        upper = line.upper()
        if upper == "EOF":
            seen_sections.add("EOF")
            break

        if upper in _SECTION_HEADERS:
            section = upper
            if section in seen_sections:
                raise CVRPParseError(f"Duplicate section '{section}' at line {line_no}.")
            seen_sections.add(section)
            continue

        if section is None:
            if ":" not in line:
                raise CVRPParseError(
                    f"Malformed header line {line_no}: '{line}' (expected 'KEY: value')."
                )
            key, value = line.split(":", 1)
            key = key.strip().upper()
            value = value.strip()
            if not key or not value:
                raise CVRPParseError(f"Empty header key or value at line {line_no}.")
            headers[key] = value
            continue

        if section == "NODE_COORD_SECTION":
            parts = line.split()
            if len(parts) != 3:
                raise CVRPParseError(
                    f"Malformed NODE_COORD_SECTION entry at line {line_no}: '{line}'."
                )
            node_id = _parse_int(parts[0], "node ID", line_no)
            x = _parse_float(parts[1], "x coordinate", line_no)
            y = _parse_float(parts[2], "y coordinate", line_no)
            if node_id in coords:
                raise CVRPParseError(
                    f"Duplicate node ID {node_id} in NODE_COORD_SECTION at line {line_no}."
                )
            coords[node_id] = (x, y)
            node_ids.append(node_id)

        elif section == "DEMAND_SECTION":
            parts = line.split()
            if len(parts) != 2:
                raise CVRPParseError(
                    f"Malformed DEMAND_SECTION entry at line {line_no}: '{line}'."
                )
            node_id = _parse_int(parts[0], "node ID", line_no)
            demand = _parse_int(parts[1], "demand", line_no)
            if demand < 0:
                raise CVRPParseError(
                    f"Negative demand {demand} for node {node_id} at line {line_no}."
                )
            if node_id in demands:
                raise CVRPParseError(
                    f"Duplicate node ID {node_id} in DEMAND_SECTION at line {line_no}."
                )
            demands[node_id] = demand

        elif section == "DEPOT_SECTION":
            if depot_terminated:
                raise CVRPParseError(
                    f"Unexpected data after -1 terminator in DEPOT_SECTION at line {line_no}."
                )
            parts = line.split()
            for token in parts:
                val = _parse_int(token, "depot ID", line_no)
                if val == -1:
                    depot_terminated = True
                    break
                depot_candidates.append(val)

    return _build_and_validate_instance(
        headers=headers,
        node_ids=node_ids,
        coords=coords,
        demands=demands,
        depot_candidates=depot_candidates,
        seen_sections=seen_sections,
        depot_terminated=depot_terminated,
    )


def _build_and_validate_instance(
    headers: dict[str, str],
    node_ids: list[int],
    coords: dict[int, tuple[float, float]],
    demands: dict[int, int],
    depot_candidates: list[int],
    seen_sections: set[str],
    depot_terminated: bool,
) -> CVRPInstance:
    for required in ("DIMENSION", "CAPACITY", "EDGE_WEIGHT_TYPE"):
        if required not in headers:
            raise CVRPParseError(f"Missing required header '{required}'.")

    edge_weight_type = headers["EDGE_WEIGHT_TYPE"].upper()
    if edge_weight_type != "EUC_2D":
        raise CVRPParseError(
            f"Unsupported EDGE_WEIGHT_TYPE '{headers['EDGE_WEIGHT_TYPE']}'. Only 'EUC_2D' is supported."
        )

    dimension = _parse_int(headers["DIMENSION"], "DIMENSION")
    capacity = _parse_int(headers["CAPACITY"], "CAPACITY")
    if dimension < 2:
        raise CVRPParseError(f"DIMENSION must be at least 2, got {dimension}.")
    if capacity <= 0:
        raise CVRPParseError(f"CAPACITY must be positive, got {capacity}.")

    for req_section in ("NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"):
        if req_section not in seen_sections:
            raise CVRPParseError(f"Missing required section '{req_section}'.")

    if len(coords) != dimension:
        raise CVRPParseError(
            f"NODE_COORD_SECTION has {len(coords)} nodes, expected DIMENSION={dimension}."
        )
    if len(demands) != dimension:
        raise CVRPParseError(
            f"DEMAND_SECTION has {len(demands)} entries, expected DIMENSION={dimension}."
        )
    if set(coords.keys()) != set(demands.keys()):
        missing_in_demand = sorted(set(coords.keys()) - set(demands.keys()))
        extra_in_demand = sorted(set(demands.keys()) - set(coords.keys()))
        raise CVRPParseError(
            "Node ID mismatch between NODE_COORD_SECTION and DEMAND_SECTION "
            f"(missing demands: {missing_in_demand[:5]}, extra demands: {extra_in_demand[:5]})."
        )

    if not depot_terminated:
        raise CVRPParseError("DEPOT_SECTION must be terminated by -1.")
    if len(depot_candidates) != 1:
        raise CVRPParseError(
            f"Expected exactly 1 depot in DEPOT_SECTION, found {len(depot_candidates)}."
        )

    depot_id = depot_candidates[0]
    if depot_id not in coords:
        raise CVRPParseError(f"Depot ID {depot_id} not found in NODE_COORD_SECTION.")
    if demands[depot_id] != 0:
        raise CVRPParseError(
            f"Depot node {depot_id} must have demand 0, got {demands[depot_id]}."
        )

    customer_ids = tuple(nid for nid in node_ids if nid != depot_id)
    name = headers.get("NAME", "unnamed")

    return CVRPInstance(
        name=name,
        dimension=dimension,
        capacity=capacity,
        edge_weight_type=edge_weight_type,
        depot_id=depot_id,
        node_ids=tuple(node_ids),
        coords=coords,
        demands=demands,
        customer_ids=customer_ids,
    )


def _parse_int(token: str, label: str, line_no: int | None = None) -> int:
    try:
        return int(token)
    except ValueError as exc:
        loc = f" at line {line_no}" if line_no is not None else ""
        raise CVRPParseError(f"Invalid integer for {label}{loc}: '{token}'.") from exc


def _parse_float(token: str, label: str, line_no: int | None = None) -> float:
    try:
        return float(token)
    except ValueError as exc:
        loc = f" at line {line_no}" if line_no is not None else ""
        raise CVRPParseError(f"Invalid number for {label}{loc}: '{token}'.") from exc
