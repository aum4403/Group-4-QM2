"""Data foundation and solver package for the single-depot CVRP system."""

from cvrp.distance import compute_distance_matrix, euc_2d_distance, route_distance
from cvrp.models import CVRPInstance, CVRPSolution, ValidationReport
from cvrp.parser import CVRPParseError, parse_vrp, parse_vrp_file
from cvrp.solver import DeadlineTracker, solve
from cvrp.validator import validate_solution

__all__ = [
    "CVRPInstance",
    "CVRPParseError",
    "CVRPSolution",
    "DeadlineTracker",
    "ValidationReport",
    "compute_distance_matrix",
    "euc_2d_distance",
    "parse_vrp",
    "parse_vrp_file",
    "route_distance",
    "solve",
    "validate_solution",
]
