"""Streamlit decision-support application for single-depot CVRP."""

from __future__ import annotations

import csv
import hashlib
import io
import math

import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

from cvrp import (
    CVRPInstance,
    CVRPParseError,
    CVRPSolution,
    ValidationReport,
    parse_vrp,
    solve,
    validate_solution,
)

_SESSION_KEYS = (
    "cvrp_file_sig",
    "cvrp_instance",
    "cvrp_parse_error",
    "cvrp_solution",
    "cvrp_report",
)

_ROUTE_PALETTE = (
    pc.qualitative.Dark24 + pc.qualitative.Light24 + pc.qualitative.Alphabet
)


def _clear_session_state() -> None:
    for key in _SESSION_KEYS:
        st.session_state.pop(key, None)


def _build_route_figure(instance: CVRPInstance, solution: CVRPSolution) -> go.Figure:
    fig = go.Figure()

    for r_idx, route in enumerate(solution.routes, start=1):
        color = _ROUTE_PALETTE[(r_idx - 1) % len(_ROUTE_PALETTE)]
        xs = [instance.coords[nid][0] for nid in route]
        ys = [instance.coords[nid][1] for nid in route]

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": 1.6},
                name=f"Route {r_idx}",
                legendgroup=f"route_{r_idx}",
                hoverinfo="skip",
                showlegend=True,
            )
        )

        cust_ids = route[1:-1]
        if cust_ids:
            cx = [instance.coords[cid][0] for cid in cust_ids]
            cy = [instance.coords[cid][1] for cid in cust_ids]
            hover_texts = [
                (
                    f"Customer ID: {cid}<br>"
                    f"Demand: {instance.demands[cid]}<br>"
                    f"Route: {r_idx}<br>"
                    f"Position in sequence: {pos} / {len(cust_ids)}"
                )
                for pos, cid in enumerate(cust_ids, start=1)
            ]
            fig.add_trace(
                go.Scatter(
                    x=cx,
                    y=cy,
                    mode="markers",
                    marker={"color": color, "size": 7, "line": {"width": 0.5, "color": "#222"}},
                    text=hover_texts,
                    hoverinfo="text",
                    name=f"Route {r_idx} stops",
                    legendgroup=f"route_{r_idx}",
                    showlegend=False,
                )
            )

    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            marker={
                "color": "#111111",
                "size": 15,
                "symbol": "star",
                "line": {"width": 1.5, "color": "#FFFFFF"},
            },
            text=[f"Depot (Node {instance.depot_id})<br>Coords: ({dx}, {dy})"],
            hoverinfo="text",
            name=f"Depot ({instance.depot_id})",
        )
    )

    fig.update_layout(
        title=f"Vehicle Routes — {instance.name}",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        height=620,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "v", "yanchor": "top", "y": 1, "xanchor": "left", "x": 1.02},
    )
    return fig


def _build_route_table_rows(
    instance: CVRPInstance,
    solution: CVRPSolution,
    report: ValidationReport,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, (route, dist, load) in enumerate(
        zip(solution.routes, report.route_distances, report.route_loads), start=1
    ):
        stops = max(0, len(route) - 2)
        util_pct = round((load / instance.capacity) * 100.0, 1) if instance.capacity > 0 else 0.0
        rows.append(
            {
                "Vehicle": f"Vehicle {idx}",
                "Visit Sequence": " -> ".join(str(nid) for nid in route),
                "Stops": stops,
                "Load": load,
                "Capacity": instance.capacity,
                "Capacity Utilization (%)": util_pct,
                "Route Distance": dist,
            }
        )
    return rows


def _routes_to_csv_bytes(rows: list[dict[str, object]]) -> bytes:
    buf = io.StringIO()
    if rows:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def main() -> None:
    st.set_page_config(
        page_title="CVRP Decision-Support System",
        layout="wide",
    )
    st.title("Vehicle Routing Decision-Support System (CVRP)")
    st.caption(
        "Privacy notice: Uploaded files and routing results are processed strictly in memory "
        "for your current session only. Do not upload confidential or personal data."
    )

    uploaded_file = st.file_uploader(
        "Upload a compatible standard EUC_2D CVRP (.vrp) file",
        type=["vrp"],
        help="Any filename is accepted as long as the content follows standard TSPLIB EUC_2D CVRP format.",
    )

    if uploaded_file is None:
        _clear_session_state()
        st.info(
            "Upload a `.vrp` file above to inspect the instance and run optimization "
            "in Default Benchmark Mode (30 s time limit, seed 42)."
        )
        return

    raw_bytes = uploaded_file.getvalue()
    file_sig = (
        uploaded_file.name,
        len(raw_bytes),
        hashlib.sha256(raw_bytes).hexdigest(),
    )

    if st.session_state.get("cvrp_file_sig") != file_sig:
        _clear_session_state()
        st.session_state["cvrp_file_sig"] = file_sig
        try:
            st.session_state["cvrp_instance"] = parse_vrp(raw_bytes)
        except CVRPParseError as exc:
            st.session_state["cvrp_parse_error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            st.session_state["cvrp_parse_error"] = f"Unexpected error parsing file: {exc}"

    parse_error = st.session_state.get("cvrp_parse_error")
    if parse_error:
        st.error(f"Invalid `.vrp` file ({uploaded_file.name}): {parse_error}")
        return

    instance: CVRPInstance = st.session_state["cvrp_instance"]
    vehicle_lb = math.ceil(instance.total_demand / instance.capacity)

    st.write(
        f"**Loaded:** `{uploaded_file.name}` | **Name:** `{instance.name}` | "
        f"**Customers:** {len(instance.customer_ids)} | **Capacity:** {instance.capacity} | "
        f"**Total Demand:** {instance.total_demand} | **Vehicle Lower Bound:** {vehicle_lb}"
    )

    if st.button("Solve (Benchmark Mode: 30 s, Seed 42)", type="primary"):
        with st.spinner("Optimizing routes in Default Benchmark Mode (30 s limit, seed 42)..."):
            solution = solve(instance, time_limit=30.0, seed=42)
            report = validate_solution(instance, solution)
        st.session_state["cvrp_solution"] = solution
        st.session_state["cvrp_report"] = report

    solution: CVRPSolution | None = st.session_state.get("cvrp_solution")
    report: ValidationReport | None = st.session_state.get("cvrp_report")

    if solution is None or report is None:
        st.info("Click **Solve (Benchmark Mode: 30 s, Seed 42)** to generate and validate routes.")
        return

    st.subheader("Benchmark Results")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Distance", f"{solution.total_distance:,}")
    c2.metric("Vehicles Used vs LB", f"{report.vehicles_used} / {vehicle_lb}")
    c3.metric("Elapsed Optimization Time", f"{solution.elapsed_time:.4f} s")
    c4.metric("Best-Found Time", f"{solution.best_found_time:.4f} s")
    c5.metric("Feasibility", "PASS (Feasible)" if report.is_valid else "FAIL (Infeasible)")

    st.subheader("Interactive Route Map")
    fig = _build_route_figure(instance, solution)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Route Summary Table")
    rows = _build_route_table_rows(instance, solution, report)
    st.dataframe(rows, use_container_width=True, hide_index=True)

    csv_bytes = _routes_to_csv_bytes(rows)
    st.download_button(
        label="Download Routes as CSV",
        data=csv_bytes,
        file_name=f"{instance.name}_routes.csv",
        mime="text/csv",
    )

    st.subheader("Independent Validator Report")
    if report.is_valid:
        st.success(
            f"Feasible solution verified: all {report.customers_visited} customers are visited "
            f"exactly once across {report.vehicles_used} vehicles; every route starts and ends at "
            f"depot {instance.depot_id} with no intermediate depot visits; all route loads stay "
            f"within capacity ({instance.capacity}); and the recomputed EUC_2D integer total "
            f"distance ({report.recomputed_total_distance:,}) matches the reported total."
        )
    else:
        st.error(
            "Infeasible solution detected by the independent validator:\n"
            + "\n".join(f"- {v}" for v in report.violations)
        )


if __name__ == "__main__":
    main()
