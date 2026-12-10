# Vehicle Routing Decision-Support System (CVRP)

An interactive Streamlit decision-support application and reproducible CLI solver for the classical single-depot Capacitated Vehicle Routing Problem (CVRP) on TSPLIB `EUC_2D` instances.

## Purpose

- Upload any compatible standard `EUC_2D` `.vrp` file in memory (session-isolated, never saved to disk or shared caches).
- Obtain feasible routing plans within a strict 30-second monotonic wall-clock deadline.
- Inspect KPIs, an interactive coordinate route map, per-vehicle load/distance/utilization tables, an independent feasibility validation report, and export routes as CSV.

## Current Solution Method

- **Construction:** Parallel Clarke-Wright savings heuristic (`cvrp/algorithms/clarke_wright.py`), checking vehicle capacity on every merge.
- **Local Search:** Intra-route first-improvement 2-opt (`cvrp/algorithms/two_opt.py`).
- **Validation:** Independent post-run validator (`cvrp/validator.py`) recomputing all `EUC_2D` integer edge distances (`floor(sqrt(dx^2 + dy^2) + 0.5)`), customer coverage, depot start/end rules, and capacity limits.

## Default Benchmark Mode

- **Capacity:** Original instance capacity
- **Fleet:** Unrestricted homogeneous fleet
- **Objective:** Total integer `EUC_2D` distance (including both depot legs)
- **Optional Constraints:** None
- **Time Limit:** 30.0 seconds (monotonic `time.perf_counter`, starting before distance-matrix construction)
- **Seed:** `42` (current Clarke-Wright + 2-opt implementation is deterministic)

## Running Locally

Create and activate a virtual environment, install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run the Streamlit App

```bash
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Run the Reproducible CLI

```bash
.\.venv\Scripts\python.exe -m cvrp.cli path/to/instance.vrp --time 30 --seed 42 --out results/output.json
```

### Run Tests

```bash
.\.venv\Scripts\python.exe -m pytest -v
```
