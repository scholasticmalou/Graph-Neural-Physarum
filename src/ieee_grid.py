"""Load official MATPOWER IEEE power grid benchmarks as exact DC-Kirchhoff GraphBatch instances.

Physics correspondence (DC Power Flow <-> Kirchhoff Transport Network):
  - Bus voltage angles theta_i correspond to node potentials p_i.
  - Branch susceptance b_e = 1 / x_e corresponds to conductance / length = D_e / L_e.
  - Setting normalized corridor length L_e = x_eq_e / mean(x_eq) (with parallel lines
    combined via exact susceptance addition b_tot = sum_k 1 / |x_k|, x_eq = 1 / b_tot)
    means uniform allocation D_e = 1 recovers the exact physical MATPOWER DC susceptance
    ratios b_e = 1 / x_eq_e.
  - Exact single-line outage redistribution (DC LODF / PTDF) is mathematically identical to
    the Sherman-Morrison transfer-impedance N-1 energy in `src.physics`.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from .datasets import GraphBatch


IEEE_BENCHMARK_CASES = ("case14", "case30", "case57", "case118", "case300")
_ARCHIVE = Path("archive/raw_data/ieee_matpower")


def _archive_dir() -> Path:
    for start in (Path.cwd(), Path(__file__).resolve().parent.parent):
        for base in (start, *start.parents[:4]):
            path = base / _ARCHIVE
            if path.is_dir():
                return path
    raise FileNotFoundError(f"Could not locate {_ARCHIVE}; pass matpower_dir explicitly")


def _parse_matlab_matrix(text: str, field_name: str) -> np.ndarray:
    m = re.search(rf"mpc\.{field_name}\s*=\s*\[(.*?)\];", text, re.S)
    if not m:
        raise ValueError(f"Could not find mpc.{field_name} block in MATPOWER file")
    rows = []
    for raw in m.group(1).splitlines():
        line = raw.split("%")[0].strip().rstrip(";").strip()
        if not line:
            continue
        vals = [float(tok) for tok in line.replace(",", " ").split()]
        if vals:
            rows.append(vals)
    if not rows:
        raise ValueError(f"Empty mpc.{field_name} table")
    # Pad uneven rows if any optional trailing columns exist
    max_cols = max(len(r) for r in rows)
    mat = np.zeros((len(rows), max_cols), dtype=np.float64)
    for i, r in enumerate(rows):
        mat[i, : len(r)] = r
    return mat


def load_ieee_grid(
    name_or_path: str,
    *,
    matpower_dir: Optional[str | Path] = None,
    num_scenarios: int = 16,
    load_sigma: float = 0.25,
    gen_sigma: float = 0.20,
    seed: int = 2026,
    dtype: torch.dtype = torch.float32,
) -> Tuple[GraphBatch, Dict[str, Any]]:
    """Parse an official MATPOWER `case*.m` file into a balanced DC-Kirchhoff GraphBatch.

    Scenario 0 is the exact lossless DC base dispatch (slack-balanced MATPOWER Pg - Pd).
    Scenarios 1..K-1 are deterministic multi-dispatch operating points with log-normal
    nodal load fluctuations and capacity-weighted generator redispatch, strictly balanced
    (sum_i p_{i,k} == 0 for every scenario k).
    """
    if num_scenarios < 1:
        raise ValueError("num_scenarios must be >= 1")
    path = Path(name_or_path)
    if not path.is_file() and path.parent == Path("."):
        directory = _archive_dir() if matpower_dir is None else Path(matpower_dir)
        path = directory / (path if path.suffix else path.with_suffix(".m"))
    if not path.is_file():
        raise FileNotFoundError(f"MATPOWER file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    bus_mat = _parse_matlab_matrix(text, "bus")
    gen_mat = _parse_matlab_matrix(text, "gen")
    branch_mat = _parse_matlab_matrix(text, "branch")

    # Map original MATPOWER bus IDs -> contiguous 0..N-1 indices
    bus_ids = [int(round(row[0])) for row in bus_mat]
    bus_to_idx = {bid: i for i, bid in enumerate(bus_ids)}
    num_nodes = len(bus_ids)
    if len(bus_to_idx) != num_nodes:
        raise ValueError(f"Duplicate bus IDs in {path}")

    bus_types = np.asarray([int(round(row[1])) for row in bus_mat], dtype=np.int64)
    pd_mw = np.asarray(bus_mat[:, 2], dtype=np.float64)
    slack_candidates = np.where(bus_types == 3)[0]
    slack_idx = int(slack_candidates[0]) if len(slack_candidates) > 0 else 0

    # Active generators (status > 0)
    pg_mw = np.zeros(num_nodes, dtype=np.float64)
    pmax_mw = np.zeros(num_nodes, dtype=np.float64)
    active_gen_count = 0
    for row in gen_mat:
        status = float(row[7]) if len(row) > 7 else 1.0
        if status <= 0.0:
            continue
        b_idx = bus_to_idx[int(round(row[0]))]
        pg_mw[b_idx] += float(row[1])
        pmax_mw[b_idx] += max(float(row[8]), abs(float(row[1])), 1.0)
        active_gen_count += 1

    # Collapse parallel in-service branches via exact DC susceptance addition b_tot = sum(1/|x|)
    corridor_b: Dict[Tuple[int, int], float] = {}
    in_service_branches = 0
    for row in branch_mat:
        status = float(row[10]) if len(row) > 10 else 1.0
        if status <= 0.0:
            continue
        u = bus_to_idx[int(round(row[0]))]
        v = bus_to_idx[int(round(row[1]))]
        if u == v:
            continue
        in_service_branches += 1
        x_val = abs(float(row[3]))
        if not np.isfinite(x_val) or x_val < 1e-4:
            x_val = 1e-4
        key = (min(u, v), max(u, v))
        corridor_b[key] = corridor_b.get(key, 0.0) + 1.0 / x_val

    edges = np.asarray(sorted(corridor_b.keys()), dtype=np.int64)
    num_edges = len(edges)
    parallel_collapsed = in_service_branches - num_edges

    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from((int(u), int(v)) for u, v in edges)
    if not nx.is_connected(G):
        raise ValueError(f"Disconnected IEEE power grid graph in {path}")

    # Equivalent corridor reactance length L_e = x_eq / mean(x_eq), clipped below at 1e-3
    x_eq = np.asarray([1.0 / corridor_b[(int(u), int(v))] for u, v in edges], dtype=np.float64)
    x_mean = float(x_eq.mean())
    raw_lengths = np.clip(x_eq / x_mean, 1e-3, None)
    lengths = torch.tensor(raw_lengths, dtype=dtype).unsqueeze(0)

    # Deterministic 2D layout coordinates (for visualization / metadata only; physics is purely topological)
    pos_dict = nx.kamada_kawai_layout(G)
    coords = np.asarray([pos_dict[i] for i in range(num_nodes)], dtype=np.float64)

    # Construct K strictly balanced nodal power injection scenarios (MW -> RMS normalized)
    demands_np = np.zeros((num_nodes, num_scenarios), dtype=np.float64)
    p_base = pg_mw - pd_mw
    p_base[slack_idx] -= float(p_base.sum())
    demands_np[:, 0] = p_base

    # Case-specific deterministic RNG so scenarios are reproducible regardless of load order
    case_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(path.stem))
    rng = np.random.default_rng(seed + case_hash)
    gen_mask = pmax_mw > 0.0
    if not gen_mask.any():
        gen_mask[slack_idx] = True
        pmax_mw[slack_idx] = 1.0

    for k in range(1, num_scenarios):
        # Perturb nodal loads multiplicatively (preserving sign of any negative/net-gen loads)
        load_scale = np.exp(rng.normal(0.0, load_sigma, size=num_nodes))
        pd_k = pd_mw * load_scale
        # Perturb generator dispatch preferences weighted by available capacity pmax
        gen_pref = np.where(gen_mask, pmax_mw * np.exp(rng.normal(0.0, gen_sigma, size=num_nodes)), 0.0)
        gen_pref_sum = float(gen_pref.sum())
        total_load_k = float(pd_k.sum())
        if gen_pref_sum > 1e-12 and abs(total_load_k) > 1e-12:
            pg_k = total_load_k * (gen_pref / gen_pref_sum)
        else:
            pg_k = pg_mw.copy()
        p_k = pg_k - pd_k
        # Exact zero-sum balance on slack bus
        p_k[slack_idx] -= float(p_k.sum())
        demands_np[:, k] = p_k

    # Scale demands to unit RMS across active entries (matching SNDlib & synthetic scale invariance)
    rms = float(np.sqrt(np.mean(demands_np ** 2)))
    if not np.isfinite(rms) or rms <= 1e-12:
        raise ValueError(f"Degenerate zero power injections in {path}")
    demands_scaled = demands_np / rms

    bridges = sum(1 for _ in nx.bridges(G))
    batch = GraphBatch(
        edge_index=torch.tensor(edges.T, dtype=torch.long).unsqueeze(0),
        lengths=lengths,
        coords=torch.tensor(coords, dtype=dtype).unsqueeze(0),
        demands=torch.tensor(demands_scaled, dtype=dtype).unsqueeze(0),
        node_mask=torch.ones((1, num_nodes), dtype=torch.bool),
        edge_mask=torch.ones((1, num_edges), dtype=torch.bool),
        budget=lengths.sum(dim=1),
    )
    metadata = dict(
        name=path.stem,
        num_nodes=num_nodes,
        num_edges=num_edges,
        num_scenarios=num_scenarios,
        num_active_generators=active_gen_count,
        in_service_branches=in_service_branches,
        parallel_collapsed=parallel_collapsed,
        candidate_bridges=bridges,
        candidate_connectivity_n1=1.0 - bridges / num_edges,
        total_base_load_mw=float(pd_mw.sum()),
        slack_bus_id=bus_ids[slack_idx],
        raw_x_mean=x_mean,
        max_col_sum_err=float(np.max(np.abs(demands_np.sum(axis=0)))),
    )
    return batch, metadata


def load_ieee_suite(
    names=IEEE_BENCHMARK_CASES, **kwargs
) -> Dict[str, Tuple[GraphBatch, Dict[str, Any]]]:
    return {name: load_ieee_grid(name, **kwargs) for name in names}
