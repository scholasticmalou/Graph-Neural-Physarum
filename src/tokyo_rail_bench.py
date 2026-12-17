"""Tokyo Metropolitan Rail Network Benchmark (Tero et al., Science 2010 homage).

Reconstructs the 36-city Kanto railway hub network with:
  - Exact geographic coordinates (lon, lat) and population weights from `archive/raw_data/tokyo_rail.py`.
  - Tokyo Bay open-water geometric barrier.
  - Purely label-free gravitational all-pairs commuting demand matrix (K = 630 OD pairs,
    W_ij = w_i * w_j / (d_ij + 15 km)^0.8).
  - JR adjacency on the frozen candidate graph for post-hoc overlap and a separate
    label-informed allocation on the same graph.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay
import torch

from .datasets import GraphBatch
from .physics import project_budget


STATIONS = [
    {"name": "Tokyo",      "lon": 139.7671, "lat": 35.6812, "weight": 5.0},
    {"name": "Shinagawa",  "lon": 139.7388, "lat": 35.6285, "weight": 3.0},
    {"name": "Akabane",    "lon": 139.7209, "lat": 35.7777, "weight": 2.5},
    {"name": "Kawasaki",   "lon": 139.7029, "lat": 35.5308, "weight": 3.5},
    {"name": "Yokohama",   "lon": 139.6380, "lat": 35.4437, "weight": 4.5},
    {"name": "Ofuna",      "lon": 139.5312, "lat": 35.3531, "weight": 2.0},
    {"name": "Fujisawa",   "lon": 139.4888, "lat": 35.3388, "weight": 2.5},
    {"name": "Kamakura",   "lon": 139.5506, "lat": 35.3190, "weight": 2.0},
    {"name": "Odawara",    "lon": 139.1578, "lat": 35.2558, "weight": 2.5},
    {"name": "Atsugi",     "lon": 139.3644, "lat": 35.4429, "weight": 2.2},
    {"name": "Machida",    "lon": 139.4457, "lat": 35.5420, "weight": 2.8},
    {"name": "Sagamihara", "lon": 139.3732, "lat": 35.5714, "weight": 2.8},
    {"name": "Hachioji",   "lon": 139.3389, "lat": 35.6558, "weight": 3.2},
    {"name": "Tachikawa",  "lon": 139.4137, "lat": 35.6979, "weight": 3.0},
    {"name": "Ome",        "lon": 139.2758, "lat": 35.7899, "weight": 1.5},
    {"name": "Tokorozawa", "lon": 139.4691, "lat": 35.7994, "weight": 2.6},
    {"name": "Urawa",      "lon": 139.6571, "lat": 35.8598, "weight": 2.5},
    {"name": "Omiya",      "lon": 139.6240, "lat": 35.9063, "weight": 4.0},
    {"name": "Kawagoe",    "lon": 139.4853, "lat": 35.9073, "weight": 2.5},
    {"name": "Kumagaya",   "lon": 139.3886, "lat": 36.1473, "weight": 2.2},
    {"name": "Takasaki",   "lon": 139.0128, "lat": 36.3225, "weight": 2.8},
    {"name": "Maebashi",   "lon": 139.0634, "lat": 36.3895, "weight": 2.2},
    {"name": "Ashikaga",   "lon": 139.4528, "lat": 36.3339, "weight": 1.8},
    {"name": "Sano",       "lon": 139.5806, "lat": 36.3153, "weight": 1.8},
    {"name": "Koga",       "lon": 139.7042, "lat": 36.1969, "weight": 1.8},
    {"name": "Oyama",      "lon": 139.8080, "lat": 36.3130, "weight": 2.4},
    {"name": "Utsunomiya", "lon": 139.8984, "lat": 36.5590, "weight": 3.0},
    {"name": "Matsudo",    "lon": 139.9038, "lat": 35.7877, "weight": 2.5},
    {"name": "Kashiwa",    "lon": 139.9708, "lat": 35.8617, "weight": 3.0},
    {"name": "Toride",     "lon": 140.0633, "lat": 35.8950, "weight": 1.8},
    {"name": "Tsukuba",    "lon": 140.0764, "lat": 36.0835, "weight": 2.5},
    {"name": "Tsuchiura",  "lon": 140.2030, "lat": 36.0792, "weight": 2.0},
    {"name": "Ichikawa",   "lon": 139.9078, "lat": 35.7208, "weight": 2.5},
    {"name": "Funabashi",  "lon": 139.9856, "lat": 35.7003, "weight": 3.2},
    {"name": "Chiba",      "lon": 140.1063, "lat": 35.6073, "weight": 3.8},
    {"name": "Narita",     "lon": 140.3188, "lat": 35.7767, "weight": 2.5},
]

REAL_JR_EDGES = [
    ("Tokyo", "Shinagawa"), ("Shinagawa", "Kawasaki"), ("Kawasaki", "Yokohama"),
    ("Yokohama", "Ofuna"), ("Ofuna", "Fujisawa"), ("Fujisawa", "Odawara"),
    ("Ofuna", "Kamakura"),
    ("Tokyo", "Tachikawa"), ("Tachikawa", "Hachioji"), ("Hachioji", "Ome"),
    ("Tokyo", "Akabane"), ("Akabane", "Urawa"), ("Urawa", "Omiya"),
    ("Omiya", "Kumagaya"), ("Kumagaya", "Takasaki"), ("Takasaki", "Maebashi"),
    ("Omiya", "Koga"), ("Koga", "Oyama"), ("Oyama", "Utsunomiya"),
    ("Maebashi", "Ashikaga"), ("Ashikaga", "Sano"), ("Sano", "Oyama"),
    ("Tokyo", "Matsudo"), ("Matsudo", "Kashiwa"), ("Kashiwa", "Toride"),
    ("Toride", "Tsuchiura"), ("Akabane", "Matsudo"), ("Kashiwa", "Tsukuba"),
    ("Tokyo", "Ichikawa"), ("Ichikawa", "Funabashi"), ("Funabashi", "Chiba"),
    ("Chiba", "Narita"),
    ("Yokohama", "Machida"), ("Machida", "Hachioji"),
    ("Kawasaki", "Tachikawa"),
    ("Hachioji", "Sagamihara"), ("Sagamihara", "Machida"),
    ("Atsugi", "Machida"), ("Fujisawa", "Atsugi"),
    ("Hachioji", "Kawagoe"), ("Kawagoe", "Omiya"),
    ("Tachikawa", "Tokorozawa"), ("Tokorozawa", "Kawagoe"),
    ("Urawa", "Matsudo"), ("Matsudo", "Funabashi"),
    ("Omiya", "Kashiwa"),
]

TOKYO_BAY_BARRIERS = [
    ((139.65, 35.40), (140.00, 35.50)),
    ((139.70, 35.30), (139.95, 35.35)),
]


def _geo_distance_km(p1: np.ndarray, p2: np.ndarray) -> float:
    lat_mid = np.radians(0.5 * (p1[1] + p2[1]))
    dx = (p1[0] - p2[0]) * 111.320 * np.cos(lat_mid)
    dy = (p1[1] - p2[1]) * 110.574
    return float(np.sqrt(dx * dx + dy * dy))


def _ccw(a, b, c) -> bool:
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def _crosses_tokyo_bay(p1, p2) -> bool:
    for b0, b1 in TOKYO_BAY_BARRIERS:
        if (_ccw(p1, b0, b1) != _ccw(p2, b0, b1)) and (_ccw(p1, p2, b0) != _ccw(p1, p2, b1)):
            return True
    return False


def load_tokyo_rail_network(
    *,
    gravity_beta: float = 0.8,
    distance_soft_km: float = 15.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[GraphBatch, Dict[str, Any]]:
    """Build the 36-city Kanto Tokyo Rail GraphBatch with label-free all-pairs gravity demand."""
    n_nodes = len(STATIONS)
    coords = np.asarray([[s["lon"], s["lat"]] for s in STATIONS], dtype=np.float64)
    weights = np.asarray([s["weight"] for s in STATIONS], dtype=np.float64)
    name2idx = {s["name"]: i for i, s in enumerate(STATIONS)}

    # Pure Delaunay candidates excluding Tokyo Bay open-water crossings
    tri = Delaunay(coords)
    delaunay_edges = set()
    for simp in tri.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            u, v = int(simp[a]), int(simp[b])
            if u > v:
                u, v = v, u
            if not _crosses_tokyo_bay(coords[u], coords[v]):
                delaunay_edges.add((u, v))

    jr_edge_set = set()
    for u_name, v_name in REAL_JR_EDGES:
        u, v = name2idx[u_name], name2idx[v_name]
        if u > v:
            u, v = v, u
        jr_edge_set.add((u, v))

    jr_in_delaunay = len(jr_edge_set & delaunay_edges)
    all_edges = sorted(delaunay_edges)
    n_edges = len(all_edges)

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    raw_km = np.asarray([_geo_distance_km(coords[u], coords[v]) for u, v in all_edges], dtype=np.float64)
    for (u, v), km in zip(all_edges, raw_km):
        G.add_edge(u, v, weight=float(km))
    if not nx.is_connected(G):
        raise RuntimeError("Tokyo candidate graph is disconnected")

    mean_km = float(raw_km.mean())
    lengths = torch.tensor(raw_km / mean_km, dtype=dtype).unsqueeze(0)
    jr_mask = np.asarray([e in jr_edge_set for e in all_edges], dtype=bool)

    # All-pairs population gravity OD demands (K = 36*35/2 = 630 pairs).
    pairs = []
    vals = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            dist_km = _geo_distance_km(coords[i], coords[j])
            w_ij = (weights[i] * weights[j]) / ((dist_km + distance_soft_km) ** gravity_beta)
            pairs.append((i, j))
            vals.append(w_ij)
    vals_arr = np.asarray(vals, dtype=np.float64)
    vals_norm = vals_arr / np.sqrt(np.mean(vals_arr ** 2))
    K = len(pairs)
    demands = torch.zeros((1, n_nodes, K), dtype=dtype)
    for k, ((i, j), v_k) in enumerate(zip(pairs, vals_norm)):
        demands[0, i, k] = float(v_k)
        demands[0, j, k] = -float(v_k)

    batch = GraphBatch(
        edge_index=torch.tensor(all_edges, dtype=torch.long).t().unsqueeze(0),
        lengths=lengths,
        coords=torch.tensor(coords, dtype=dtype).unsqueeze(0),
        demands=demands,
        node_mask=torch.ones((1, n_nodes), dtype=torch.bool),
        edge_mask=torch.ones((1, n_edges), dtype=torch.bool),
        budget=lengths.sum(dim=1),
    )

    meta = {
        "name": "Tokyo_Rail_Kanto36",
        "num_nodes": n_nodes,
        "num_edges": n_edges,
        "candidate_protocol": "geographic_delaunay_v1",
        "num_jr_edges": len(jr_edge_set),
        "num_jr_edges_in_candidates": int(jr_mask.sum()),
        "jr_candidate_coverage": jr_in_delaunay / len(jr_edge_set) if jr_edge_set else 0.0,
        "jr_in_pure_delaunay": int(jr_in_delaunay),
        "num_demands": K,
        "mean_edge_km": mean_km,
        "station_names": [s["name"] for s in STATIONS],
        "station_weights": weights.tolist(),
        "coords_lonlat": coords.tolist(),
        "edges": [[int(u), int(v)] for u, v in all_edges],
        "edge_km": raw_km.tolist(),
        "jr_mask": jr_mask.tolist(),
    }
    return batch, meta


def make_real_jr_conductance(
    batch: GraphBatch,
    jr_mask: List[bool],
    *,
    gamma: float = 0.5,
    d_min: float = 1e-4,
) -> torch.Tensor:
    """Allocate equal-budget conductance using JR labels on the candidate graph."""
    device = batch.lengths.device
    dtype = batch.lengths.dtype
    jm = torch.tensor(jr_mask, dtype=torch.bool, device=device).unsqueeze(0)
    raw = torch.where(jm, torch.ones_like(batch.lengths), torch.full_like(batch.lengths, d_min))
    return project_budget(raw, batch.lengths, batch.budget, gamma, edge_mask=batch.edge_mask, d_min=d_min)
