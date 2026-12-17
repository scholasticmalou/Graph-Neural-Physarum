"""
Planar Geometric Transport Network Dataset Generator (Delaunay Triangulations).

Generates physically realistic 2D planar candidate graphs with:
- Minimum-distance spatial sampling to avoid degenerate zero-length edges.
- Delaunay triangulation guaranteeing connected planar topologies.
- Scale-consistent material budget B = sum_e L_e (so uniform conductance D_unif == 1.0
  regardless of graph size N or cost exponent gamma).
- Four physically grounded demand regimes:
  1) "steady_single_source": 1 fixed source (+1) supplying all other N-1 nodes equally
     (Bohn & Magnasco 2007 / Katifori 2010 steady-state vascular benchmark; optimal tree).
  2) "fluctuating_moving_sink": K fluctuating scenarios where localized active sources/sinks
     shift across the domain (Katifori 2010 / Hu & Cai 2013 loop-inducing regime).
  3) "multicommodity_pairs": K random source-sink pairs (+1 / -1) per graph
     (Lonardi & De Bacco 2021/2024 multi-commodity optimal transport regime).
  4) "multicommodity_fullcover": source-sink pairs that cover every node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import torch
from scipy.spatial import Delaunay


@dataclass
class GraphBatch:
    edge_index: torch.Tensor   # [B, 2, M_max] long (u < v on valid edges)
    lengths: torch.Tensor      # [B, M_max] float (>0 on valid, 1.0 on padded)
    coords: torch.Tensor       # [B, N_max, 2] float
    demands: torch.Tensor      # [B, N_max, K] float (exact zero sum on valid nodes)
    node_mask: torch.Tensor    # [B, N_max] bool
    edge_mask: torch.Tensor    # [B, M_max] bool
    budget: torch.Tensor       # [B] float (= sum_e L_e so D_unif == 1.0)

    def to(self, device: torch.device | str) -> "GraphBatch":
        return GraphBatch(
            edge_index=self.edge_index.to(device),
            lengths=self.lengths.to(device),
            coords=self.coords.to(device),
            demands=self.demands.to(device),
            node_mask=self.node_mask.to(device),
            edge_mask=self.edge_mask.to(device),
            budget=self.budget.to(device),
        )

    def slice(self, indices: torch.Tensor | slice) -> "GraphBatch":
        return GraphBatch(
            edge_index=self.edge_index[indices],
            lengths=self.lengths[indices],
            coords=self.coords[indices],
            demands=self.demands[indices],
            node_mask=self.node_mask[indices],
            edge_mask=self.edge_mask[indices],
            budget=self.budget[indices],
        )

    @property
    def batch_size(self) -> int:
        return self.edge_index.shape[0]


def _sample_well_spaced_points(n_nodes: int, rng: np.random.Generator) -> np.ndarray:
    """Sample 2D points in [0, 1]^2 with a soft minimum spacing constraint."""
    min_dist = 0.55 / np.sqrt(max(n_nodes, 4))
    pts: List[np.ndarray] = []
    attempts = 0
    max_attempts = n_nodes * 100
    while len(pts) < n_nodes and attempts < max_attempts:
        cand = rng.uniform(0.05, 0.95, size=2)
        if not pts or min(np.linalg.norm(cand - p) for p in pts) >= min_dist:
            pts.append(cand)
        attempts += 1
    while len(pts) < n_nodes:
        pts.append(rng.uniform(0.05, 0.95, size=2))
    return np.asarray(pts, dtype=np.float64)


def _build_delaunay_edges(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique undirected edges (u < v) and Euclidean lengths."""
    tri = Delaunay(coords)
    edge_set = set()
    for simplex in tri.simplices:
        for i in range(3):
            u, v = int(simplex[i]), int(simplex[(i + 1) % 3])
            if u > v:
                u, v = v, u
            edge_set.add((u, v))
    edges = np.array(sorted(edge_set), dtype=np.int64)  # [M, 2]
    diff = coords[edges[:, 0]] - coords[edges[:, 1]]
    lengths = np.linalg.norm(diff, axis=-1).clip(min=1e-4)
    return edges, lengths


def recommended_fullcover_scenarios(n_nodes: int) -> int:
    """Recommend a scenario count for the full-cover regime at this graph size."""
    return max(16, int(round(0.8 * n_nodes)))


def _fullcover_demands(
    coords: np.ndarray, edges: np.ndarray, num_scenarios: int, rng: np.random.Generator,
) -> np.ndarray:
    """Cover all nodes first, then sample non-adjacent Delaunay pairs."""
    n_nodes = len(coords)
    cover_count = (n_nodes + 1) // 2
    if num_scenarios < cover_count:
        raise ValueError(f"multicommodity_fullcover requires at least {cover_count} scenarios for {n_nodes} nodes")

    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    threshold = 0.7 * np.median(distances)
    remaining = rng.permutation(n_nodes).tolist()
    pairs = []
    while len(remaining) > 1:
        source = remaining.pop(0)
        far = np.flatnonzero(distances[source, remaining] >= threshold)
        partner = int(far[0]) if len(far) else int(np.argmax(distances[source, remaining]))
        pairs.append((source, remaining.pop(partner)))

    for idx, (source, sink) in enumerate(pairs):
        if distances[source, sink] >= threshold:
            continue
        for other, (left, right) in enumerate(pairs):
            if other == idx:
                continue
            if distances[source, left] >= threshold and distances[sink, right] >= threshold:
                pairs[idx], pairs[other] = (source, left), (sink, right)
                break
            if distances[source, right] >= threshold and distances[sink, left] >= threshold:
                pairs[idx], pairs[other] = (source, right), (sink, left)
                break

    if remaining:
        source = remaining[0]
        pairs.append((source, int(np.argmax(distances[source]))))

    extra_count = num_scenarios - cover_count
    if extra_count:
        nonadjacent = np.triu(np.ones((n_nodes, n_nodes), dtype=bool), k=1)
        nonadjacent[edges[:, 0], edges[:, 1]] = False
        candidates = np.argwhere(nonadjacent)
        if not len(candidates):
            raise ValueError("multicommodity_fullcover has no non-adjacent pairs for extra scenarios")
        for left, right in candidates[rng.integers(len(candidates), size=extra_count)]:
            pairs.append((left, right) if rng.integers(2) else (right, left))

    sources, sinks = np.asarray(pairs).T
    demands = np.zeros((n_nodes, num_scenarios), dtype=np.float64)
    demands[sources, np.arange(num_scenarios)] = 1.0
    demands[sinks, np.arange(num_scenarios)] = -1.0
    return demands


def _generate_demands(
    coords: np.ndarray,
    regime: str,
    num_scenarios: int,
    rng: np.random.Generator,
    edges: np.ndarray | None = None,
) -> np.ndarray:
    """Generate K zero-sum demand scenarios of shape [N, K], normalized to unit total inflow."""
    if regime == "multicommodity_fullcover":
        if edges is None:
            edges, _ = _build_delaunay_edges(coords)
        return _fullcover_demands(coords, edges, num_scenarios, rng)
    N = coords.shape[0]
    demands = np.zeros((N, num_scenarios), dtype=np.float64)

    if regime == "steady_single_source":
        # Classic steady vascular / leaf benchmark: node closest to center is source (+1),
        # all other N-1 nodes are uniform sinks (-1/(N-1)).
        center = np.array([0.5, 0.5])
        src = int(np.argmin(np.linalg.norm(coords - center, axis=-1)))
        vec = np.full(N, -1.0 / (N - 1), dtype=np.float64)
        vec[src] = 1.0
        demands[:, :] = vec[:, None]

    elif regime == "fluctuating_moving_sink":
        # Fluctuating localized sinks (Katifori 2010 / Hu & Cai 2013):
        # Fixed central root source (+1), while each scenario activates a localized sink cluster
        # (1-3 nodes) plus a small background load, inducing strong spatial flow fluctuations.
        center = np.array([0.5, 0.5])
        src = int(np.argmin(np.linalg.norm(coords - center, axis=-1)))
        others = np.array([i for i in range(N) if i != src], dtype=np.int64)
        for k in range(num_scenarios):
            vec = np.zeros(N, dtype=np.float64)
            vec[src] = 1.0
            # Background uniform sink (20% of load) + fluctuating localized sink (80% of load)
            vec[others] -= 0.2 / len(others)
            n_active = min(len(others), int(rng.integers(1, 4)))
            chosen = rng.choice(others, size=n_active, replace=False)
            weights = rng.dirichlet(np.ones(n_active))
            vec[chosen] -= 0.8 * weights
            # Ensure exact zero sum
            vec[src] = -vec[others].sum()
            demands[:, k] = vec

    elif regime == "multicommodity_pairs":
        # Multi-commodity origin-destination pairs (Lonardi & De Bacco 2021/2024):
        # Each scenario picks a random (source, sink) pair separated by non-trivial distance.
        dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        median_d = np.median(dist_mat)
        for k in range(num_scenarios):
            # Prefer non-adjacent pairs so flows traverse multiple hops
            for _ in range(20):
                s, t = rng.choice(N, size=2, replace=False)
                if dist_mat[s, t] >= 0.7 * median_d:
                    break
            demands[s, k] = 1.0
            demands[t, k] = -1.0
    else:
        raise ValueError(f"Unknown demand regime: {regime}")

    return demands


def generate_delaunay_dataset(
    num_graphs: int,
    n_min: int,
    n_max: int,
    regime: str = "fluctuating_moving_sink",
    num_scenarios: int = 16,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> GraphBatch:
    """Generate a padded GraphBatch of planar Delaunay transport networks."""
    rng = np.random.default_rng(seed)
    graphs = []
    max_n = 0
    max_m = 0

    for _ in range(num_graphs):
        n = int(rng.integers(n_min, n_max + 1)) if n_max > n_min else n_min
        coords = _sample_well_spaced_points(n, rng)
        edges, lengths = _build_delaunay_edges(coords)
        demands = _generate_demands(coords, regime=regime, num_scenarios=num_scenarios, rng=rng, edges=edges)
        graphs.append((coords, edges, lengths, demands))
        max_n = max(max_n, n)
        max_m = max(max_m, edges.shape[0])

    B = num_graphs
    K = num_scenarios
    edge_index = torch.zeros((B, 2, max_m), dtype=torch.long)
    lengths_t = torch.ones((B, max_m), dtype=dtype)
    coords_t = torch.zeros((B, max_n, 2), dtype=dtype)
    demands_t = torch.zeros((B, max_n, K), dtype=dtype)
    node_mask = torch.zeros((B, max_n), dtype=torch.bool)
    edge_mask = torch.zeros((B, max_m), dtype=torch.bool)
    budget_t = torch.zeros((B,), dtype=dtype)

    for b, (coords, edges, lengths, demands) in enumerate(graphs):
        n = coords.shape[0]
        m = edges.shape[0]
        coords_t[b, :n] = torch.tensor(coords, dtype=dtype)
        demands_t[b, :n] = torch.tensor(demands, dtype=dtype)
        node_mask[b, :n] = True

        edge_index[b, 0, :m] = torch.tensor(edges[:, 0], dtype=torch.long)
        edge_index[b, 1, :m] = torch.tensor(edges[:, 1], dtype=torch.long)
        lengths_t[b, :m] = torch.tensor(lengths, dtype=dtype)
        edge_mask[b, :m] = True
        # Budget B = sum_e L_e so uniform reference conductance D_unif == 1.0 across all N & gamma
        budget_t[b] = float(lengths.sum())

    return GraphBatch(
        edge_index=edge_index,
        lengths=lengths_t,
        coords=coords_t,
        demands=demands_t,
        node_mask=node_mask,
        edge_mask=edge_mask,
        budget=budget_t,
    )
