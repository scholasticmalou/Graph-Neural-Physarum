"""Load archived SNDlib topologies as continuous transport graph batches."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple
import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay
import torch

from .datasets import GraphBatch


SNDLIB_BENCHMARK_NETWORKS = (
    "abilene", "polska", "atlanta", "geant", "france", "norway", "india35",
    "cost266", "germany50", "zib54", "ta2", "brain",
)

_ARCHIVE = Path("archive/raw_data/sndlib_xml/sndlib-networks-xml")
_NS = {"": "http://sndlib.zib.de/network"}


def _archive_dir() -> Path:
    for start in (Path.cwd(), Path(__file__).resolve().parent.parent):
        for base in (start, *start.parents[:4]):
            path = base / _ARCHIVE
            if path.is_dir():
                return path
    raise FileNotFoundError(f"Could not locate {_ARCHIVE}; pass sndlib_dir explicitly")


def _edge_lengths(coords: np.ndarray, edges: np.ndarray, coordinates_type: str) -> np.ndarray:
    start, end = coords[edges[:, 0]], coords[edges[:, 1]]
    if coordinates_type != "geographical":
        return np.linalg.norm(end - start, axis=1)
    start, end = np.radians(start), np.radians(end)
    dlon, dlat = (end - start).T
    hav = np.sin(dlat / 2) ** 2 + np.cos(start[:, 1]) * np.cos(end[:, 1]) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(hav.clip(0, 1)))


def load_sndlib_network(
    name_or_path: str,
    *,
    sndlib_dir: Optional[str | Path] = None,
    candidate_mode: str = "real_only",
    demand_weighting: str = "volume",
    dtype: torch.dtype = torch.float32,
) -> Tuple[GraphBatch, Dict[str, Any]]:
    """Preserve OD rows and collapse parallel links to unique candidate edges."""
    if candidate_mode not in ("real_only", "real_plus_delaunay"):
        raise ValueError(f"Unknown candidate_mode: {candidate_mode}")
    if demand_weighting not in ("volume", "unit"):
        raise ValueError(f"Unknown demand_weighting: {demand_weighting}")
    if not dtype.is_floating_point:
        raise ValueError("dtype must be a floating-point dtype")

    path = Path(name_or_path)
    if not path.is_file() and path.parent == Path("."):
        directory = _archive_dir() if sndlib_dir is None else Path(sndlib_dir)
        path = directory / (path if path.suffix else path.with_suffix(".xml"))
    root = ET.parse(path).getroot()
    nodes = root.find("networkStructure/nodes", _NS)
    if nodes is None or len(nodes) < 2:
        raise ValueError(f"Expected at least two SNDlib nodes in {path}")
    coordinates_type = nodes.get("coordinatesType", "")
    node_ids = [node.attrib["id"] for node in nodes]
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    coords = np.array([[float(node.findtext(f"coordinates/{axis}", namespaces=_NS))
                        for axis in ("x", "y")] for node in nodes])
    if len(node_index) != len(node_ids) or not np.isfinite(coords).all():
        raise ValueError(f"Duplicate node IDs or nonfinite coordinates in {path}")

    def endpoints(element: ET.Element) -> tuple[int, int]:
        return (node_index[element.findtext("source", namespaces=_NS)],
                node_index[element.findtext("target", namespaces=_NS)])

    graph = nx.Graph()
    graph.add_nodes_from(range(len(node_ids)))
    for link in root.findall("networkStructure/links/link", _NS):
        source, target = endpoints(link)
        if source != target:
            graph.add_edge(source, target)
    if candidate_mode == "real_plus_delaunay":
        for first, second, third in Delaunay(coords).simplices:
            graph.add_edges_from(((first, second), (second, third), (first, third)))
    if not nx.is_connected(graph):
        raise ValueError(f"Disconnected SNDlib candidate graph in {path}")
    edges = np.asarray(sorted((min(source, target), max(source, target))
                              for source, target in graph.edges()))
    raw_lengths = _edge_lengths(coords, edges, coordinates_type)
    raw_length_mean = float(raw_lengths.mean())
    if not np.isfinite(raw_length_mean) or raw_length_mean <= 0:
        raise ValueError(f"Expected a finite positive mean edge length in {path}")
    lengths = torch.tensor((raw_lengths / raw_length_mean).clip(min=1e-4), dtype=dtype).unsqueeze(0)

    demand_rows = []
    for demand in root.findall("demands/demand", _NS):
        source, target = endpoints(demand)
        value = float(demand.findtext("demandValue", namespaces=_NS))
        if source != target and value > 0 and np.isfinite(value):
            demand_rows.append((source, target, value))
    if not demand_rows:
        raise ValueError(f"No positive non-self OD demands in {path}")
    sources, targets, values = map(np.asarray, zip(*demand_rows))
    scaled = values / values.max()
    magnitudes = scaled / np.sqrt(np.mean(scaled ** 2)) if demand_weighting == "volume" else np.ones_like(values)
    num_nodes, num_edges, num_demands = len(node_ids), len(edges), len(values)
    demands = torch.zeros((1, num_nodes, num_demands), dtype=dtype)
    columns = torch.arange(num_demands)
    weights = torch.tensor(magnitudes, dtype=dtype)
    demands[0, torch.from_numpy(sources), columns] = weights
    demands[0, torch.from_numpy(targets), columns] = -weights

    bridges = sum(1 for _ in nx.bridges(graph))
    batch = GraphBatch(
        edge_index=torch.tensor(edges.T, dtype=torch.long).unsqueeze(0),
        lengths=lengths,
        coords=torch.tensor(coords, dtype=dtype).unsqueeze(0),
        demands=demands,
        node_mask=torch.ones((1, num_nodes), dtype=torch.bool),
        edge_mask=torch.ones((1, num_edges), dtype=torch.bool),
        budget=lengths.sum(dim=1),
    )
    metadata = dict(
        name=path.stem, num_nodes=num_nodes, num_edges=num_edges, num_demands=num_demands,
        candidate_bridges=bridges, candidate_connectivity_n1=1.0 - bridges / num_edges,
        demand_skew_ratio=float(values.max() / np.median(values)), node_ids=node_ids,
        raw_coords=coords, raw_length_mean=raw_length_mean, coordinates_type=coordinates_type,
    )
    return batch, metadata


def load_sndlib_suite(names=SNDLIB_BENCHMARK_NETWORKS, **kwargs) -> Dict[str, Tuple[GraphBatch, Dict[str, Any]]]:
    return {name: load_sndlib_network(name, **kwargs) for name in names}
