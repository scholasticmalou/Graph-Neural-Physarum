"""Strict deterministic execution freeze and provenance capture for Stage 5.x experiments.

Addresses GPU nondeterminism identified in Pescara boundary pressure verification
(docs/GENFP_RESEARCH_DIRECTION.md §4) by freezing cuBLAS workspace, disabling TF32,
enabling deterministic algorithms, and recording SHA-256 provenance of code & weights.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import torch


class CacheMismatchError(RuntimeError):
    """Raised when a cached artifact's fingerprint does not match the active run configuration."""


def enable_strict_determinism(seed: int = 0) -> Dict[str, Any]:
    """Freeze CPU/CUDA RNGs and deterministic kernels; return provenance dict."""
    # Must be set before first cuBLAS call in the process; also export in shell launcher
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "seed": int(seed),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "device_name": gpu_name,
    }


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance(repo_root: Optional[Path | str] = None) -> Dict[str, Any]:
    """Best-effort capture of git HEAD SHA and dirty status without failing outside git repos."""
    cwd = str(Path(repo_root)) if repo_root is not None else None
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"git_head": head, "git_dirty": bool(porcelain)}
    except Exception:
        return {"git_head": None, "git_dirty": None}


def collect_provenance(
    source_files: Optional[Iterable[Path | str]] = None,
    checkpoint_files: Optional[Iterable[Path | str]] = None,
    det_cfg: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "determinism": det_cfg or {},
        **_git_provenance(repo_root),
    }
    if source_files is not None:
        out["source_sha256"] = {
            str(Path(p)): sha256_file(p) for p in source_files if Path(p).is_file()
        }
    if checkpoint_files is not None:
        out["checkpoint_sha256"] = {
            str(Path(p)): sha256_file(p) for p in checkpoint_files if Path(p).is_file()
        }
    return out


def sha256_json(obj: Any) -> str:
    """Canonical SHA-256 digest of any JSON-serializable configuration or reference payload."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_tensors(named_tensors: Mapping[str, Optional[torch.Tensor]]) -> str:
    """Deterministic SHA-256 over tensor names, shapes, dtypes, and exact raw bytes."""
    h = hashlib.sha256()
    for name in sorted(named_tensors.keys()):
        t = named_tensors[name]
        h.update(name.encode("utf-8"))
        if t is None:
            h.update(b"<NONE>")
            continue
        arr = t.detach().cpu().contiguous()
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        # Convert bool / numeric tensors to raw bytes cleanly via numpy view
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def batch_fingerprint(batch: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint for EVERY tensor field of a GraphBatch or WaterNetworkBatch.

    Dynamically inspects dataclass fields (explicitly covering `h_min_node`, `h_min`, `elevations`,
    `res_mask`, `res_heads_node`, `non_bridge_mask`, `d_ref`, `coords`, etc.) so no pressure
    threshold or input tensor can ever be omitted silently.
    """
    fields: Dict[str, Optional[torch.Tensor]] = {}
    if is_dataclass(batch):
        for f in dataclass_fields(batch):
            val = getattr(batch, f.name)
            if isinstance(val, torch.Tensor) or val is None:
                fields[f.name] = val
    else:
        for attr in (
            "edge_index", "lengths", "demands", "budget", "node_mask", "edge_mask",
            "roughness", "res_idx", "res_head", "res_mask", "res_heads_node",
            "h_min", "h_min_node", "elevations", "non_bridge_mask", "d_ref", "coords",
        ):
            if hasattr(batch, attr):
                val = getattr(batch, attr)
                if isinstance(val, torch.Tensor) or val is None:
                    fields[attr] = val
    if not any(isinstance(v, torch.Tensor) for v in fields.values()):
        raise ValueError(f"Cannot fingerprint batch of type {type(batch).__name__}: no tensor fields found")
    return sha256_tensors(fields)


def model_weights_sha256(model: Any) -> str:
    """Deterministic SHA-256 of the ACTUAL in-memory loaded weights (and scalar config for ConstantScaleUpdater)."""
    if model is None:
        return sha256_json({"type": "None"})
    if isinstance(model, torch.nn.Module):
        sd = model.state_dict()
        meta: Dict[str, Any] = {"type": type(model).__name__}
        for attr in ("scale_value", "s_max", "feature_subset", "hidden_dim", "consistency_beta"):
            if hasattr(model, attr):
                meta[attr] = getattr(model, attr)
        if sd:
            return sha256_json({"meta": meta, "state_dict_sha256": sha256_tensors(sd)})
        return sha256_json({"meta": meta, "state_dict_sha256": "empty"})
    return sha256_json({"type": type(model).__name__, "repr": repr(model)})


def build_cache_fingerprint(
    *,
    train_config: Dict[str, Any],
    data_fingerprint: str,
    ref_fingerprint: str,
    source_files: Optional[Iterable[Path | str]] = None,
    checkpoint_files: Optional[Iterable[Path | str]] = None,
    loaded_weights_sha256: Optional[Any] = None,
) -> Dict[str, Any]:
    """Assemble a strict multi-axis cache fingerprint covering config, data (incl. h_min_node),
    refs, code, checkpoint files, and actual loaded in-memory model weights.
    """
    fp: Dict[str, Any] = {
        "train_config_sha256": sha256_json(train_config),
        "data_sha256": str(data_fingerprint),
        "ref_sha256": str(ref_fingerprint),
        "source_sha256": {
            Path(p).name: sha256_file(p) for p in (source_files or ()) if Path(p).is_file()
        },
        "checkpoint_sha256": {
            Path(p).name: sha256_file(p) for p in (checkpoint_files or ()) if Path(p).is_file()
        },
        "loaded_weights_sha256": (
            sha256_json(loaded_weights_sha256)
            if isinstance(loaded_weights_sha256, (dict, list, tuple))
            else ("" if loaded_weights_sha256 is None else str(loaded_weights_sha256))
        ),
    }
    fp["composite_sha256"] = sha256_json(fp)
    return fp


def verify_cache_fingerprint(
    cached_payload: Mapping[str, Any],
    expected_fingerprint: Mapping[str, Any],
    *,
    strict: bool = True,
) -> bool:
    """Verify every axis of a cached payload's fingerprint; never accept missing or stale fingerprints."""
    actual = cached_payload.get("fingerprint")
    if not isinstance(actual, Mapping):
        if strict:
            raise CacheMismatchError("Cached artifact is missing required 'fingerprint' block")
        return False

    mismatches = []
    for key in (
        "train_config_sha256",
        "data_sha256",
        "ref_sha256",
        "source_sha256",
        "checkpoint_sha256",
        "loaded_weights_sha256",
        "composite_sha256",
    ):
        if actual.get(key) != expected_fingerprint.get(key):
            mismatches.append(key)

    if mismatches:
        if strict:
            raise CacheMismatchError(f"Cache fingerprint mismatch on fields: {', '.join(mismatches)}")
        return False
    return True


def load_verified_json_cache(
    path: Path | str,
    expected_fingerprint: Mapping[str, Any],
    *,
    strict: bool = False,
) -> Optional[Dict[str, Any]]:
    """Load a JSON cache only if its fingerprint matches expected_fingerprint exactly."""
    p = Path(path)
    if not p.is_file():
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    if not verify_cache_fingerprint(payload, expected_fingerprint, strict=strict):
        return None
    return payload


def load_verified_pt_cache(
    path: Path | str,
    expected_fingerprint: Mapping[str, Any],
    *,
    strict: bool = False,
) -> Optional[Dict[str, Any]]:
    """Load a .pt checkpoint cache only if its fingerprint matches expected_fingerprint exactly."""
    p = Path(path)
    if not p.is_file():
        return None
    payload = torch.load(p, map_location="cpu", weights_only=True)
    if not verify_cache_fingerprint(payload, expected_fingerprint, strict=strict):
        return None
    return payload


def _hash_required_files(
    files: Mapping[str, Path | str],
    *,
    kind: str,
) -> Dict[str, str]:
    """Hash every required file; raise FileNotFoundError instead of silently skipping."""
    out: Dict[str, str] = {}
    for key in sorted(files.keys()):
        p = Path(files[key])
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen {kind} file missing for '{key}': {p}")
        out[key] = sha256_file(p)
    return out


def build_frozen_entry_manifest(
    *,
    resolved_config: Dict[str, Any],
    domain_specs: Dict[str, Any],
    input_tensor_sha256: Dict[str, Any],
    reference_files: Mapping[str, Path | str],
    ref_totals: Dict[str, Any],
    checkpoint_files: Mapping[str, Path | str],
    loaded_weights_sha256: Dict[str, Any],
    frozen_budgets_ms: Optional[Dict[str, Any]] = None,
    schema_version: str = "phase_a_entry_v1",
) -> Dict[str, Any]:
    """Build a strict frozen entry manifest binding ALL inputs, refs, checkpoints, weights, and budgets.

    Raises `FileNotFoundError` if any required reference or checkpoint file is missing.
    """
    inputs_block: Dict[str, Any] = {
        "schema_version": str(schema_version),
        "resolved_config": resolved_config,
        "domain_specs": domain_specs,
        "input_tensor_sha256": input_tensor_sha256,
        "reference_files_sha256": _hash_required_files(reference_files, kind="reference"),
        "ref_totals": ref_totals,
        "checkpoint_files_sha256": _hash_required_files(checkpoint_files, kind="checkpoint"),
        "loaded_weights_sha256": loaded_weights_sha256,
    }
    manifest: Dict[str, Any] = {
        **inputs_block,
        "frozen_budgets_ms": frozen_budgets_ms,
        "inputs_only_sha256": sha256_json(inputs_block),
    }
    manifest["entry_sha256"] = sha256_json(manifest)
    return manifest


def verify_frozen_entry_manifest(
    actual_manifest: Mapping[str, Any],
    expected_manifest: Mapping[str, Any],
    *,
    check_budgets: bool = True,
    strict: bool = True,
) -> bool:
    """Strictly verify a live entry manifest against a frozen reference manifest BEFORE evaluation."""
    axes = [
        "schema_version",
        "resolved_config",
        "domain_specs",
        "input_tensor_sha256",
        "reference_files_sha256",
        "ref_totals",
        "checkpoint_files_sha256",
        "loaded_weights_sha256",
        "inputs_only_sha256",
    ]
    if check_budgets:
        axes.extend(["frozen_budgets_ms", "entry_sha256"])

    mismatches = []
    for axis in axes:
        if actual_manifest.get(axis) != expected_manifest.get(axis):
            mismatches.append(axis)

    if mismatches:
        if strict:
            raise CacheMismatchError(
                f"Frozen entry manifest validation failed on axes: {', '.join(mismatches)}"
            )
        return False
    return True


def load_and_verify_frozen_entry_manifest(
    path: Path | str,
    actual_manifest: Mapping[str, Any],
    *,
    check_budgets: bool = True,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a frozen entry manifest JSON from disk and validate `actual_manifest` against it on entry."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Frozen entry manifest not found: {p}")
    expected = json.loads(p.read_text(encoding="utf-8"))
    verify_frozen_entry_manifest(actual_manifest, expected, check_budgets=check_budgets, strict=strict)
    return expected
