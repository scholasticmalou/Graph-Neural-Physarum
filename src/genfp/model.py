"""The complete shared-field policy. No data generator, solver or archive dependency."""
from pathlib import Path

import torch

from ..determinism import sha256_json, sha256_tensors
from ..genfp_field_coordinates import FieldDrive
from ..genfp_goal import ModulatedDrive
from ..genfp_unified import GenFP as TransportPolicy


class GenFP(TransportPolicy):
    """U10 shared, including functional modulation and local execution."""

    schema = "genfp.shared.v1"

    def __init__(self):
        super().__init__(local=True)
        self.drive = FieldDrive(ModulatedDrive(self.drive, early=True), mode="shared")
        self.double()

    @property
    def config(self):
        return dict(field_coordinates=self.drive.mode, local_execution=self.execution.local,
                    width=self.body.memory.hidden_size, layers=len(self.body.layers),
                    dtype=str(next(self.parameters()).dtype))

    def checkpoint(self, *, seed: int, sources: dict[str, str]):
        """Record the actual tensors and choices that are not in the state dict."""
        state = {k:v.detach().cpu().clone() for k,v in self.state_dict().items()}
        meta = dict(schema=self.schema, config=self.config, seed=seed, sources=dict(sources),
                    weights_sha256=sha256_tensors(state))
        return dict(meta=meta, fingerprint=sha256_json(meta), state_dict=state)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device="cpu", expected_seed=None):
        """Load a single self-contained, versioned file for frozen inference."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or set(data) != {"meta", "fingerprint", "state_dict"}:
            raise ValueError("Expected a complete GenFP checkpoint, not a historical component")
        meta, state = data["meta"], data["state_dict"]
        if not isinstance(meta, dict) or meta.get("schema") != cls.schema:
            raise ValueError("Unknown GenFP checkpoint schema")
        if expected_seed is not None and meta.get("seed") != expected_seed:
            raise ValueError("Unexpected GenFP seed")
        with torch.random.fork_rng(devices=[]):
            model = cls()
        if meta.get("config") != model.config or sha256_json(meta) != data["fingerprint"]:
            raise ValueError("GenFP configuration or metadata mismatch")
        if not isinstance(state, dict) or set(state) != set(model.state_dict()):
            raise ValueError("Incomplete or unexpected GenFP state")
        for key, target in model.state_dict().items():
            t = state[key]
            if (not torch.is_tensor(t) or t.shape != target.shape or t.dtype != target.dtype
                    or not torch.isfinite(t).all()):
                raise ValueError(f"Invalid GenFP tensor: {key}")
        if sha256_tensors(state) != meta.get("weights_sha256"):
            raise ValueError("GenFP weight fingerprint mismatch")
        model.load_state_dict(state, strict=True)
        return model.to(device).eval().requires_grad_(False)
