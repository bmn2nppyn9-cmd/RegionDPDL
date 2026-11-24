"""BB v2: frozen bridge with train-only calibrated relative-distance scoring.

This is a scoring-model revision, not a retrained velocity field. Legacy B and
its normalizer remain untouched. Larger values always mean more OOD-like.
"""
from pathlib import Path

import torch
from torch import nn

from .models import RegionDPDL


class BridgeBv2(nn.Module):
    names = ("endpoint", "delta", "same_prototype_delta", "joint")

    def __init__(self, base: RegionDPDL, references: torch.Tensor,
                 mode: str = "delta", steps: int = 4):
        super().__init__()
        if mode not in self.names or steps < 1:
            raise ValueError("Invalid BB v2 mode or integration steps")
        if references.ndim != 2 or references.shape[0] != 3 or references.shape[1] == 0:
            raise ValueError("Expected three nonempty training reference distributions")
        if not torch.isfinite(references).all():
            raise ValueError("Nonfinite calibration reference")
        self.base = base.requires_grad_(False)
        self.mode, self.steps = mode, steps
        self.register_buffer("references", references.sort(dim=1).values)

    @staticmethod
    def raw_gate_scores(base, features, steps=4):
        """Return global and class-conditional scores from one frozen bridge pass."""
        output = base(features, bridge_steps=steps)
        source_dist = base.prototypes.distances(output["source"])[1]
        endpoint_dist = output["known_distances"]
        endpoint, selected = endpoint_dist.min(dim=1)
        source = source_dist.min(dim=1).values
        # Fix the endpoint-selected prototype at both ends: its logdet cancels.
        same = endpoint - source_dist.gather(1, selected[:, None]).squeeze(1)
        raw = torch.stack((endpoint, endpoint - source, same), dim=1)
        return {
            "raw": raw,
            "A": output["A"],
            "known_distances": endpoint_dist,
            "class_delta": endpoint_dist - source[:, None],
            "same_class_delta": endpoint_dist - source_dist,
        }

    @staticmethod
    def raw_scores(base, features, steps=4):
        return BridgeBv2.raw_gate_scores(base, features, steps)["raw"]

    def calibrate(self, raw):
        calibrated = torch.stack([
            torch.searchsorted(self.references[i], raw[:, i].contiguous(), right=True)
            .to(raw.dtype) / self.references.shape[1] for i in range(3)
        ], dim=1)
        result = dict(zip(self.names[:3], calibrated.unbind(dim=1)))
        # Predeclared equal weighting; no development-label fitting.
        result["joint"] = 0.5 * (result["endpoint"] + result["delta"])
        result["B"] = result[self.mode]
        result["raw"] = raw
        return result

    def forward(self, features):
        return self.calibrate(self.raw_scores(self.base, features, self.steps))

    def gate_scores(self, features):
        """Expose explicitly named VCCG inputs without changing legacy B semantics."""
        if self.base.known_prototypes_per_class != 1:
            raise ValueError("VCCG class-conditional scores require one prototype per known class")
        details = self.raw_gate_scores(self.base, features, self.steps)
        result = self.calibrate(details.pop("raw"))
        if not bool(self.base.normalizer.fitted):
            raise RuntimeError("The frozen RegionDPDL normalizer is not fitted")
        a, _ = self.base.normalizer(details["A"], result["raw"][:, 0])
        result.update(details)
        result.update({
            "a": a,
            "b_endpoint": result["endpoint"],
            "b_delta": result["delta"],
            "legacy_endpoint": result["raw"][:, 0],
        })
        return result

    def save(self, path, provenance):
        torch.save({"format": "bridge_b_v2", "base_config": self.base.config,
                    "state_dict": self.state_dict(), "mode": self.mode,
                    "steps": self.steps, "provenance": provenance}, Path(path))

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != "bridge_b_v2":
            raise ValueError("Not a BB v2 checkpoint")
        model = cls(RegionDPDL(**payload["base_config"]),
                    payload["state_dict"]["references"], payload["mode"], payload["steps"])
        model.load_state_dict(payload["state_dict"], strict=True)
        return model.to(device).eval()
