"""Small, dependency-free provenance helpers for frozen gate experiments."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import torch


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def file_record(path: str | Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def cache_fingerprint(root: str | Path, include_shards: bool = True) -> dict:
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = {
        "root": str(root),
        "manifest": file_record(manifest_path),
        "format_version": manifest.get("format_version"),
        "num_images": manifest.get("num_images"),
        "num_samples": manifest.get("num_samples"),
        "splits": manifest.get("splits"),
        "optional_fields": manifest.get("optional_fields", []),
        "shard_hashes_included": bool(include_shards),
    }
    if include_shards:
        shards = []
        for entry in manifest["shards"]:
            record = file_record(root / entry["file"])
            record["num_samples"] = entry["num_samples"]
            shards.append(record)
        aggregate = hashlib.sha256()
        for shard in shards:
            aggregate.update(shard["sha256"].encode("ascii"))
        result["shards"] = shards
        result["aggregate_shard_sha256"] = aggregate.hexdigest()
    return result


def environment_record() -> dict:
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "device_count": torch.cuda.device_count(),
        }
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": gpu,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def source_records(paths: list[str | Path]) -> dict:
    return {str(Path(path)): file_record(path) for path in paths}


def write_artifact_hashes(output: str | Path) -> None:
    output = Path(output)
    target = output / "artifact_sha256.json"
    records = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path != target and not path.name.endswith(".tmp"):
            records[str(path.relative_to(output))] = file_record(path)
    atomic_json(target, {"root": str(output.resolve()), "files": records})
