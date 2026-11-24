"""Sharded candidate caches, balanced samplers, and leakage-safe group splits."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


CACHE_VERSION = 1
GT_CACHE_VERSION = 2
SUPPORTED_CACHE_VERSIONS = {CACHE_VERSION, GT_CACHE_VERSION}


def _tensor(value, dtype=None):
    return torch.as_tensor(value, dtype=dtype)


class ShardWriter:
    """Write small candidate shards instead of one file per image or a huge monolith."""

    def __init__(
        self,
        output: Path,
        metadata: dict,
        images_per_shard: int = 64,
        temporary_suffix: str = ".tmp",
        cache_version: int = CACHE_VERSION,
    ):
        if cache_version not in SUPPORTED_CACHE_VERSIONS:
            raise ValueError(f"Unsupported cache version: {cache_version}")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        self.images_per_shard = images_per_shard
        self.temporary_suffix = temporary_suffix
        self.cache_version = cache_version
        self.tensor_fields = [
            "features", "confidence", "mask_quality", "mask_area", "ring_area",
            "class_id", "known_class_id", "unknown", "valid", "query_id", "image_id",
            "boxes", "iou", "split_id",
        ]
        # Optional fields keep legacy shards readable while allowing new caches
        # to preserve the raw detector class probability required by VCCG.
        self.optional_tensor_fields = ["class_confidence"]
        self.string_fields = ["parent_id", "file_name"]
        if cache_version == GT_CACHE_VERSION:
            self.tensor_fields.append("matched_iou")
            self.string_fields.extend(["gt_id", "matched_gt_id"])
        self.samples: list[dict] = []
        self.shards: list[dict] = []
        self.pending_images = 0
        self.total_images = 0

    def add_image(self, samples: Sequence[dict]) -> None:
        self.samples.extend(samples)
        self._finish_image()

    def _finish_image(self) -> None:
        self.pending_images += 1
        self.total_images += 1
        if self.pending_images >= self.images_per_shard:
            self._flush()

    def _flush(self) -> None:
        if not self.samples and self.pending_images == 0:
            return
        optional_fields = [
            field for field in self.optional_tensor_fields
            if self.samples and all(field in sample for sample in self.samples)
        ]
        payload = {}
        for field in [*self.tensor_fields, *optional_fields]:
            values = [sample[field] for sample in self.samples]
            if values:
                payload[field] = torch.stack(values).cpu()
            else:
                payload[field] = torch.empty(0)
        for field in self.string_fields:
            payload[field] = [sample[field] for sample in self.samples]
        self._save_payload(payload, optional_fields)
        self.samples = []

    def _save_payload(self, payload, optional_fields):
        filename = f"shard_{len(self.shards):05d}.pt"
        temporary = self.output / (filename + self.temporary_suffix)
        torch.save(payload, temporary)
        os.replace(temporary, self.output / filename)
        entry = {
            "file": filename,
            "num_samples": len(payload["known_class_id"]),
            "known_class_id": payload["known_class_id"].tolist(),
            "unknown": payload["unknown"].tolist(),
            "valid": payload["valid"].tolist(),
            "optional_fields": optional_fields,
        }
        self.shards.append(entry)
        self.pending_images = 0

    def close(self) -> dict:
        self._flush()
        optional_fields = set(self.optional_tensor_fields) if self.shards else set()
        for shard in self.shards:
            optional_fields.intersection_update(shard.get("optional_fields", []))
        manifest = {
            "format_version": self.cache_version,
            **self.metadata,
            "num_images": self.total_images,
            "num_samples": int(sum(shard["num_samples"] for shard in self.shards)),
            "optional_fields": sorted(optional_fields),
            "shards": self.shards,
        }
        temporary = self.output / ("manifest.json" + self.temporary_suffix)
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.output / "manifest.json")
        return manifest


class ColumnShardWriter(ShardWriter):
    """Accept one CPU tensor per field per image and retain the same shard schema."""

    def add_image(self, columns: dict) -> None:
        if len(columns["query_id"]):
            self.samples.append(columns)
        self._finish_image()

    def _flush(self) -> None:
        if not self.pending_images:
            return
        optional = [k for k in self.optional_tensor_fields
                    if self.samples and all(k in item for item in self.samples)]
        payload = {}
        for key in [*self.tensor_fields, *optional]:
            chunks = [item[key] for item in self.samples]
            payload[key] = torch.cat(chunks) if chunks else torch.empty(0)
        for key in self.string_fields:
            payload[key] = [value for item in self.samples for value in item[key]]
        self._save_payload(payload, optional)
        self.samples = []


class CandidateCache(Dataset):
    def __init__(self, root: Path, preload: bool = False):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("format_version") not in SUPPORTED_CACHE_VERSIONS:
            raise ValueError(f"Unsupported cache version in {self.root}")
        self.shards = self.manifest["shards"]
        self.optional_fields = set(self.manifest.get("optional_fields", []))
        self.lengths = [shard["num_samples"] for shard in self.shards]
        self.ends = np.cumsum(self.lengths).tolist()
        self.known_class_id = torch.tensor(
            [value for shard in self.shards for value in shard["known_class_id"]], dtype=torch.long
        )
        self.unknown = torch.tensor(
            [value for shard in self.shards for value in shard["unknown"]], dtype=torch.uint8
        )
        self.valid = torch.tensor(
            [value for shard in self.shards for value in shard["valid"]], dtype=torch.uint8
        )
        self._loaded_shards = {}
        if preload:
            self.preload_shards()

    def __len__(self) -> int:
        return int(self.manifest["num_samples"])

    def has_field(self, name: str) -> bool:
        return name in self.optional_fields

    def preload_shards(self) -> None:
        """Load every shard once; callers can separately lock these tensors in RAM."""
        for index in range(len(self.shards)):
            self._load(index)

    def _load(self, index: int) -> dict:
        if index not in self._loaded_shards:
            self._loaded_shards[index] = torch.load(
                self.root / self.shards[index]["file"], map_location="cpu", weights_only=False
            )
        return self._loaded_shards[index]

    def iter_batches(self, batch_size: int):
        """Stream consecutive rows in global batches, including across shard boundaries."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        for start in range(0, len(self), batch_size):
            stop = min(start + batch_size, len(self))
            position = start
            pieces = []
            while position < stop:
                index = bisect.bisect_right(self.ends, position)
                base = self.ends[index] - self.lengths[index]
                end = min(stop, self.ends[index])
                interval = slice(position - base, end - base)
                pieces.append({key: value[interval] for key, value in self._load(index).items()})
                position = end
            batch = pieces[0]
            if len(pieces) > 1:
                batch = {}
                for key, value in pieces[0].items():
                    if torch.is_tensor(value):
                        batch[key] = torch.cat([part[key] for part in pieces])
                    else:
                        batch[key] = [item for part in pieces for item in part[key]]
            batch["features"] = batch["features"].float()
            yield batch

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.ends, index)
        start = self.ends[shard_index - 1] if shard_index else 0
        local = index - start
        shard = self._load(shard_index)
        sample = {key: value[local] for key, value in shard.items() if key != "features"}
        sample["features"] = shard["features"][local].float()
        return sample


class BalancedRegionBatchSampler(Sampler[list[int]]):
    """Class-balanced known regions plus normal regions; unknown rows are excluded."""

    def __init__(
        self,
        dataset: CandidateCache,
        batch_size: int = 256,
        steps_per_epoch: int = 200,
        normal_fraction: float = 0.5,
        seed: int = 20261102,
    ):
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.normal_count = int(round(batch_size * normal_fraction))
        self.known_count = batch_size - self.normal_count
        self.seed = seed
        self.epoch = 0
        labels = dataset.known_class_id.numpy()
        self.normal_indices = np.flatnonzero(labels == -1)
        self.class_indices = {
            int(label): np.flatnonzero(labels == label)
            for label in np.unique(labels[labels >= 0])
        }
        if not self.class_indices or len(self.normal_indices) == 0:
            raise ValueError("Region training requires at least one known class and normal regions")
        if self.normal_count == 0 or self.known_count == 0:
            raise ValueError("normal_fraction must leave both known and normal samples in each batch")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        classes = np.asarray(sorted(self.class_indices))
        for _ in range(self.steps_per_epoch):
            selected = []
            if self.normal_count:
                selected.extend(rng.choice(self.normal_indices, self.normal_count, replace=True).tolist())
            chosen_classes = rng.choice(classes, self.known_count, replace=True)
            for label in chosen_classes:
                pool = self.class_indices[int(label)]
                selected.append(int(rng.choice(pool)))
            # Sorting preserves class balance while making each batch read one/few shards.
            yield sorted(selected)


def balanced_gate_indices(
    unknown: np.ndarray,
    valid: np.ndarray,
    allowed: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[int]:
    """Sample unknown, known, and background in equal proportions when available."""
    groups = [
        np.flatnonzero(allowed & (unknown == 1)),
        np.flatnonzero(allowed & (unknown == 0) & (valid == 1)),
        np.flatnonzero(allowed & (valid == 0)),
    ]
    nonempty = [group for group in groups if len(group)]
    if not nonempty:
        raise ValueError("No gate samples available after group splitting")
    selected = []
    for index in range(batch_size):
        group = nonempty[index % len(nonempty)]
        selected.append(int(rng.choice(group)))
    return sorted(selected)


def stable_group_split(
    parent_ids: Sequence[str],
    unknown: Sequence[int],
    valid: Sequence[int],
    validation_fraction: float = 0.2,
    seed: int = 20261102,
) -> tuple[np.ndarray, np.ndarray]:
    """Split whole parents while preserving unknown/known/background on both sides.

    Multiple deterministic restarts handle tiny smokes and rare classes. A group
    is moved only when doing so does not empty another required source category.
    """
    parent_ids = np.asarray(parent_ids)
    unknown = np.asarray(unknown)
    valid = np.asarray(valid)
    groups = sorted(set(parent_ids.tolist()))
    if len(groups) < 2:
        return np.ones(len(parent_ids), dtype=bool), np.zeros(len(parent_ids), dtype=bool)
    predicates = [unknown == 1, (unknown == 0) & (valid == 1), valid == 0]
    group_array = np.asarray(groups)
    required = [np.unique(parent_ids[predicate]).size >= 2 for predicate in predicates]
    validation_count = min(
        len(groups) - 1, max(1, int(round(len(groups) * validation_fraction)))
    )
    best_training = best_validation = None
    best_coverage = -1
    for attempt in range(16):
        shuffled = groups.copy()
        random.Random(seed + attempt * 1009).shuffle(shuffled)
        validation_groups = set(shuffled[:validation_count])
        training_groups = set(shuffled[validation_count:])
        for _ in range(len(groups) * 2):
            changed = False
            for target_groups, source_groups in (
                (validation_groups, training_groups), (training_groups, validation_groups)
            ):
                target_mask = np.asarray([group in target_groups for group in parent_ids])
                source_mask = np.asarray([group in source_groups for group in parent_ids])
                for predicate, needed in zip(predicates, required):
                    if not needed or (target_mask & predicate).any():
                        continue
                    candidates = sorted(set(parent_ids[source_mask & predicate]))
                    for candidate in candidates:
                        remaining = source_groups - {candidate}
                        remaining_mask = np.asarray([group in remaining for group in parent_ids])
                        # Do not repair one category by emptying another source category.
                        if all(
                            not other_needed
                            or not (source_mask & other).any()
                            or (remaining_mask & other).any()
                            for other, other_needed in zip(predicates, required)
                        ):
                            source_groups.remove(candidate)
                            target_groups.add(candidate)
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if not changed:
                break
        validation = np.asarray([group in validation_groups for group in parent_ids], dtype=bool)
        training = ~validation
        coverage = sum(
            int((training & predicate).any()) + int((validation & predicate).any())
            for predicate, needed in zip(predicates, required) if needed
        )
        if coverage > best_coverage:
            best_training, best_validation, best_coverage = training, validation, coverage
        if coverage == 2 * sum(required):
            break
    return best_training, best_validation


def save_score_cache(
    path: Path,
    scores: dict[str, torch.Tensor],
    metadata: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**scores, "metadata": metadata}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
