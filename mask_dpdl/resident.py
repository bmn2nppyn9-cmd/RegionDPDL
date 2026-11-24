"""Physical-memory residency checks for cached-region training.

Resident mode preloads a CandidateCache, locks every tensor storage with mlock,
and refuses to run while Linux swap is active. This controls the WSL training
process; it does not change the Windows host pagefile configuration.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import resource

import torch


def linux_memory_status() -> dict:
    values = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        name, value = line.split(":", 1)
        if name in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            values[name] = int(value.strip().split()[0]) * 1024
    return values


def active_swap_bytes(swap_table: str | None = None) -> int:
    """Return configured active Linux swap bytes, or parse a supplied /proc/swaps table."""
    table = Path("/proc/swaps").read_text(encoding="utf-8") if swap_table is None else swap_table
    total = 0
    for line in table.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 3:
            total += int(fields[2]) * 1024
    return total


def require_no_swap(swap_table: str | None = None) -> None:
    active = active_swap_bytes(swap_table)
    if active:
        raise RuntimeError(
            f"Resident-memory training requires Linux swap to be disabled; found {active} bytes. "
            "Use the prepared privileged launcher, which restores swap after training."
        )


def tensor_storage_regions(dataset) -> list[tuple[int, int]]:
    """Return unique CPU tensor storages belonging to all currently loaded shards."""
    regions = {}
    for shard in dataset._loaded_shards.values():
        for value in shard.values():
            if not torch.is_tensor(value) or value.device.type != "cpu" or not value.numel():
                continue
            storage = value.untyped_storage()
            regions[storage.data_ptr()] = storage.nbytes()
    for value in (dataset.known_class_id, dataset.unknown, dataset.valid):
        storage = value.untyped_storage()
        regions[storage.data_ptr()] = storage.nbytes()
    return sorted(regions.items())


def prepare_resident_dataset(dataset, reserve_bytes: int = 1024 ** 3) -> dict:
    """Preflight capacity, preload every shard, and lock its tensors in physical RAM."""
    require_no_swap()
    before = linux_memory_status().get("MemAvailable", 0)
    first = dataset._load(0)
    first_count = len(first["features"])
    if first_count < 1:
        raise RuntimeError("The first candidate-cache shard is empty")
    first_bytes = sum(
        value.untyped_storage().nbytes()
        for value in first.values()
        if torch.is_tensor(value) and value.device.type == "cpu" and value.numel()
    )
    estimated = (
        (first_bytes * len(dataset) + first_count - 1) // first_count
        + dataset.known_class_id.untyped_storage().nbytes()
        + dataset.unknown.untyped_storage().nbytes()
        + dataset.valid.untyped_storage().nbytes()
    )
    if before < estimated + reserve_bytes:
        raise RuntimeError(
            f"Insufficient available physical memory: {before} bytes available, approximately "
            f"{estimated + reserve_bytes} bytes required including the safety reserve. "
            "Close other applications; training will not fall back to swap."
        )
    dataset.preload_shards()
    report = lock_dataset_tensors(dataset)
    report["estimated_cache_bytes"] = estimated
    report["memory_available_before_preload_bytes"] = before
    report["memory_reserve_bytes"] = reserve_bytes
    return report


def lock_dataset_tensors(dataset) -> dict:
    """Pin all loaded cache tensors; fail explicitly instead of silently using swap."""
    require_no_swap()
    regions = tensor_storage_regions(dataset)
    if not regions:
        raise RuntimeError("No candidate-cache shards are loaded; preload before locking memory")
    required = sum(size for _, size in regions)
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and soft < required:
        raise RuntimeError(
            f"RLIMIT_MEMLOCK is {soft} bytes but cache tensors need {required} bytes. "
            "Start training through the prepared launcher with a raised memlock limit."
        )
    libc = ctypes.CDLL(None, use_errno=True)
    mlock = libc.mlock
    mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    mlock.restype = ctypes.c_int
    munlock = libc.munlock
    munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    munlock.restype = ctypes.c_int
    locked = []
    try:
        for address, size in regions:
            if mlock(address, size) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), f"mlock({address}, {size})")
            locked.append((address, size))
    except BaseException:
        for address, size in reversed(locked):
            munlock(address, size)
        raise
    status = linux_memory_status()
    return {
        "mode": "resident",
        "loaded_shards": len(dataset._loaded_shards),
        "locked_storages": len(locked),
        "locked_tensor_bytes": required,
        "memory_available_after_lock_bytes": status.get("MemAvailable"),
        "linux_swap_bytes": active_swap_bytes(),
        "_regions": locked,
        "_munlock": munlock,
    }


def unlock_dataset_tensors(lock: dict | None) -> None:
    if not lock:
        return
    munlock = lock["_munlock"]
    errors = []
    for address, size in reversed(lock["_regions"]):
        if munlock(address, size) != 0:
            error = ctypes.get_errno()
            errors.append(os.strerror(error))
    lock["_regions"] = []
    if errors:
        raise RuntimeError(f"Failed to unlock resident cache memory: {errors}")


def public_memory_report(lock: dict | None) -> dict:
    return {key: value for key, value in (lock or {}).items() if not key.startswith("_")}
