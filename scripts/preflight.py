#!/usr/bin/env python3
"""Read-only server capability checks performed before any experiment starts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def relative_path(value: str, label: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{label} must be package-relative: {value}")
    return (PACKAGE_ROOT / candidate).resolve()


def total_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024**2
    if hasattr(os, "sysconf"):
        try:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            return pages * page_size / 1024**3
        except (OSError, ValueError):
            return None
    return None


def nvidia_information() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "gpus": [], "error": "nvidia-smi not found"}
    command = [
        executable,
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    if result.returncode != 0:
        return {
            "available": False,
            "gpus": [],
            "error": result.stderr.strip() or f"nvidia-smi exit {result.returncode}",
        }
    gpus = []
    for line in result.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "driver": parts[1], "memory_mb": parts[2]})
    return {"available": bool(gpus), "gpus": gpus, "error": None}


def torch_information() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"installed": False, "error": "PyTorch is not installed"}
    try:
        import torch

        return {
            "installed": True,
            "version": torch.__version__,
            "built_cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "devices": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else [],
            "error": None,
        }
    except Exception as exc:  # diagnostics must survive a broken binary install
        return {"installed": True, "error": f"PyTorch import failed: {exc}"}


def resolve_data(config: dict[str, Any]) -> tuple[str | None, list[str], list[str]]:
    data = config["data"]
    mode = data["mode"]
    local_dir = relative_path(data["local_dir"], "data.local_dir")
    missing = [name for name in data["required_files"] if not (local_dir / name).is_file()]
    notes: list[str] = []
    if mode == "local":
        return ("local" if not missing else None, missing, notes)
    if mode == "online":
        if not data.get("allow_network_download", False):
            return None, [], ["online data mode requires allow_network_download=true"]
        notes.append("remote repository reachability is not assumed; verify it on this server")
        return "online", [], notes
    if mode == "auto":
        if not missing:
            return "local", [], notes
        if data.get("allow_network_download", False):
            notes.append("local data absent; online download selected but reachability remains unverified")
            return "online", [], notes
        return None, missing, ["provide local files or explicitly allow online download"]
    return None, [], [f"unsupported data mode: {mode}"]


def resolve_model(config: dict[str, Any]) -> tuple[str | None, list[str]]:
    model = config["model"]
    mode = model["mode"]
    offline_path = relative_path(model["offline_path"], "model.offline_path")
    local_ready = offline_path.is_dir() and any(offline_path.iterdir())
    if mode == "offline":
        return ("offline" if local_ready else None), ([] if local_ready else [str(offline_path)])
    if mode == "online":
        if model.get("allow_network_download", False):
            return "online", []
        return None, ["online model mode requires allow_network_download=true"]
    if mode == "auto":
        if local_ready:
            return "offline", []
        if model.get("allow_network_download", False):
            return "online", []
        return None, [str(offline_path), "or allow online model download"]
    return None, [f"unsupported model mode: {mode}"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    resources = config["resources"]
    blockers: list[str] = []
    warnings: list[str] = []

    python_version = platform.python_version()
    required_python = tuple(int(part) for part in resources["minimum_python"].split("."))
    if sys.version_info[: len(required_python)] < required_python:
        blockers.append(
            f"Python {python_version} is below required {resources['minimum_python']}"
        )

    ram_gb = total_ram_gb()
    if ram_gb is None:
        warnings.append("RAM could not be detected")
    elif ram_gb < float(resources["minimum_ram_gb"]):
        blockers.append(
            f"RAM {ram_gb:.1f} GB is below minimum {resources['minimum_ram_gb']} GB"
        )

    disk = shutil.disk_usage(PACKAGE_ROOT)
    free_disk_gb = disk.free / 1024**3
    if free_disk_gb < float(resources["minimum_free_disk_gb"]):
        blockers.append(
            f"free disk {free_disk_gb:.1f} GB is below minimum "
            f"{resources['minimum_free_disk_gb']} GB"
        )

    gpu = nvidia_information()
    torch = torch_information()
    if not torch.get("installed", False) or torch.get("error"):
        blockers.append(torch.get("error", "PyTorch unavailable"))
    elif gpu["available"] and not torch.get("cuda_available", False):
        blockers.append("NVIDIA GPU is visible, but the installed PyTorch build cannot use CUDA")
    elif resources.get("prefer_cuda", True) and not gpu["available"]:
        warnings.append("CUDA GPU not detected; the pipeline can fall back to CPU but may be slow")

    data_mode, missing_data, data_notes = resolve_data(config)
    if data_mode is None:
        blockers.append("data source unresolved: " + "; ".join(missing_data + data_notes))
    else:
        warnings.extend(data_notes)

    model_mode, model_notes = resolve_model(config)
    if model_mode is None:
        blockers.append("model source unresolved: " + "; ".join(model_notes))

    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_root": str(PACKAGE_ROOT),
        "python": {"version": python_version, "executable": sys.executable},
        "platform": platform.platform(),
        "ram_gb": None if ram_gb is None else round(ram_gb, 2),
        "free_disk_gb": round(free_disk_gb, 2),
        "configured_minimum_free_disk_gb": resources["minimum_free_disk_gb"],
        "gpu": gpu,
        "pytorch": torch,
        "resolved_data_mode": data_mode,
        "resolved_model_mode": model_mode,
        "blockers": blockers,
        "warnings": warnings,
        "status": "PASS" if not blockers else "FAIL",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.write_report:
        logs_dir = PACKAGE_ROOT / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        report_path = logs_dir / "server_preflight_latest.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0 if not blockers else 2


if __name__ == "__main__":
    raise SystemExit(main())
