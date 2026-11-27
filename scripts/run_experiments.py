#!/usr/bin/env python3
"""Fingerprint-aware experiment runner with experiment-level resume semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def package_path(value: str, label: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{label} must be package-relative: {value}")
    resolved = (PACKAGE_ROOT / candidate).resolve()
    resolved.relative_to(PACKAGE_ROOT)
    return resolved


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(
    config: dict[str, Any],
    experiment: dict[str, Any],
    script: Path,
    dependency_locations: dict[str, str],
) -> str:
    source_hashes = {
        str(path.relative_to(PACKAGE_ROOT)): file_sha256(path)
        for path in sorted((PACKAGE_ROOT / "src").glob("*.py"))
    }
    dependency_markers = {}
    for dependency, location in sorted(dependency_locations.items()):
        marker = Path(location) / "DONE.json"
        dependency_markers[dependency] = file_sha256(marker) if marker.is_file() else "MISSING_DONE"
    relevant = {
        "schema_version": config["schema_version"],
        "data": config["data"],
        "model": config["model"],
        "cache": config["cache"],
        "experiment": experiment,
        "script_sha256": file_sha256(script),
        "source_hashes": source_hashes,
        "dependency_done_sha256": dependency_markers,
        "requirements_sha256": file_sha256(PACKAGE_ROOT / "requirements.txt"),
    }
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def next_attempt(run_dir: Path) -> tuple[int, Path]:
    attempts = run_dir / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    existing = [path for path in attempts.iterdir() if path.is_dir() and path.name.startswith("attempt_")]
    number = len(existing) + 1
    attempt_dir = attempts / f"attempt_{number:03d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    return number, attempt_dir


def resolve_sources(config: dict[str, Any]) -> tuple[str, Path | None, str, str]:
    data = config["data"]
    local_dir = package_path(data["local_dir"], "data.local_dir")
    local_ready = all((local_dir / name).is_file() for name in data["required_files"])
    if data["mode"] == "local" or (data["mode"] == "auto" and local_ready):
        data_mode = "local"
        data_dir: Path | None = local_dir
    elif data["mode"] in {"online", "auto"} and data.get("allow_network_download", False):
        data_mode = "online"
        data_dir = None
    else:
        raise RuntimeError("data source is unresolved; run preflight and update the config")

    model = config["model"]
    offline_path = package_path(model["offline_path"], "model.offline_path")
    local_model_ready = offline_path.is_dir() and any(offline_path.iterdir())
    if model["mode"] == "offline" or (model["mode"] == "auto" and local_model_ready):
        if not local_model_ready:
            raise RuntimeError(f"offline model directory is empty: {offline_path}")
        model_mode = "offline"
        model_name = str(offline_path)
    elif model["mode"] in {"online", "auto"} and model.get("allow_network_download", False):
        model_mode = "online"
        model_name = model["model_id"]
    else:
        raise RuntimeError("model source is unresolved; run preflight and update the config")
    return data_mode, data_dir, model_mode, model_name


def metric_manifests(artifacts: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_tokens = (
        "_per_user",
        "positive_clean",
        "_filtered",
        "_train_",
        "_heldout_",
        "_candidates",
        "_retained_",
        "source_snapshot",
    )
    raw: list[dict[str, Any]] = []
    processed: list[dict[str, Any]] = []
    for path in sorted(artifacts.rglob("*")):
        if not path.is_file() or path.suffix == ".zip":
            continue
        item = {
            "path": str(path.relative_to(artifacts)),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        if any(token in path.name for token in raw_tokens):
            raw.append(item)
        else:
            processed.append(item)
    return raw, processed


def run_one(
    config: dict[str, Any],
    experiment: dict[str, Any],
    dependency_locations: dict[str, str],
) -> tuple[str, str]:
    experiment_id = experiment["id"]
    script = package_path(experiment["script"], f"experiments[{experiment_id}].script")
    run_fingerprint = fingerprint(config, experiment, script, dependency_locations)
    run_dir = PACKAGE_ROOT / "output" / experiment_id / run_fingerprint[:16]
    done_path = run_dir / "DONE.json"
    if config["execution"].get("resume", True) and done_path.is_file():
        done = read_json(done_path)
        if done.get("fingerprint") == run_fingerprint:
            return "SKIPPED_DONE", str(run_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    attempt_number, attempt_dir = next_attempt(run_dir)
    stdout_path = attempt_dir / "stdout.log"
    stderr_path = attempt_dir / "stderr.log"

    data_mode, data_dir, model_mode, model_name = resolve_sources(config)
    resolved = {
        "fingerprint": run_fingerprint,
        "experiment": experiment,
        "data": {**config["data"], "resolved_mode": data_mode, "resolved_dir": None if data_dir is None else str(data_dir)},
        "model": {**config["model"], "resolved_mode": model_mode, "resolved_name_or_path": model_name},
        "cache": config["cache"],
        "dependencies": dependency_locations,
        "artifacts_dir": str(artifacts),
        "attempt": attempt_number,
    }
    resolved_path = run_dir / "resolved_config.json"
    write_json(resolved_path, resolved)
    write_json(run_dir / "seed.json", {"random_seed": experiment["seed"]})

    checkpoint = {
        "status": "RUNNING",
        "fingerprint": run_fingerprint,
        "attempt": attempt_number,
        "started_at_utc": utc_now(),
        "resume_scope": "experiment-level",
        "stdout": str(stdout_path.relative_to(PACKAGE_ROOT)),
        "stderr": str(stderr_path.relative_to(PACKAGE_ROOT)),
    }
    write_json(run_dir / "CHECKPOINT.json", checkpoint)

    environment = os.environ.copy()
    environment.update(
        {
            "SAUIR_CONFIG_PATH": str(resolved_path),
            "SAUIR_OUTPUT_DIR": str(artifacts),
            "SAUIR_RUN_ID": f"{experiment_id}_{run_fingerprint[:12]}",
            "SAUIR_DATA_MODE": data_mode,
            "SAUIR_DATA_DIR": "" if data_dir is None else str(data_dir),
            "SAUIR_SBERT_NAME": model_name,
            "HF_HOME": str(package_path(config["cache"]["hf_home"], "cache.hf_home")),
            "SENTENCE_TRANSFORMERS_HOME": str(
                package_path(config["cache"]["sentence_transformers_home"], "cache.sentence_transformers_home")
            ),
            "HF_HUB_OFFLINE": "1" if model_mode == "offline" and data_mode == "local" else "0",
            "TRANSFORMERS_OFFLINE": "1" if model_mode == "offline" else "0",
            "PYTHONHASHSEED": str(experiment["seed"]),
            "SAUIR_DEPENDENCY_OUTPUTS_JSON": json.dumps(dependency_locations, sort_keys=True),
        }
    )
    started = time.perf_counter()
    command = [sys.executable, str(script)]
    write_json(attempt_dir / "command.json", {"argv": command, "cwd": str(PACKAGE_ROOT)})
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        result = subprocess.run(
            command,
            cwd=PACKAGE_ROOT,
            env=environment,
            stdout=stdout_handle,
            stderr=stderr_handle,
            check=False,
        )
    elapsed = time.perf_counter() - started
    runtime = {
        "seconds": elapsed,
        "return_code": result.returncode,
        "attempt": attempt_number,
        "finished_at_utc": utc_now(),
    }
    write_json(run_dir / "runtime.json", runtime)

    if result.returncode == 0:
        raw, processed = metric_manifests(artifacts)
        write_json(run_dir / "raw_metrics_manifest.json", raw)
        write_json(run_dir / "processed_metrics_manifest.json", processed)
        done = {
            "status": "DONE",
            "fingerprint": run_fingerprint,
            "attempt": attempt_number,
            "completed_at_utc": utc_now(),
            "runtime_seconds": elapsed,
            "raw_metric_files": len(raw),
            "processed_metric_files": len(processed),
        }
        write_json(done_path, done)
        write_json(run_dir / "CHECKPOINT.json", done)
        return "DONE", str(run_dir)

    failed = {
        "status": "FAILED",
        "fingerprint": run_fingerprint,
        "attempt": attempt_number,
        "failed_at_utc": utc_now(),
        "runtime_seconds": elapsed,
        "return_code": result.returncode,
        "reason": stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:].strip()
        or f"experiment process exited with code {result.returncode} without stderr",
        "stderr": str(stderr_path.relative_to(PACKAGE_ROOT)),
    }
    write_json(run_dir / "FAILED.json", failed)
    write_json(run_dir / "CHECKPOINT.json", failed)
    return "FAILED", str(run_dir)


def ordered_experiments(experiments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {experiment["id"]: experiment for experiment in experiments}
    ordered: list[dict[str, Any]] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(experiment_id: str) -> None:
        if experiment_id in visited:
            return
        if experiment_id in visiting:
            raise ValueError(f"cyclic experiment dependency at {experiment_id}")
        if experiment_id not in by_id:
            raise ValueError(f"unknown experiment dependency: {experiment_id}")
        visiting.add(experiment_id)
        for dependency in by_id[experiment_id].get("depends_on", []):
            visit(dependency)
        visiting.remove(experiment_id)
        visited.add(experiment_id)
        ordered.append(by_id[experiment_id])

    for experiment in experiments:
        visit(experiment["id"])
    return ordered


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="List the protected execution queue without running experiments")
    args = parser.parse_args()
    config = read_json(args.config.resolve())
    if args.dry_run:
        queue = []
        for experiment in ordered_experiments(config["experiments"]):
            if experiment["id"] == "canonical_v2" or experiment.get("frozen", False):
                state = "FROZEN_DISABLED"
            elif experiment.get("suite") != "q2_upgrade" or not experiment.get("approved", False):
                state = "NOT_APPROVED"
            elif not experiment.get("enabled", False):
                state = "DISABLED"
            else:
                state = "Q2_APPROVED_ENABLED"
            queue.append({"id": experiment["id"], "state": state, "depends_on": experiment.get("depends_on", [])})
        print(json.dumps({"dry_run": True, "experiments": queue}, indent=2))
        return 0
    statuses: dict[str, str] = {}
    locations: dict[str, str] = {}

    for experiment in ordered_experiments(config["experiments"]):
        experiment_id = experiment["id"]
        if experiment_id == "canonical_v2" or experiment.get("frozen", False):
            statuses[experiment_id] = "FROZEN_DISABLED"
            print(f"[{experiment_id}] FROZEN_DISABLED: automatic execution is prohibited")
            continue
        if experiment.get("suite") != "q2_upgrade" or not experiment.get("approved", False):
            statuses[experiment_id] = "NOT_APPROVED"
            print(f"[{experiment_id}] NOT_APPROVED: only approved q2_upgrade entries may run")
            continue
        if not experiment.get("enabled", False):
            statuses[experiment_id] = "DISABLED"
            print(f"[{experiment_id}] DISABLED: {experiment.get('reason_disabled', '')}")
            continue
        failed_dependencies = [
            dependency
            for dependency in experiment.get("depends_on", [])
            if statuses.get(dependency) not in {"DONE", "SKIPPED_DONE"}
        ]
        if failed_dependencies:
            statuses[experiment_id] = "SKIPPED_DEPENDENCY"
            print(f"[{experiment_id}] SKIPPED_DEPENDENCY: {failed_dependencies}")
            continue
        try:
            dependency_locations = {
                dependency: locations[dependency]
                for dependency in experiment.get("depends_on", [])
                if dependency in locations
            }
            status, location = run_one(config, experiment, dependency_locations)
        except Exception as exc:
            status, location = "FAILED_TO_START", ""
            print(f"[{experiment_id}] FAILED_TO_START: {exc}", file=sys.stderr)
        statuses[experiment_id] = status
        locations[experiment_id] = location
        print(f"[{experiment_id}] {status} {location}")
        if status.startswith("FAILED") and not config["execution"].get("continue_on_failure", True):
            break

    summary = {"finished_at_utc": utc_now(), "statuses": statuses, "locations": locations}
    write_json(PACKAGE_ROOT / "logs" / "run_summary_latest.json", summary)
    failures = [status for status in statuses.values() if status.startswith("FAILED")]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
