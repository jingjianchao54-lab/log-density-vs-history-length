#!/usr/bin/env python3
"""Static-only validation for the server experiment package."""

from __future__ import annotations

import ast
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DIRS = ("configs", "scripts", "src", "output", "logs", "data", "models", "cache")
REQUIRED_FILES = (
    "run_all.sh",
    "requirements.txt",
    "configs/server_config.json",
    "scripts/preflight.py",
    "scripts/run_experiments.py",
    "scripts/static_validate.py",
    "src/canonical_v2_pipeline.py",
    "src/q2_common.py",
    "src/q2_suite.py",
    "Q2_EXPERIMENT_PLAN.json",
    "Q2_EXPERIMENT_PLAN.md",
    "Q2_INPUT_AUDIT.json",
    "SERVER_SETUP.md",
    "RUN_ORDER.md",
    "DATA_REQUIREMENTS.md",
    "RESULT_SCHEMA.md",
)
FORBIDDEN_PATTERNS = (
    "google" + "." + "colab",
    "/" + "content" + "/",
    "drive" + "." + "mount(",
    "!" + "pip",
)
IMPORT_TO_REQUIREMENT = {
    "sklearn": "scikit-learn",
    "sentence_transformers": "sentence-transformers",
    "huggingface_hub": "huggingface-hub",
}


def requirement_names(path: Path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        names.add(name)
    return names


def is_package_relative(value: str) -> bool:
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts


def fallback_bash_check(path: Path) -> list[str]:
    """Conservative structural check used only when a Bash binary is unavailable."""
    raw = path.read_bytes()
    failures: list[str] = []
    if not raw.startswith(b"#!/usr/bin/env bash\n"):
        failures.append("missing Linux Bash shebang or LF line ending")
    if b"\r" in raw:
        failures.append("carriage-return line endings are not allowed")
    text = raw.decode("utf-8")
    if "set -uo pipefail" not in text:
        failures.append("strict unset-variable and pipe-failure mode is missing")
    if_depth = 0
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("if "):
            if_depth += 1
            if not line.endswith("; then"):
                failures.append(f"line {number}: if statement must end with '; then'")
        elif line == "fi":
            if_depth -= 1
            if if_depth < 0:
                failures.append(f"line {number}: unmatched fi")
                if_depth = 0
        try:
            shlex.split(raw_line, posix=True)
        except ValueError as exc:
            failures.append(f"line {number}: shell tokenisation failed: {exc}")
    if if_depth:
        failures.append("unclosed if block")
    return failures


def main() -> int:
    failures: list[str] = []
    checks: dict[str, Any] = {}

    missing_dirs = [name for name in REQUIRED_DIRS if not (PACKAGE_ROOT / name).is_dir()]
    missing_files = [name for name in REQUIRED_FILES if not (PACKAGE_ROOT / name).is_file()]
    checks["missing_directories"] = missing_dirs
    checks["missing_files"] = missing_files
    failures.extend(f"missing directory: {name}" for name in missing_dirs)
    failures.extend(f"missing file: {name}" for name in missing_files)

    config_path = PACKAGE_ROOT / "configs" / "server_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        config = {}
        failures.append(f"config JSON invalid: {exc}")

    relative_fields = []
    if config:
        relative_fields.extend(
            [
                ("data.local_dir", config["data"]["local_dir"]),
                ("model.offline_path", config["model"]["offline_path"]),
                ("cache.hf_home", config["cache"]["hf_home"]),
                (
                    "cache.sentence_transformers_home",
                    config["cache"]["sentence_transformers_home"],
                ),
            ]
        )
        for experiment in config["experiments"]:
            relative_fields.append((f"experiment.{experiment['id']}.script", experiment["script"]))
            if not (PACKAGE_ROOT / experiment["script"]).is_file():
                failures.append(f"experiment script missing: {experiment['script']}")
        for label, value in relative_fields:
            if not is_package_relative(value):
                failures.append(f"non-relative config path {label}: {value}")
    checks["config_relative_paths"] = relative_fields

    scanned_suffixes = {".py", ".sh", ".json", ".md", ".txt"}
    forbidden_hits: list[str] = []
    for path in PACKAGE_ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in scanned_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in FORBIDDEN_PATTERNS:
            if pattern in text:
                forbidden_hits.append(f"{path.relative_to(PACKAGE_ROOT)}:{pattern}")
    checks["forbidden_path_hits"] = forbidden_hits
    failures.extend(f"forbidden server-path token: {hit}" for hit in forbidden_hits)

    syntax_failures: list[str] = []
    imports: set[str] = set()
    runnable_python = sorted((PACKAGE_ROOT / "src").glob("*.py")) + sorted(
        (PACKAGE_ROOT / "scripts").glob("*.py")
    )
    for path in runnable_python:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            syntax_failures.append(f"{path.relative_to(PACKAGE_ROOT)}:{exc.lineno}:{exc.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".", 1)[0])
    checks["python_syntax_failures"] = syntax_failures
    failures.extend(f"Python syntax: {item}" for item in syntax_failures)

    requirements = requirement_names(PACKAGE_ROOT / "requirements.txt")
    local_modules = {path.stem for path in (PACKAGE_ROOT / "src").glob("*.py")}
    local_modules.update(path.stem for path in (PACKAGE_ROOT / "scripts").glob("*.py"))
    missing_imports = []
    for module in sorted(imports):
        if module in sys.stdlib_module_names or module in local_modules:
            continue
        requirement = IMPORT_TO_REQUIREMENT.get(module, module.replace("_", "-"))
        if requirement.lower() not in requirements:
            missing_imports.append(f"{module}->{requirement}")
    checks["missing_import_declarations"] = missing_imports
    failures.extend(f"missing requirement declaration: {item}" for item in missing_imports)

    bash = shutil.which("bash")
    if bash:
        result = subprocess.run(
            [bash, "-n", "run_all.sh"],
            cwd=PACKAGE_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        checks["shell_syntax"] = {
            "checked_with": bash,
            "return_code": result.returncode,
            "stderr": result.stderr.strip(),
        }
        if result.returncode != 0:
            failures.append(f"shell syntax failed: {result.stderr.strip()}")
    else:
        shell_failures = fallback_bash_check(PACKAGE_ROOT / "run_all.sh")
        checks["shell_syntax"] = {
            "checked_with": "portable structural fallback (native bash unavailable)",
            "return_code": 0 if not shell_failures else 1,
            "failures": shell_failures,
        }
        failures.extend(f"shell syntax fallback failed: {item}" for item in shell_failures)

    runner_text = (PACKAGE_ROOT / "scripts" / "run_experiments.py").read_text(encoding="utf-8")
    resume_tokens = ("DONE.json", "FAILED.json", "CHECKPOINT.json", "fingerprint")
    missing_resume_tokens = [token for token in resume_tokens if token not in runner_text]
    checks["missing_resume_tokens"] = missing_resume_tokens
    failures.extend(f"resume logic token missing: {token}" for token in missing_resume_tokens)

    pipeline_text = (PACKAGE_ROOT / "src" / "canonical_v2_pipeline.py").read_text(
        encoding="utf-8"
    ) if (PACKAGE_ROOT / "src" / "canonical_v2_pipeline.py").is_file() else ""
    required_environment_tokens = (
        "SAUIR_CONFIG_PATH",
        "SAUIR_OUTPUT_DIR",
        "SAUIR_RUN_ID",
        "SAUIR_DATA_MODE",
        "SAUIR_SBERT_NAME",
    )
    missing_environment_tokens = [
        token for token in required_environment_tokens if token not in pipeline_text
    ]
    checks["missing_config_references"] = missing_environment_tokens
    failures.extend(f"pipeline config reference missing: {token}" for token in missing_environment_tokens)

    try:
        q2_plan = json.loads((PACKAGE_ROOT / "Q2_EXPERIMENT_PLAN.json").read_text(encoding="utf-8"))
        plan_entries = {item["id"]: item for item in q2_plan["experiments"]}
    except Exception as exc:
        plan_entries = {}
        failures.append(f"Q2 plan JSON invalid: {exc}")
    configured = {item["id"]: item for item in config.get("experiments", [])} if config else {}
    canonical = configured.get("canonical_v2", {})
    if canonical.get("enabled") is not False or canonical.get("frozen") is not True:
        failures.append("canonical_v2 must remain enabled=false and frozen=true")
    q2_configured = {key: value for key, value in configured.items() if value.get("suite") == "q2_upgrade"}
    missing_plan_entries = sorted(set(q2_configured) - set(plan_entries))
    missing_config_entries = sorted(set(plan_entries) - set(q2_configured))
    if missing_plan_entries:
        failures.append(f"Q2 config entries missing from plan: {missing_plan_entries}")
    if missing_config_entries:
        failures.append(f"Q2 plan entries missing from config: {missing_config_entries}")
    dependency_mismatches = {
        key: {
            "plan": sorted(plan_entries[key].get("dependency", [])),
            "config": sorted(q2_configured[key].get("depends_on", [])),
        }
        for key in sorted(set(plan_entries) & set(q2_configured))
        if sorted(plan_entries[key].get("dependency", []))
        != sorted(q2_configured[key].get("depends_on", []))
    }
    if dependency_mismatches:
        failures.append(f"Q2 plan/config dependency mismatch: {dependency_mismatches}")
    required_plan_fields = {
        "scientific_question", "hypothesis", "dataset_domain", "baseline_comparison",
        "variables", "seeds", "metrics", "statistical_test", "expected_runtime",
        "gpu_requirement", "dependency", "output_artifacts", "priority",
    }
    incomplete_plan_entries = {
        key: sorted(required_plan_fields - set(value))
        for key, value in plan_entries.items()
        if required_plan_fields - set(value)
    }
    if incomplete_plan_entries:
        failures.append(f"Q2 plan entries missing fields: {incomplete_plan_entries}")
    unapproved_enabled = sorted(
        key for key, value in q2_configured.items()
        if value.get("enabled", False) and not value.get("approved", False)
    )
    if unapproved_enabled:
        failures.append(f"enabled Q2 entries are not approved: {unapproved_enabled}")
    q2_suite_text = (PACKAGE_ROOT / "src" / "q2_suite.py").read_text(encoding="utf-8")
    missing_operations = sorted(
        value.get("operation", "") for value in q2_configured.values()
        if f'"{value.get("operation", "")}"' not in q2_suite_text
    )
    if missing_operations:
        failures.append(f"Q2 operation missing from dispatcher: {missing_operations}")
    heuristic = q2_configured.get("q2_heuristic_feature_sensitivity", {})
    heuristic_plan = plan_entries.get("q2_heuristic_feature_sensitivity", {})
    if heuristic.get("priority") != "REQUIRED" or heuristic_plan.get("priority") != "REQUIRED":
        failures.append("q2_heuristic_feature_sensitivity must be REQUIRED in config and plan")
    cross_domain = q2_configured.get("q2_cross_domain_validation", {})
    cross_plan = plan_entries.get("q2_cross_domain_validation", {})
    required_protocols = {"fixed-candidate", "complete-pool ranking"}
    if len(set(cross_domain.get("seeds", []))) < 3 or len(set(cross_plan.get("seeds", []))) < 3:
        failures.append("q2_cross_domain_validation must prescribe at least three distinct seeds")
    if set(cross_domain.get("protocols", [])) != required_protocols:
        failures.append("Clothing cross-domain config must use the same fixed-candidate and complete-pool protocols")
    cross_variables = cross_plan.get("variables", {})
    if set(cross_variables.get("protocol", [])) != required_protocols:
        failures.append("Clothing cross-domain plan must declare both fair evaluation protocols")
    gate = q2_configured.get("q2_robustness_claim_gate", {})
    gate_thresholds = gate.get("robust_claim_thresholds", {})
    required_gate_keys = {
        "primary_metric", "practical_effect_thresholds", "noninferiority_margins",
        "minimum_seed_count", "minimum_positive_seed_fraction",
        "maximum_seeds_below_noninferiority", "severe_sparsity_ratios",
        "required_stress_constraints", "required_cross_domain_protocols",
        "support_requires_practical_effect_with_ci_lower_at_least_zero",
    }
    if required_gate_keys - set(gate_thresholds):
        failures.append(f"robust claim thresholds missing: {sorted(required_gate_keys - set(gate_thresholds))}")
    if gate_thresholds.get("minimum_seed_count", 0) < 5:
        failures.append("robust claim gate must require the five-seed stability evidence")
    if gate_thresholds.get("minimum_positive_seed_fraction", 0) < 0.8:
        failures.append("robust claim gate multi-seed positive-direction threshold must be at least 0.8")
    if "absence of statistical significance" not in q2_suite_text:
        failures.append("robust claim gate must explicitly prevent non-significance from yielding SUPPORT")
    checks["q2_plan_entries"] = sorted(plan_entries)
    checks["q2_config_entries"] = sorted(q2_configured)
    checks["q2_missing_plan_fields"] = incomplete_plan_entries
    checks["q2_dependency_mismatches"] = dependency_mismatches
    checks["canonical_v2_frozen_disabled"] = (
        canonical.get("enabled") is False and canonical.get("frozen") is True
    )
    checks["q2_requested_gate_updates"] = {
        "heuristic_required": heuristic.get("priority") == "REQUIRED" and heuristic_plan.get("priority") == "REQUIRED",
        "cross_domain_seed_count": len(set(cross_domain.get("seeds", []))),
        "clothing_matched_protocols": set(cross_domain.get("protocols", [])) == required_protocols,
        "robust_gate_threshold_keys": sorted(gate_thresholds),
    }

    checks["status"] = "PASS" if not failures else "FAIL"
    checks["failures"] = failures
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
