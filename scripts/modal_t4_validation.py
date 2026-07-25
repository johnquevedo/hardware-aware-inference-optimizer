"""Ephemeral, cost-bounded Modal T4 validation.

This file is intentionally run with ``modal run`` rather than deployed. The
single remote invocation has a two-hour platform timeout, a shorter benchmark
deadline, no user-configured retries, and one-container scaling.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "hwopt-modal-t4-validation"
VOLUME_NAME = "hwopt-modal-t4-artifacts"
REMOTE_ROOT = Path("/results")
BENCHMARK_TIMEOUT_SECONDS = 6_600
FUNCTION_TIMEOUT_SECONDS = 7_200

app = modal.App(
    APP_NAME,
    tags={"project": "hardware-aware-model-optimizer", "phase": "t4-validation"},
)
volume = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:26.06-py3")
    .entrypoint([])
    .uv_pip_install(
        "nvidia-ml-py>=13.580",
        "onnx>=1.17",
        "onnxruntime-gpu[cuda,cudnn]>=1.24",
        "psutil>=6.0",
        "pydantic>=2.9",
        "ray[default]>=2.40",
    )
    .add_local_file("pyproject.toml", "/app/pyproject.toml", copy=True)
    .add_local_file("README.md", "/app/README.md", copy=True)
    .add_local_dir("src", "/app/src", copy=True)
    .run_commands("cd /app && python -m pip install --no-deps -e .")
    .add_local_file(
        "data/public/imagenette2-160.tgz",
        "/assets/imagenette2-160.tgz",
        copy=True,
    )
    .add_local_file(
        "data/public/imagewoof2-160.tgz",
        "/assets/imagewoof2-160.tgz",
        copy=True,
    )
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _ray_archive_evidence(archives: list[Path]) -> dict[str, object]:
    import ray

    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)

    @ray.remote
    def hash_archive(path: str) -> dict[str, object]:
        source = Path(path)
        return {
            "path": path,
            "sha256": _sha256(source),
            "bytes": source.stat().st_size,
            "worker_pid": os.getpid(),
        }

    records = ray.get([hash_archive.remote(str(path)) for path in archives])
    evidence = {
        "ray_version": ray.__version__,
        "driver_pid": os.getpid(),
        "worker_results": records,
    }
    ray.shutdown()
    return evidence


def _artifact_checksums(root: Path) -> dict[str, dict[str, object]]:
    return {
        str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "artifact-checksums.json"
    }


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16_384,
    timeout=FUNCTION_TIMEOUT_SECONDS,
    max_containers=1,
    scaledown_window=2,
    volumes={str(REMOTE_ROOT): volume},
)
def validate(run_id: str) -> dict[str, object]:
    started_at = datetime.now(UTC)
    started_monotonic = time.monotonic()
    run_root = REMOTE_ROOT / run_id
    guard = run_root / "invocation-started.json"
    run_root.mkdir(parents=True, exist_ok=True)
    if guard.exists():
        raise RuntimeError(f"run {run_id} already started; refusing duplicate metered execution")
    _write_json(
        guard,
        {
            "run_id": run_id,
            "started_at": started_at.isoformat(),
            "pid": os.getpid(),
            "function_timeout_seconds": FUNCTION_TIMEOUT_SECONDS,
            "benchmark_timeout_seconds": BENCHMARK_TIMEOUT_SECONDS,
        },
    )
    volume.commit()

    archives = [
        Path("/assets/imagenette2-160.tgz"),
        Path("/assets/imagewoof2-160.tgz"),
    ]
    data_root = Path("/tmp/data/public")
    data_root.mkdir(parents=True, exist_ok=True)
    ray_evidence = _ray_archive_evidence(archives)
    _write_json(run_root / "ray-evidence.json", ray_evidence)
    for archive in archives:
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(data_root, filter="data")
    _write_json(
        data_root / "dataset_manifest.json",
        {
            record["path"].split("/")[-1].split("2-160")[0].rstrip("2-"): record
            for record in ray_evidence["worker_results"]  # type: ignore[index]
        },
    )

    environment_dir = run_root / "execution"
    environment_dir.mkdir()
    commands = {
        "nvidia-smi.txt": ["nvidia-smi"],
        "trtexec-version.txt": ["/usr/src/tensorrt/bin/trtexec", "--version"],
        "pip-freeze.txt": ["python", "-m", "pip", "freeze", "--all"],
    }
    for filename, command in commands.items():
        completed = subprocess.run(command, text=True, capture_output=True, timeout=60)
        (environment_dir / filename).write_text(completed.stdout + completed.stderr)
    trtexec = Path("/usr/local/bin/trtexec")
    if not trtexec.exists():
        trtexec.symlink_to("/usr/src/tensorrt/bin/trtexec")

    benchmark_root = run_root / "benchmarks" / "real-gpu"
    benchmark_log = environment_dir / "benchmark.log"
    command = [
        "hwopt",
        "real-benchmark",
        "--output",
        str(benchmark_root),
        "--data-root",
        str(data_root),
        "--device",
        "cuda",
        "--samples",
        "256",
        "--warmup",
        "10",
        "--iterations",
        "50",
        "--p95-limit-ms",
        "100",
    ]
    status = "failed"
    reason = None
    try:
        with benchmark_log.open("w") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=BENCHMARK_TIMEOUT_SECONDS,
            )
        if completed.returncode != 0:
            reason = f"benchmark exited with status {completed.returncode}"
        else:
            status = "success"
    except subprocess.TimeoutExpired:
        reason = f"benchmark exceeded {BENCHMARK_TIMEOUT_SECONDS} seconds"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"

    # Raw samples and all failed/unsupported trial records are embedded in
    # trials.jsonl. Intermediate per-trial graphs are removed after their
    # artifact sizes and build logs have been recorded.
    for trials_dir in benchmark_root.glob("*/trials"):
        shutil.rmtree(trials_dir)

    finished_at = datetime.now(UTC)
    execution = {
        "run_id": run_id,
        "status": status,
        "reason": reason,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "elapsed_seconds": time.monotonic() - started_monotonic,
        "function_timeout_seconds": FUNCTION_TIMEOUT_SECONDS,
        "benchmark_timeout_seconds": BENCHMARK_TIMEOUT_SECONDS,
        "modal_app_name": APP_NAME,
        "modal_volume_name": VOLUME_NAME,
        "resources": {"gpu": "T4", "gpu_count": 1, "cpu_cores": 4, "memory_mib": 16_384},
    }
    _write_json(environment_dir / "execution.json", execution)
    _write_json(run_root / "artifact-checksums.json", _artifact_checksums(run_root))

    archive_path = REMOTE_ROOT / f"{run_id}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as handle:
        handle.add(run_root, arcname=run_id)
    archive_sha256 = _sha256(archive_path)
    result = {
        **execution,
        "archive_path": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha256,
    }
    _write_json(REMOTE_ROOT / f"{run_id}.result.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_id: str) -> None:
    print(json.dumps(validate.remote(run_id), indent=2, sort_keys=True))
