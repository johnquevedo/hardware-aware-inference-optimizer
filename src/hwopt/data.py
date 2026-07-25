from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from .real_models import IMAGENETTE_URL, IMAGEWOOF_URL


def prepare_public_datasets(root: str | Path) -> dict[str, dict[str, str | int]]:
    destination = Path(root)
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, url, directory in (
        ("imagenette", IMAGENETTE_URL, "imagenette2-160"),
        ("imagewoof", IMAGEWOOF_URL, "imagewoof2-160"),
    ):
        archive = destination / Path(url).name
        if not archive.exists():
            urllib.request.urlretrieve(url, archive)
        digest = _sha256(archive)
        target = destination / directory
        if not target.exists():
            with tarfile.open(archive, "r:gz") as handle:
                _safe_extract(handle, destination)
        records[name] = {
            "url": url,
            "archive": str(archive),
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": digest,
            "extracted_directory": str(target),
        }
    (destination / "dataset_manifest.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.getmembers():
        resolved = (destination / member.name).resolve()
        if root not in resolved.parents and resolved != root:
            raise ValueError(f"unsafe archive member: {member.name}")
    archive.extractall(destination, filter="data")
