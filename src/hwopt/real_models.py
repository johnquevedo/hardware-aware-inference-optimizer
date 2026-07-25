from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models

from .models import ModelBundle

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGEWOOF_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz"

# Canonical ImageNet-1K indices for the WNID-named public validation folders.
IMAGENETTE_TARGETS = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}
IMAGEWOOF_TARGETS = {
    "n02086240": 155,
    "n02087394": 159,
    "n02088364": 162,
    "n02089973": 167,
    "n02093754": 182,
    "n02096294": 193,
    "n02099601": 207,
    "n02105641": 229,
    "n02111889": 258,
    "n02115641": 273,
}


@dataclass(frozen=True)
class RealModelSpec:
    name: str
    dataset: str
    constructor: Callable[[], tuple[nn.Module, Callable]]
    weights_id: str


def _resnet18() -> tuple[nn.Module, Callable]:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    return models.resnet18(weights=weights).eval(), weights.transforms()


def _mobilenet() -> tuple[nn.Module, Callable]:
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    return models.mobilenet_v3_small(weights=weights).eval(), weights.transforms()


def _efficientnet() -> tuple[nn.Module, Callable]:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    return models.efficientnet_b0(weights=weights).eval(), weights.transforms()


REAL_MODEL_SPECS = {
    "resnet18": RealModelSpec("resnet18", "imagenette", _resnet18, "ResNet18_Weights.IMAGENET1K_V1"),
    "mobilenet_v3_small": RealModelSpec(
        "mobilenet_v3_small",
        "imagenette",
        _mobilenet,
        "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
    ),
    "efficientnet_b0": RealModelSpec(
        "efficientnet_b0",
        "imagewoof",
        _efficientnet,
        "EfficientNet_B0_Weights.IMAGENET1K_V1",
    ),
}


def load_real_bundle(
    name: str,
    data_root: str | Path,
    samples: int = 256,
    seed: int = 20260725,
) -> tuple[ModelBundle, dict[str, object]]:
    spec = REAL_MODEL_SPECS[name]
    root = Path(data_root)
    dataset_dir = root / ("imagenette2-160" if spec.dataset == "imagenette" else "imagewoof2-160")
    if not dataset_dir.exists():
        raise FileNotFoundError(f"{dataset_dir} is missing; run `hwopt prepare-data --data-root {root}`")
    model, transform = spec.constructor()
    model_state_hash = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        model_state_hash.update(key.encode())
        model_state_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    target_map = IMAGENETTE_TARGETS if spec.dataset == "imagenette" else IMAGEWOOF_TARGETS
    records = [
        (path, target_map[path.parent.name])
        for path in sorted((dataset_dir / "val").glob("*/*"))
        if path.suffix.lower() in {".jpeg", ".jpg", ".png"} and path.parent.name in target_map
    ]
    rng = random.Random(seed)
    rng.shuffle(records)
    selected = sorted(records[: min(samples, len(records))], key=lambda item: str(item[0]))
    tensors = []
    labels = []
    sample_hash = hashlib.sha256()
    for path, label in selected:
        payload = path.read_bytes()
        sample_hash.update(str(path.relative_to(dataset_dir)).encode())
        sample_hash.update(hashlib.sha256(payload).digest())
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGB")))
        labels.append(label)
    bundle = ModelBundle(
        name=name,
        model=model,
        inputs=torch.stack(tensors),
        labels=torch.tensor(labels, dtype=torch.long),
    )
    provenance = {
        "model": name,
        "weights": spec.weights_id,
        "model_state_sha256": model_state_hash.hexdigest(),
        "dataset": spec.dataset,
        "dataset_url": IMAGENETTE_URL if spec.dataset == "imagenette" else IMAGEWOOF_URL,
        "split": "val",
        "available_samples": len(records),
        "evaluated_samples": len(selected),
        "sampling_seed": seed,
        "selected_sample_sha256": sample_hash.hexdigest(),
        "class_to_imagenet_index": target_map,
    }
    manifest_path = root / "dataset_manifest.json"
    if manifest_path.exists():
        provenance["dataset_archive"] = json.loads(manifest_path.read_text())[spec.dataset]
    return bundle, provenance


def write_provenance(path: str | Path, value: dict[str, object]) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
