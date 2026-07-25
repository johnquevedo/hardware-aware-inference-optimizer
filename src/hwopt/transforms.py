from __future__ import annotations

import io
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import prune


class UnsupportedConfiguration(RuntimeError):
    pass


def apply_pruning(model: nn.Module, amount: float) -> tuple[nn.Module, float]:
    if not 0.0 <= amount < 1.0:
        raise ValueError("pruning amount must be in [0, 1)")
    if amount == 0:
        return model, 0.0
    parameters = [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, (nn.Linear, nn.Conv2d)) and getattr(module, "weight", None) is not None
    ]
    if not parameters:
        raise UnsupportedConfiguration("model has no supported prunable weights")
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in parameters:
        prune.remove(module, name)
    zeros = sum(int(torch.count_nonzero(module.weight == 0)) for module, _ in parameters)
    total = sum(module.weight.numel() for module, _ in parameters)
    return model, zeros / total


def apply_quantization(model: nn.Module, mode: str, device_kind: str) -> nn.Module:
    if mode == "none":
        return model
    if mode == "dynamic_int8":
        if device_kind != "cpu":
            raise UnsupportedConfiguration("dynamic INT8 configuration is CPU-only")
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

        quantize_(model, Int8DynamicActivationInt8WeightConfig())
        return model
    if mode == "fp16":
        if device_kind != "cuda":
            raise UnsupportedConfiguration("FP16 requires CUDA in this system")
        return model.half()
    raise UnsupportedConfiguration(f"unknown quantization mode: {mode}")


def serialized_size_mib(model: nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(buffer.getvalue()) / (1024 * 1024)


def export_onnx(model: nn.Module, sample: torch.Tensor, path: Path) -> Path:
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample,
        path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    checked = onnx.load(path)
    onnx.checker.check_model(checked)
    return path
