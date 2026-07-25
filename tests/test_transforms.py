import torch

from hwopt.models import builtin_model
from hwopt.transforms import apply_pruning, apply_quantization, serialized_size_mib


def test_pruning_is_permanent_and_measured():
    model = builtin_model("tiny_mlp", samples=8).clone_model()
    model, sparsity = apply_pruning(model, 0.25)
    assert 0.24 <= sparsity <= 0.26
    assert not any(name.endswith("_orig") for name, _ in model.named_parameters())


def test_dynamic_quantization_changes_real_module_and_reduces_artifact():
    model = builtin_model("tiny_mlp", samples=8).clone_model()
    original_size = serialized_size_mib(model)
    quantized = apply_quantization(model, "dynamic_int8", "cpu")
    assert type(quantized.net[0].weight).__module__.startswith("torchao")
    assert serialized_size_mib(quantized) < original_size
    with torch.inference_mode():
        assert quantized(torch.randn(2, 32)).shape == (2, 8)
