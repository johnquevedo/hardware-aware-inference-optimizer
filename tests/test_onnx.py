from pathlib import Path

import onnxruntime as ort
import torch

from hwopt.models import builtin_model
from hwopt.transforms import export_onnx


def test_onnx_export_and_runtime_parity(tmp_path: Path):
    bundle = builtin_model("tiny_mlp", samples=8)
    path = export_onnx(bundle.model, bundle.inputs[:2], tmp_path / "model.onnx")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"input": bundle.inputs[:3].numpy()})[0]
    with torch.inference_mode():
        expected = bundle.model(bundle.inputs[:3]).numpy()
    torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(expected), rtol=1e-4, atol=1e-5)
