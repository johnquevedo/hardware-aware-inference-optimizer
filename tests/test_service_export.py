import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hwopt.evaluator import evaluate_trial
from hwopt.exporter import export_service
from hwopt.models import builtin_model
from hwopt.schema import TrialConfig


def test_exported_service_loads_and_predicts(tmp_path: Path, monkeypatch):
    bundle = builtin_model("tiny_mlp", samples=8)
    result = evaluate_trial(
        bundle,
        TrialConfig(batch_size=2),
        tmp_path / "trial",
        warmup_iterations=0,
        benchmark_iterations=1,
    )
    service = export_service(bundle, result, tmp_path / "service")
    namespace = {"__file__": str(service / "app.py")}
    exec((service / "app.py").read_text(), namespace)
    client = TestClient(namespace["app"])
    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/predict", json={"inputs": bundle.inputs[:2].tolist()})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    assert json.loads((service / "manifest.json").read_text())["model_name"] == "tiny_mlp"


def test_exported_onnx_int8_service_loads_and_predicts(tmp_path: Path):
    bundle = builtin_model("tiny_mlp", samples=8)
    result = evaluate_trial(
        bundle,
        TrialConfig(runtime="onnxruntime", quantization="dynamic_int8", batch_size=2),
        tmp_path / "trial",
        warmup_iterations=0,
        benchmark_iterations=1,
    )
    assert result.status == "success", result.reason
    service = export_service(bundle, result, tmp_path / "service")
    namespace = {"__file__": str(service / "app.py")}
    exec((service / "app.py").read_text(), namespace)
    client = TestClient(namespace["app"])
    response = client.post("/predict", json={"inputs": bundle.inputs[:3].tolist()})
    assert response.status_code == 200
    assert response.json()["predictions"] == bundle.labels[:3].tolist()


def test_pytorch_int8_trial_is_explicitly_non_deployable(tmp_path: Path):
    bundle = builtin_model("tiny_mlp", samples=8)
    result = evaluate_trial(
        bundle,
        TrialConfig(runtime="pytorch", quantization="dynamic_int8", batch_size=2),
        tmp_path / "trial",
        warmup_iterations=0,
        benchmark_iterations=1,
    )
    assert result.status == "success", result.reason
    assert result.metadata["deployable"] is False
    with pytest.raises(ValueError, match="TorchAO"):
        export_service(bundle, result, tmp_path / "service")
