from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from .backends import build_tensorrt_engine
from .models import ModelBundle
from .schema import TrialResult
from .transforms import apply_pruning, apply_quantization, export_onnx

SERVICE_APP = """from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
RUNTIME = MANIFEST["runtime"]

if RUNTIME == "pytorch":
    import torch
    if MANIFEST["artifact_format"] == "torchscript":
        MODEL = torch.jit.load(str(ROOT / "model.pt"), map_location=MANIFEST["device"])
    else:
        # This bundle is generated locally from a trusted model. Never load an
        # untrusted pickle artifact.
        MODEL = torch.load(
            str(ROOT / "model.pth"),
            map_location=MANIFEST["device"],
            weights_only=False,
        ).eval()
elif RUNTIME == "onnxruntime":
    import onnxruntime as ort
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if MANIFEST["device"].startswith("cuda")
        else ["CPUExecutionProvider"]
    )
    MODEL = ort.InferenceSession(str(ROOT / "model.onnx"), providers=providers)
elif RUNTIME == "tensorrt":
    import tensorrt as trt
    import torch

    class TensorRTModel:
        def __init__(self):
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(
                (ROOT / "model.engine").read_bytes()
            )
            if self.engine is None:
                raise RuntimeError("TensorRT could not deserialize model.engine")
            self.context = self.engine.create_execution_context()
            self.device = torch.device(MANIFEST["device"])
            self.input_name = next(
                self.engine.get_tensor_name(i)
                for i in range(self.engine.num_io_tensors)
                if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
                == trt.TensorIOMode.INPUT
            )
            self.output_name = next(
                self.engine.get_tensor_name(i)
                for i in range(self.engine.num_io_tensors)
                if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
                == trt.TensorIOMode.OUTPUT
            )

        def __call__(self, values):
            input_dtype = trt.nptype(self.engine.get_tensor_dtype(self.input_name))
            torch_dtype = torch.from_numpy(np.empty((), dtype=input_dtype)).dtype
            value = torch.from_numpy(values).to(
                self.device, dtype=torch_dtype
            ).contiguous()
            if not self.context.set_input_shape(self.input_name, tuple(value.shape)):
                raise RuntimeError(f"TensorRT rejected input shape {tuple(value.shape)}")
            output_shape = tuple(self.context.get_tensor_shape(self.output_name))
            output_dtype = trt.nptype(self.engine.get_tensor_dtype(self.output_name))
            output_torch_dtype = torch.from_numpy(
                np.empty((), dtype=output_dtype)
            ).dtype
            output = torch.empty(
                output_shape, dtype=output_torch_dtype, device=self.device
            )
            self.context.set_tensor_address(self.input_name, value.data_ptr())
            self.context.set_tensor_address(self.output_name, output.data_ptr())
            stream = torch.cuda.current_stream(self.device)
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed")
            stream.synchronize()
            return output.float().cpu().numpy()

    MODEL = TensorRTModel()
else:
    raise RuntimeError(f"unsupported runtime: {RUNTIME}")

app = FastAPI(title="Hardware-aware optimized inference service")

class PredictionRequest(BaseModel):
    inputs: list

@app.get("/health")
def health():
    return {"status": "ok", "runtime": RUNTIME, "configuration": MANIFEST["configuration_key"]}

@app.post("/predict")
def predict(request: PredictionRequest):
    values = np.asarray(request.inputs, dtype=np.float32)
    if RUNTIME == "pytorch":
        import torch
        with torch.inference_mode():
            output = MODEL(torch.from_numpy(values)).float().cpu().numpy()
    elif RUNTIME == "onnxruntime":
        output = MODEL.run(None, {MODEL.get_inputs()[0].name: values})[0]
    else:
        output = MODEL(values)
    return {"predictions": output.argmax(axis=1).tolist(), "logits": output.tolist()}
"""


def export_service(bundle: ModelBundle, result: TrialResult, output_dir: str | Path) -> Path:
    if result.status != "success":
        raise ValueError("only successful trials can be exported")
    if not result.metadata.get("deployable", True):
        raise ValueError(result.metadata.get("deployment_reason", "trial is not deployable"))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    config = result.config
    model = bundle.clone_model()
    model, realized = apply_pruning(model, config.pruning)
    manifest = {
        "model_name": bundle.name,
        "runtime": config.runtime,
        "device": config.device.torch_name,
        "configuration_key": config.key,
        "config": asdict(config),
        "metrics": result.to_dict(),
        "realized_sparsity": realized,
        "input_shape": [None, *bundle.input_shape],
    }
    if config.runtime == "pytorch":
        model = apply_quantization(model, config.quantization, config.device.kind)
        sample = bundle.inputs[: config.batch_size]
        if config.quantization == "fp16":
            sample = sample.half().to(config.device.torch_name)
            model = model.to(config.device.torch_name)
        manifest["artifact_format"] = "torchscript"
        traced = torch.jit.trace(model.eval(), sample)
        traced.save(str(destination / "model.pt"))
    else:
        manifest["artifact_format"] = "onnx"
        export_sample = bundle.inputs[: config.batch_size]
        if config.runtime == "tensorrt" and config.quantization == "fp16":
            model = apply_quantization(model, "fp16", config.device.kind).cpu()
            export_sample = export_sample.half()
        onnx_path = export_onnx(model, export_sample, destination / "model.onnx")
        if config.quantization == "dynamic_int8":
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantized = destination / "model.int8.onnx"
            quantize_dynamic(onnx_path, quantized, weight_type=QuantType.QInt8)
            shutil.move(quantized, onnx_path)
        if config.runtime == "tensorrt":
            build_tensorrt_engine(
                onnx_path,
                destination / "model.engine",
                tuple(bundle.inputs[: config.batch_size].shape),
                max(config.batch_size, 32),
                config.quantization == "fp16",
            )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (destination / "app.py").write_text(SERVICE_APP)
    (destination / "requirements.txt").write_text(
        "fastapi>=0.115\nnumpy>=2.0\nonnxruntime>=1.20\n"
        "tensorrt>=10\ntorch>=2.7\ntorchao>=0.17\nuvicorn>=0.32\n"
    )
    (destination / "README.md").write_text(
        "# Exported inference service\n\n"
        "Run `uvicorn app:app --host 0.0.0.0 --port 8000` in this directory. "
        "Inspect `manifest.json` for the exact measured configuration.\n"
    )
    return destination
