from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from .transforms import UnsupportedConfiguration


class InferenceBackend(Protocol):
    def __call__(self, inputs: torch.Tensor) -> torch.Tensor: ...


class PyTorchBackend:
    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.input_dtype = next(self.model.parameters()).dtype

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(inputs.to(self.device, dtype=self.input_dtype)).float().cpu()


class OnnxRuntimeBackend:
    def __init__(self, model_path: Path, device_kind: str, cpu_threads: int | None) -> None:
        import onnxruntime as ort

        if device_kind == "cuda" and hasattr(ort, "preload_dlls"):
            # Prefer the CUDA/cuDNN libraries installed with the ORT wheel. This
            # avoids silently binding an incompatible system toolkit.
            ort.preload_dlls(directory="")
        options = ort.SessionOptions()
        if cpu_threads:
            options.intra_op_num_threads = cpu_threads
            options.inter_op_num_threads = 1
        available = ort.get_available_providers()
        if device_kind == "cuda":
            if "CUDAExecutionProvider" not in available:
                raise UnsupportedConfiguration("ONNX Runtime CUDAExecutionProvider is unavailable")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), options, providers=providers)
        self.providers = self.session.get_providers()
        if device_kind == "cuda" and "CUDAExecutionProvider" not in self.providers:
            raise UnsupportedConfiguration(
                f"ONNX Runtime did not activate CUDAExecutionProvider: {self.providers}"
            )
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.session.run(None, {self.input_name: inputs.detach().cpu().numpy()})[0]
        return torch.from_numpy(np.asarray(values))


class TensorRTBackend:
    """TensorRT 10+ runtime using CUDA tensors as zero-copy engine bindings."""

    def __init__(self, engine_path: Path, device_index: int = 0) -> None:
        if not torch.cuda.is_available():
            raise UnsupportedConfiguration("TensorRT requires a CUDA device")
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise UnsupportedConfiguration("TensorRT Python bindings are unavailable") from exc
        self.trt = trt
        self.version = trt.__version__
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError("TensorRT could not deserialize the built engine")
        self.context = self.engine.create_execution_context()
        self.device = torch.device("cuda", device_index)
        self.input_names = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
        ]
        self.output_names = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        ]
        if len(self.input_names) != 1 or len(self.output_names) != 1:
            raise UnsupportedConfiguration("current TensorRT backend supports one input and one output")

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        trt = self.trt
        input_name = self.input_names[0]
        output_name = self.output_names[0]
        input_dtype = trt.nptype(self.engine.get_tensor_dtype(input_name))
        input_torch_dtype = torch.from_numpy(np.empty((), dtype=input_dtype)).dtype
        value = inputs.to(self.device, dtype=input_torch_dtype).contiguous()
        if not self.context.set_input_shape(input_name, tuple(value.shape)):
            raise RuntimeError(f"TensorRT rejected input shape {tuple(value.shape)}")
        output_shape = tuple(self.context.get_tensor_shape(output_name))
        dtype = trt.nptype(self.engine.get_tensor_dtype(output_name))
        torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
        output = torch.empty(output_shape, dtype=torch_dtype, device=self.device)
        self.context.set_tensor_address(input_name, value.data_ptr())
        self.context.set_tensor_address(output_name, output.data_ptr())
        stream = torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        stream.synchronize()
        return output.float().cpu()


def build_tensorrt_engine(
    onnx_path: Path,
    engine_path: Path,
    input_shape: tuple[int, ...],
    max_batch_size: int,
    fp16: bool,
) -> dict[str, str | float]:
    executable = shutil.which("trtexec")
    if not executable:
        raise UnsupportedConfiguration("trtexec is not installed")
    sample = "x".join(str(value) for value in input_shape)
    min_shape = "x".join(["1", *[str(value) for value in input_shape[1:]]])
    max_shape = "x".join([str(max_batch_size), *[str(value) for value in input_shape[1:]]])
    command = [
        executable,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--minShapes=input:{min_shape}",
        f"--optShapes=input:{sample}",
        f"--maxShapes=input:{max_shape}",
        "--skipInference",
    ]
    completed = subprocess.run(command, text=True, capture_output=True, timeout=900)
    log = completed.stdout + "\n" + completed.stderr
    if completed.returncode != 0 or not engine_path.exists():
        tail = "\n".join(log.splitlines()[-25:])
        raise RuntimeError(f"trtexec engine build failed:\n{tail}")
    match = re.search(r"Engine built in ([0-9.]+) sec", log)
    return {
        "trtexec": executable,
        "precision_source": "strongly_typed_fp16_onnx" if fp16 else "fp32_onnx",
        "build_seconds": float(match.group(1)) if match else -1.0,
        "build_log_tail": "\n".join(log.splitlines()[-10:]),
    }
