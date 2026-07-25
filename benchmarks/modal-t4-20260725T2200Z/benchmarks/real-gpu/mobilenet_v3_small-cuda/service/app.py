from __future__ import annotations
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
    MODEL = ort.InferenceSession(str(ROOT / "model.onnx"), providers=["CPUExecutionProvider"])
else:
    raise RuntimeError("TensorRT service requires the hwopt GPU runtime image")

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
    else:
        output = MODEL.run(None, {MODEL.get_inputs()[0].name: values})[0]
    return {"predictions": output.argmax(axis=1).tolist(), "logits": output.tolist()}
