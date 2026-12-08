from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model_def import ECGNet

CLASS_NAMES = ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unclassifiable"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "ecgnet.pt"

model = ECGNet()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

app = FastAPI(title="ECG Arrhythmia API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Beat(BaseModel):
    signal: list[float]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(beat: Beat):
    if len(beat.signal) != 187:
        raise HTTPException(status_code=400, detail="signal must contain exactly 187 values")
    x = torch.tensor(beat.signal, dtype=torch.float32).view(1, 1, 187)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    idx = int(probs.argmax())
    return {
        "prediction": CLASS_NAMES[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {n: round(float(p), 4) for n, p in zip(CLASS_NAMES, probs)},
    }