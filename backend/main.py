import os
from pathlib import Path

import psycopg
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from model_def import ECGNet

load_dotenv(Path(__file__).resolve().parent / ".env")
DATABASE_URL = os.getenv("DATABASE_URL")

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

    result = {
        "prediction": CLASS_NAMES[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {n: round(float(p), 4) for n, p in zip(CLASS_NAMES, probs)},
    }

    try:
        with psycopg.connect(DATABASE_URL) as conn:
            conn.execute(
                "INSERT INTO predictions (predicted_class, confidence, probabilities, signal) "
                "VALUES (%s, %s, %s, %s)",
                (result["prediction"], result["confidence"],
                 Jsonb(result["probabilities"]), Jsonb(beat.signal)),
            )
    except Exception as e:
        print("DB save failed:", e)  # the prediction still returns even if saving fails

    return result


@app.get("/history")
def history(limit: int = 20):
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT id, predicted_class, confidence, created_at "
            "FROM predictions ORDER BY id DESC LIMIT %s",
            (limit,),
        ).fetchall()
    return [
        {"id": r[0], "prediction": r[1], "confidence": float(r[2]), "created_at": r[3].isoformat()}
        for r in rows
    ]