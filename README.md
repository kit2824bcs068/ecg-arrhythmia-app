# ECG Arrhythmia Detection App

An end-to-end app that classifies single heartbeats into 5 types using a 1D CNN in PyTorch, served by FastAPI, with predictions stored in PostgreSQL and a React front end.

> Educational project. Not a medical diagnostic tool.

## Architecture
React (Recharts) -> FastAPI -> PyTorch model -> PostgreSQL (prediction history)

## Dataset
MIT-BIH Arrhythmia Database (heartbeat segments, via Kaggle, PhysioNet source). 5 classes: Normal, Supraventricular, Ventricular, Fusion, Unclassifiable. The data is not included in this repo.

## Results (held-out test set, 21,892 beats)
The data is heavily imbalanced (about 83% Normal), so accuracy is misleading. Macro F1 and per-class recall are reported instead.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic regression (baseline) | 0.676 | 0.481 |
| 1D CNN (class-weighted loss) | 0.856 | 0.652 |

Ventricular recall is 0.958. Fusion and Supraventricular precision are still low (0.135 and 0.382), so many alerts are false alarms.

## Limitations
- The demo uses sample beats taken from the training data, so it is not a clinical validation.
- No separate validation split was used for tuning.

## Run Locally
1. Create a PostgreSQL database `ecg_db` and a `predictions` table (id, predicted_class, confidence, probabilities JSONB, signal JSONB, created_at).
2. In `backend/`, create `.env` with `DATABASE_URL=postgresql://user:password@localhost:5432/ecg_db`
3. Install and start the API:

```
python -m venv venv
venv\Scripts\activate
pip install torch fastapi uvicorn numpy "psycopg[binary]" python-dotenv
cd backend
uvicorn main:app --reload
```

4. Start the front end:

```
cd frontend
npm install
npm run dev
```

## API
| Method | Route | Description |
|---|---|---|
| GET | /health | Health check |
| POST | /predict | Body: 187 signal values. Returns class and probabilities |
| GET | /history | Recent predictions |