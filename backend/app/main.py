import json
from pathlib import Path
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.predict import predict_etfs, retirement_projection

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

app = FastAPI(title="INVESTIA API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "project": "INVESTIA", "universe": "US ETFs"}


@app.get("/metrics")
def get_metrics():
    path = ARTIFACTS_DIR / "metrics.json"
    if not path.exists():
        return {"status": "missing", "detail": "Ejecuta scripts/train_models.py primero"}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/etfs/clusters")
def get_etf_clusters():
    path = ARTIFACTS_DIR / "kmeans_etfs.joblib"
    if not path.exists():
        return {"status": "missing", "detail": "Ejecuta scripts/train_models.py primero"}
    bundle = joblib.load(path)
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    clusters = (
        json.loads(metrics_path.read_text(encoding="utf-8")).get("clusters", {})
        if metrics_path.exists()
        else {}
    )
    return {"features": bundle["cols"], "clusters": clusters}


@app.get("/etfs/predictions")
def get_etf_predictions():
    return {"items": predict_etfs()}


@app.get("/retirement/simulate")
def simulate_retirement(
    initial_capital: float = 10000.0,
    monthly_contribution: float = 2000.0,
    years: int = 20,
    annual_return: float = 0.07,
    inflation: float = 0.03,
):
    return retirement_projection(
        initial_capital, monthly_contribution, years, annual_return, inflation
    )
