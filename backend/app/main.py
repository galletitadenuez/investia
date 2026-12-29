import os
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from pathlib import Path
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

app = FastAPI(title="INVESTIA API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_conn():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise HTTPException(status_code=500, detail="Falta DATABASE_URL en backend/.env")
    return psycopg2.connect(db_url, cursor_factory=RealDictCursor)


class RetirementRequest(BaseModel):
    initial_amount: float = Field(ge=0, default=1000.0)
    monthly_contribution: float = Field(ge=0, default=200.0)
    annual_rate_pct: float = Field(ge=0, le=30, default=7.0)
    years: int = Field(ge=1, le=50, default=20)


@app.get("/health")
def health_check():
    return {"status": "ok", "project": "INVESTIA", "universe": "US ETFs"}


@app.get("/etfs")
def list_etfs():
    sql = """
        SELECT DISTINCT ON (m.ticker)
            m.ticker, m.name, m.category, m.expense_ratio, m.currency,
            p.trade_date AS last_date, p.close AS last_close, p.volume
        FROM etf_metadata m
        LEFT JOIN etf_prices_daily p ON p.ticker = m.ticker
        ORDER BY m.ticker, p.trade_date DESC;
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return {"count": cur.rowcount, "items": cur.fetchall()}


@app.get("/ml/metrics")
def get_ml_metrics():
    sql = """
        SELECT DISTINCT ON (model_type)
            id, model_type, target_variable, as_of_date, metric_name, metric_value, created_at
        FROM ml_etf_runs
        ORDER BY model_type, id DESC;
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return {"items": cur.fetchall()}


@app.post("/retirement/simulate")
def simulate_retirement(payload: RetirementRequest):
    r_monthly = (payload.annual_rate_pct / 100.0) / 12.0
    balance = payload.initial_amount
    total_contributed = payload.initial_amount
    yearly_projection = []

    for year in range(1, payload.years + 1):
        for _ in range(12):
            balance = (balance + payload.monthly_contribution) * (1.0 + r_monthly)
            total_contributed += payload.monthly_contribution
        yearly_projection.append({
            "year": year,
            "balance": round(balance, 2),
            "contributed": round(total_contributed, 2),
            "estimated_growth": round(balance - total_contributed, 2),
        })

    return {
        "disclaimer": "Simulación matemática con fines educativos; no constituye asesoría financiera.",
        "final_balance": round(balance, 2),
        "total_contributed": round(total_contributed, 2),
        "estimated_growth": round(balance - total_contributed, 2),
        "projection": yearly_projection,
    }
