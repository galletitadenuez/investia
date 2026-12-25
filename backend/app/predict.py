from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "us_etfs_2y.csv"
FEATURES = ["ret_5d", "ret_21d", "vol_21d", "dist_sma20", "drawdown_63d"]
RISK_LABELS = {0: "bajo", 1: "moderado", 2: "alto"}

def _latest_features_by_ticker() -> pd.DataFrame:
    raw = pd.read_csv(DATA_PATH, header=[0, 1], index_col=0)
    raw.index = pd.to_datetime(raw.index)
    closes = pd.DataFrame({
        t: pd.to_numeric(raw[t]["Close"] if "Close" in raw[t].columns else raw[t].iloc[:, 0], errors="coerce")
        for t in raw.columns.get_level_values(0).unique()
    }).sort_index().ffill()

    rows = []
    for ticker in closes.columns:
        s = closes[ticker].dropna()
        ret_1d = s.pct_change()
        df_t = pd.DataFrame({
            "ticker": ticker,
            "close": s,
            "ret_5d": s.pct_change(5),
            "ret_21d": s.pct_change(21),
            "vol_21d": ret_1d.rolling(21).std() * np.sqrt(252),
            "dist_sma20": (s / s.rolling(20).mean()) - 1.0,
            "drawdown_63d": (s / s.rolling(63).max()) - 1.0,
        }).dropna()
        if not df_t.empty:
            rows.append(df_t.iloc[-1])
    return pd.DataFrame(rows).set_index("ticker")

def predict_etfs() -> list[dict]:
    reg = joblib.load(ARTIFACTS_DIR / "rf_regressor.joblib")
    cls = joblib.load(ARTIFACTS_DIR / "rf_classifier.joblib")
    latest = _latest_features_by_ticker()
    X = latest[FEATURES]
    pred_ret = reg.predict(X)
    pred_risk = cls.predict(X)
    out = []
    for ticker, r_val, k_val in zip(latest.index, pred_ret, pred_risk):
        out.append({
            "ticker": ticker,
            "close": round(float(latest.loc[ticker, "close"]), 2),
            "pred_ret_21d": round(float(r_val), 4),
            "risk_level": RISK_LABELS.get(int(k_val), "desconocido"),
        })
    return sorted(out, key=lambda x: x["pred_ret_21d"], reverse=True)

def retirement_projection(
    initial_capital: float,
    monthly_contribution: float,
    years: int,
    annual_return: float = 0.07,
    inflation: float = 0.03,
) -> dict:
    months = years * 12
    r_m = annual_return / 12.0
    balance = initial_capital
    for _ in range(months):
        balance = balance * (1.0 + r_m) + monthly_contribution
    real_balance = balance / ((1.0 + inflation) ** years)
    total_contributed = initial_capital + monthly_contribution * months
    return {
        "years": years,
        "total_contributed": round(total_contributed, 2),
        "nominal_balance": round(balance, 2),
        "inflation_adjusted_balance": round(real_balance, 2),
        "educational_disclaimer": "Estimación educativa sin asesoría financiera ni garantía de rendimiento.",
    }
