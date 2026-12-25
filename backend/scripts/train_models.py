import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/us_etfs_2y.csv")
ART_DIR = Path("artifacts")

def load_close_panel(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=[0, 1], index_col=0)
    raw.index = pd.to_datetime(raw.index)
    closes = {}
    for ticker in raw.columns.get_level_values(0).unique():
        sub = raw[ticker]
        col = "Close" if "Close" in sub.columns else sub.columns[0]
        closes[ticker] = pd.to_numeric(sub[col], errors="coerce")
    return pd.DataFrame(closes).sort_index().ffill()

def build_dataset(closes: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    rows = []
    for ticker in closes.columns:
        s = closes[ticker].dropna()
        ret_1d = s.pct_change()
        ret_5d = s.pct_change(5)
        ret_21d = s.pct_change(21)
        vol_21d = ret_1d.rolling(21).std() * np.sqrt(252)
        sma_20 = s.rolling(20).mean()
        dist_sma20 = (s / sma_20) - 1.0
        roll_max = s.rolling(63).max()
        drawdown_63d = (s / roll_max) - 1.0

        future_ret = (s.shift(-horizon) / s) - 1.0
        future_min_ret = s.rolling(horizon).min().shift(-horizon) / s - 1.0

        df_t = pd.DataFrame({
            "date": s.index,
            "ticker": ticker,
            "ret_5d": ret_5d,
            "ret_21d": ret_21d,
            "vol_21d": vol_21d,
            "dist_sma20": dist_sma20,
            "drawdown_63d": drawdown_63d,
            "target_ret_21d": future_ret,
            "future_min_ret": future_min_ret,
        }).dropna()

        # Etiqueta objetiva de riesgo: 0 = bajo, 1 = moderado, 2 = alto
        df_t["risk_label"] = np.where(
            df_t["future_min_ret"] < -0.10, 2,
            np.where(df_t["future_min_ret"] < -0.04, 1, 0)
        )
        rows.append(df_t)
    return pd.concat(rows, ignore_index=True).sort_values("date").reset_index(drop=True)

def main() -> None:
    ART_DIR.mkdir(exist_ok=True)
    closes = load_close_panel(DATA_PATH)
    ds = build_dataset(closes, horizon=21)

    features = ["ret_5d", "ret_21d", "vol_21d", "dist_sma20", "drawdown_63d"]
    dates = np.sort(ds["date"].unique())
    split_idx = int(len(dates) * 0.8)
    cutoff = dates[split_idx]

    train_df = ds[ds["date"] < cutoff]
    test_df = ds[ds["date"] >= cutoff]

    X_train, X_test = train_df[features], test_df[features]
    y_reg_train, y_reg_test = train_df["target_ret_21d"], test_df["target_ret_21d"]
    y_cls_train, y_cls_test = train_df["risk_label"], test_df["risk_label"]

    base_lr = LinearRegression().fit(X_train, y_reg_train)
    reg_model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1).fit(X_train, y_reg_train)
    cls_model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1).fit(X_train, y_cls_train)

    pred_lr = base_lr.predict(X_test)
    pred_reg = reg_model.predict(X_test)
    pred_cls = cls_model.predict(X_test)

    # K-Means sobre perfil reciente por ETF
    latest = ds.sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    cluster_cols = ["ret_21d", "vol_21d", "drawdown_63d"]
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(latest[cluster_cols])
    k = 3
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_cluster)
    sil = float(silhouette_score(X_cluster, kmeans.labels_)) if len(latest) > k else 0.0

    joblib.dump(reg_model, ART_DIR / "rf_regressor.joblib")
    joblib.dump(cls_model, ART_DIR / "rf_classifier.joblib")
    joblib.dump({"scaler": scaler, "model": kmeans, "cols": cluster_cols}, ART_DIR / "kmeans_etfs.joblib")

    metrics = {
        "cutoff_date": str(pd.Timestamp(cutoff).date()),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "regression_baseline_lr_rmse": float(root_mean_squared_error(y_reg_test, pred_lr)),
        "regression_rf_mae": float(mean_absolute_error(y_reg_test, pred_reg)),
        "regression_rf_rmse": float(root_mean_squared_error(y_reg_test, pred_reg)),
        "regression_rf_r2": float(r2_score(y_reg_test, pred_reg)),
        "classification_accuracy": float(accuracy_score(y_cls_test, pred_cls)),
        "classification_f1_weighted": float(f1_score(y_cls_test, pred_cls, average="weighted")),
        "kmeans_silhouette": sil,
        "clusters": {t: int(lbl) for t, lbl in zip(latest.index, kmeans.labels_)},
    }
    (ART_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
