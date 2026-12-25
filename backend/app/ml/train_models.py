import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, mean_absolute_error, root_mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

load_dotenv("backend/.env")


def get_connection():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("Falta DATABASE_URL en backend/.env")
    return psycopg2.connect(db_url)


def build_feature_table(conn) -> pd.DataFrame:
    query = """
        SELECT p.ticker, p.trade_date, p.close, p.volume, m.expense_ratio
        FROM etf_prices_daily p
        JOIN etf_metadata m ON m.ticker = p.ticker
        ORDER BY p.ticker, p.trade_date;
    """
    df = pd.read_sql(query, conn, parse_dates=["trade_date"])
    rows = []

    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("trade_date").reset_index(drop=True)
        g["ret_1d"] = g["close"].pct_change()
        g["ret_20d"] = g["close"].pct_change(20)
        g["vol_20d"] = g["ret_1d"].rolling(20).std() * np.sqrt(252)
        g["vol_60d"] = g["ret_1d"].rolling(60).std() * np.sqrt(252)
        g["roll_max"] = g["close"].rolling(60).max()
        g["drawdown_60d"] = (g["close"] - g["roll_max"]) / g["roll_max"]
        g["log_vol_avg"] = np.log1p(g["volume"].rolling(20).mean())

        # Targets a futuro (ventana de 20 días hábiles) para evitar fuga de datos
        horizon = 20
        g["target_vol_20d_fwd"] = g["vol_20d"].shift(-horizon)
        g["target_ret_20d_fwd"] = g["close"].shift(-horizon) / g["close"] - 1.0

        # Clase de volatilidad histórica observable (terciles calculados en el corte)
        g = g.dropna(subset=["ret_20d", "vol_20d", "vol_60d", "drawdown_60d", "log_vol_avg", "target_vol_20d_fwd"])
        rows.append(g)

    feat_df = pd.concat(rows, ignore_index=True)
    feat_df["expense_ratio"] = feat_df["expense_ratio"].fillna(0.0).astype(float)
    return feat_df


def log_run(conn, model_type, target_variable, as_of_date, metric_name, metric_value, artifacts_path):
    sql = """
        INSERT INTO ml_etf_runs (
            model_type, target_variable, as_of_date, metric_name, metric_value, artifacts_path
        )
        VALUES (%s, %s, %s, %s, %s, %s);
    """
    with conn.cursor() as cur:
        cur.execute(sql, (model_type, target_variable, as_of_date, metric_name, float(metric_value), str(artifacts_path)))
    conn.commit()


def main():
    artifacts_dir = Path("backend/artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    conn = get_connection()
    try:
        df = build_feature_table(conn)
        dates = sorted(df["trade_date"].unique())
        split_idx = int(len(dates) * 0.8)
        cutoff_date = dates[split_idx]
        as_of_date = dates[-1].date()

        train_df = df[df["trade_date"] < cutoff_date].copy()
        test_df = df[df["trade_date"] >= cutoff_date].copy()

        features = ["ret_20d", "vol_20d", "vol_60d", "drawdown_60d", "log_vol_avg", "expense_ratio"]

        # 1. Regresión: Random Forest Regressor
        reg = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
        reg.fit(train_df[features], train_df["target_vol_20d_fwd"])
        reg_pred = reg.predict(test_df[features])
        mae = mean_absolute_error(test_df["target_vol_20d_fwd"], reg_pred)
        rmse = root_mean_squared_error(test_df["target_vol_20d_fwd"], reg_pred)
        r2 = r2_score(test_df["target_vol_20d_fwd"], reg_pred)
        reg_path = artifacts_dir / "rf_regressor_vol20d.joblib"
        joblib.dump({"model": reg, "features": features}, reg_path)
        log_run(conn, "regressor", "target_vol_20d_fwd", as_of_date, "RMSE", rmse, reg_path)
        print(f"Regressor -> MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

        # 2. Clasificación: Random Forest Classifier (perfil de volatilidad observada)
        q33, q66 = np.quantile(train_df["vol_60d"], [0.33, 0.66])
        def to_risk_class(s):
            return np.where(s <= q33, "baja", np.where(s <= q66, "media", "alta"))

        y_train_cls = to_risk_class(train_df["target_vol_20d_fwd"])
        y_test_cls = to_risk_class(test_df["target_vol_20d_fwd"])

        clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
        clf.fit(train_df[features], y_train_cls)
        cls_pred = clf.predict(test_df[features])
        f1_macro = f1_score(y_test_cls, cls_pred, average="macro")
        clf_path = artifacts_dir / "rf_classifier_vol_profile.joblib"
        joblib.dump({"model": clf, "features": features, "q33": q33, "q66": q66}, clf_path)
        log_run(conn, "classifier", "vol_profile_3class", as_of_date, "F1_macro", f1_macro, clf_path)
        print(f"Classifier -> F1_macro: {f1_macro:.4f}")

        # 3. Agrupamiento: K-Means (sobre último corte por ETF)
        latest_df = df[df["trade_date"] == df["trade_date"].max()].copy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(latest_df[features])
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
        labels = kmeans.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels) if len(set(labels)) > 1 else 0.0
        km_path = artifacts_dir / "kmeans_etf_clusters.joblib"
        joblib.dump({"model": kmeans, "scaler": scaler, "features": features}, km_path)
        log_run(conn, "kmeans", "etf_similarity_clusters", as_of_date, "silhouette", sil, km_path)
        print(f"KMeans -> silhouette: {sil:.4f}, inertia: {kmeans.inertia_:.2f}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
