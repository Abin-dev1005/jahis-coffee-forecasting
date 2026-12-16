from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from datetime import datetime, timedelta
import csv
import joblib

app = FastAPI(
    title="Jahis Coffee Demand Forecasting API",
    description="REST API untuk prediksi penjualan harian & ranking performa menu Jahis Coffee.",
    version="1.0.0"
)

# Aktifkan CORS agar frontend React bisa mengakses API tanpa terblokir browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ganti dengan URL frontend saat sudah production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path otomatis mengarah ke folder root proyek (jahis-coffee-forecasting/)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "jahis_forecast_model.joblib"
DATA_PATH = BASE_DIR / "data" / "jahis_history.csv"

# Load model saat server pertama kali dijalankan
if not MODEL_PATH.exists():
    raise RuntimeError(f"File model tidak ditemukan di: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_cols = artifact["features"]
model_name = artifact.get("model_name", type(model).__name__)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model_name,
        "data_available": DATA_PATH.exists()
    }


@app.get("/forecast")
def forecast_sales(
    days: int = Query(default=7, ge=1, le=30, description="Jumlah hari prediksi ke depan (1-30 hari)")
):
    if not DATA_PATH.exists():
        raise HTTPException(status_code=500, detail="File data historis tidak ditemukan.")

    history = []
    with DATA_PATH.open("r", encoding="utf-8", newline="") as data_file:
        for row in csv.DictReader(data_file):
            history.append({
                "date": datetime.strptime(row["date"], "%Y-%m-%d"),
                "menu_name": row["menu_name"],
                "category": row["category"],
                "qty_sold": float(row["qty_sold"]),
            })

    if not history:
        raise HTTPException(status_code=400, detail="Data historis kosong.")

    last_date = max(row["date"] for row in history)
    menus = []
    seen_menus = set()
    for row in history:
        menu_key = (row["menu_name"], row["category"])
        if menu_key not in seen_menus:
            seen_menus.add(menu_key)
            menus.append({"menu_name": row["menu_name"], "category": row["category"]})

    predictions = []

    # Recursive forecasting hari demi hari
    for step in range(1, days + 1):
        target_date = last_date + timedelta(days=step)
        for item in menus:
            m_name = item["menu_name"]
            m_cat = item["category"]
            m_hist = sorted(
                (row for row in history if row["menu_name"] == m_name),
                key=lambda row: row["date"],
            )

            if len(m_hist) < 7:
                raise HTTPException(
                    status_code=400,
                    detail=f"Data historis menu '{m_name}' kurang dari 7 hari."
                )

            row = {
                "day_of_week": target_date.weekday(),
                "is_weekend": int(target_date.weekday() >= 5),
                "day_of_month": target_date.day,
                "month": target_date.month,
                "lag_1": m_hist[-1]["qty_sold"],
                "lag_7": m_hist[-7]["qty_sold"],
                "rolling_mean_7": sum(
                    value["qty_sold"] for value in m_hist[-7:]
                ) / 7,
            }

            # One-hot encoding sesuai urutan kolom saat training
            for col in feature_cols:
                if col not in row:
                    row[col] = 1 if col in (f"menu_name_{m_name}", f"category_{m_cat}") else 0

            X_pred = [[row[col] for col in feature_cols]]
            pred_qty = max(1, int(round(float(model.predict(X_pred)[0]))))

            predictions.append({
                "date": target_date.strftime("%Y-%m-%d"),
                "menu_name": m_name,
                "category": m_cat,
                "predicted_qty": pred_qty
            })

            # Tambahkan hasil prediksi ke history sementara untuk fitur lag hari berikutnya
            history.append({
                "date": target_date,
                "menu_name": m_name,
                "category": m_cat,
                "qty_sold": pred_qty
            })

    # Susun ranking menu dari paling laku ke paling tidak laku
    ranking_totals = {}
    for prediction in predictions:
        key = (prediction["menu_name"], prediction["category"])
        ranking_totals[key] = ranking_totals.get(key, 0) + prediction["predicted_qty"]

    ranking = [
        {
            "menu_name": menu_name,
            "category": category,
            "total_predicted_qty": total,
        }
        for (menu_name, category), total in ranking_totals.items()
    ]
    ranking.sort(key=lambda item: item["total_predicted_qty"], reverse=True)

    return {
        "model_used": model_name,
        "forecast_horizon_days": days,
        "menu_ranking": ranking,
        "daily_forecast": predictions
    }