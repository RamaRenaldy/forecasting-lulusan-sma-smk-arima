import os
import pickle
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_mpi_arima.pkl")

with open(MODEL_PATH, "rb") as f:
    MODEL_ARTIFACT = pickle.load(f)

# ==================== ROUTE HALAMAN ====================
@app.route("/")
def index():
    return render_template("index.html", active_page="dashboard")

@app.route("/data")
def page_data():
    return render_template("data.html", active_page="data")

@app.route("/evaluasi")
def page_evaluasi():
    return render_template("evaluasi.html", active_page="evaluasi")

# ==================== ROUTE API ====================
@app.route("/api/ringkasan")
def api_ringkasan():
    meta = MODEL_ARTIFACT["metadata"]
    df_prov = MODEL_ARTIFACT["df_mpi_provinsi"]
    df_tren = MODEL_ARTIFACT["df_nasional"]

    sma_2025 = meta.get("lulusan_sma_2025", 1756056)
    smk_2025 = meta.get("lulusan_smk_2025", 1602863)
    total_2025 = sma_2025 + smk_2025
    pred_2026 = int(df_prov["Prediksi_ARIMA_2026"].sum())
    pred_2027 = int(df_prov["Prediksi_ARIMA_2027"].sum())
    selisih_2026 = pred_2026 - total_2025
    persen_2026 = round((selisih_2026 / total_2025) * 100, 2) if total_2025 > 0 else 0.0

    return jsonify({
        "total_provinsi": meta["total_provinsi"],
        "total_kabkota": meta["total_kabkota"],
        "lulusan_sma_2025": sma_2025,
        "lulusan_smk_2025": smk_2025,
        "total_aktual_2025": total_2025,
        "total_prediksi_2026": pred_2026,
        "total_prediksi_2027": pred_2027,
        "selisih_2026": selisih_2026,
        "persen_2026": persen_2026,
        "mape_nasional": meta["mape_nasional"],
        "rmse_nasional": meta["rmse_nasional"],
        "tren_nasional": df_tren.to_dict(orient="records"),
    })

@app.route("/api/provinsi")
def api_provinsi():
    df_prov = MODEL_ARTIFACT["df_mpi_provinsi"]
    kategori = request.args.get("kategori", "semua").lower()
    search = request.args.get("q", "").strip().lower()

    records = []
    for _, row in df_prov.iterrows():
        nama = str(row["Provinsi"])
        mpi = float(row["MPI_Score"])
        if mpi > 50:
            kat_slug, warna = "tinggi", "#dc2626"
        elif mpi > 25:
            kat_slug, warna = "sedang", "#f59e0b"
        else:
            kat_slug, warna = "rendah", "#10b981"

        if kategori != "semua" and kat_slug != kategori:
            continue
        if search and search not in nama.lower():
            continue

        records.append({
            "peringkat": int(row["Peringkat"]),
            "provinsi": nama,
            "warna": warna,
            "kategori_slug": kat_slug,
            "kategori_label": str(row["Kategori_Strategi_PMB"]),
            "aktual_2025": int(row["Aktual_Calon_Lulusan_2025"]),
            "pipeline_xi_2025": int(row["Pipeline_XI_2025"]),
            "prediksi_2026": int(row["Prediksi_ARIMA_2026"]),
            "prediksi_2027": int(row["Prediksi_ARIMA_2027"]),
            "growth_rate": float(row["Growth_Rate_%"]),
            "mpi_score": mpi,
        })
    return jsonify(records)

@app.route("/api/tren")
def api_tren():
    provinsi = request.args.get("provinsi", "NASIONAL").strip()
    df_mpi_prov = MODEL_ARTIFACT["df_mpi_provinsi"]

    if provinsi.upper() == "NASIONAL" or not provinsi:
        df_tren = MODEL_ARTIFACT["df_nasional"].sort_values("Periode")
        pred_2026 = int(df_mpi_prov["Prediksi_ARIMA_2026"].sum())
        pred_2027 = int(df_mpi_prov["Prediksi_ARIMA_2027"].sum())
        label = "Nasional (Semua Provinsi)"
    else:
        df_prov_hist = MODEL_ARTIFACT["df_prov_tahunan"]
        df_tren = df_prov_hist[df_prov_hist["Provinsi"].str.upper() == provinsi.upper()].sort_values("Periode")
        row_mpi = df_mpi_prov[df_mpi_prov["Provinsi"].str.upper() == provinsi.upper()]
        pred_2026 = int(row_mpi["Prediksi_ARIMA_2026"].values[0]) if len(row_mpi) else 0
        pred_2027 = int(row_mpi["Prediksi_ARIMA_2027"].values[0]) if len(row_mpi) else 0
        label = provinsi

    return jsonify({
        "wilayah": label,
        "tahun": df_tren["Periode"].astype(int).tolist(),
        "aktual": df_tren["Calon_Lulusan_Jumlah"].astype(int).tolist(),
        "prediksi_2026": pred_2026,
        "prediksi_2027": pred_2027
    })

@app.route("/api/evaluasi")
def api_evaluasi():
    df_eval = MODEL_ARTIFACT["df_eval"]
    return jsonify(df_eval.sort_values("APE_%", ascending=True).to_dict(orient="records"))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)