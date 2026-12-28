# WebGIS MPI - ARIMA PMB (Deployment Pickle)

## Alur Kerja
1. `train_and_save.py` melatih model ARIMA(1,1,0) & menghitung Market Potential Index (MPI) gabungan SMA/MA + SMK/MAK, lalu menyimpan seluruh artefak ke **`models/model_mpi_arima.pkl`**.
2. `app.py` (Flask) memuat file `models/model_mpi_arima.pkl` saat server menyala untuk melayani API & dashboard WebGIS tanpa perlu membaca ulang file Excel mentah.

## Cara Menjalankan
```bash
pip install -r requirements.txt
# (Opsional jika ingin melatih ulang model dari Excel mentah)
# python train_and_save.py
python app.py
```
Akses di browser: `http://127.0.0.1:5000`
