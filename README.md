# forecasting-lulusan-sma-smk-arima

# Dashboard Peramalan ARIMA(1,1,0) — PMB

Aplikasi web berbasis **Flask** dan **Chart.js** untuk memproyeksikan jumlah calon lulusan **SMA/MA** dan **SMK/MAK** periode **2026–2027** menggunakan model **ARIMA(1,1,0)**. Proyek ini dirancang sebagai sistem pendukung keputusan (*Decision Support System*) strategi Penerimaan Mahasiswa Baru (PMB) dengan cakupan data **38 Provinsi** dan **514 Kabupaten/Kota**.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?logo=flask)
![Chart.js](https://img.shields.io/badge/Chart.js-Visualisasi-ff6384?logo=chartdotjs)
![Model](https://img.shields.io/badge/Model-ARIMA(1,1,0)-10b981)

---

## Deskripsi Proyek

Proyek ini mengolah data longitudinal peserta didik tingkat akhir SMA/MA dan SMK/MAK (2021–2025) untuk menghasilkan peramalan jumlah calon lulusan di masa mendatang. Aplikasi menggunakan arsitektur **multi-halaman** dengan inferensi cepat berbasis model *pre-trained* (`.pkl`), tanpa memerlukan API key eksternal.

### Fitur Utama
* **Dashboard Utama (`/`):**
  * Ringkasan KPI: *Baseline* Lulusan 2025 (dengan rincian SMA/MA & SMK/MAK), Prediksi 2026 beserta persentase perubahan, dan Prediksi 2027.
  * Grafik garis interaktif proyeksi **ARIMA(1,1,0)** periode 2021–2027 dengan filter wilayah (Nasional maupun per Provinsi).
  * Proporsi Nasional SMA/MA vs SMK/MAK (*Doughnut Chart*), distribusi kategori skor *Market Potential Index* (MPI), serta perbandingan total aktual vs prediksi.
* **Data Lulusan (`/data`):**
  * Statistik deskriptif dataset (*mean*, *median*, standar deviasi, nilai tertinggi & terendah).
  * Visualisasi *Exploratory Data Analysis* (EDA).
  * Tabel lengkap data calon lulusan per provinsi dengan fitur pencarian dan *pagination*.
* **Pemodelan & Evaluasi (`/evaluasi`):**
  * Ringkasan metrik *error* model (*MAPE*, Akurasi, dan *RMSE*).
  * Penjelasan arsitektur model **ARIMA(1,1,0)** dan formula pembobotan MPI.
  * Tabel hasil evaluasi *backtesting* tahun 2025 per provinsi lengkap dengan pencarian dan *pagination*.

---

## Tampilan Aplikasi (Screenshot)

> *Simpan file tangkapan layar Anda di dalam folder `screenshots/` (misalnya `screenshots/dashboard.png`) agar gambar tampil otomatis di GitHub.*

### 1. Dashboard Utama & Proyeksi ARIMA
![Dashboard ARIMA](screenshots/dashboard.png)

### 2. Halaman Data Lulusan (Statistik, EDA & Tabel)
![Data Lulusan](screenshots/data.png)

### 3. Halaman Pemodelan & Evaluasi
![Pemodelan dan Evaluasi](screenshots/evaluasi.png)

---

## Struktur Proyek

```text
flask_arima_dashboard/
├── app.py                   # Backend Flask & endpoint API
├── models/
│   └── model_mpi_arima.pkl  # Model ARIMA & dataset hasil agregasi (pre-trained)
├── screenshots/             # Folder gambar screenshot untuk README
│   ├── dashboard.png
│   ├── data.png
│   └── evaluasi.png
├── templates/
│   ├── base.html            # Kerangka header & navigasi
│   ├── index.html           # Halaman Dashboard ARIMA
│   ├── data.html            # Halaman Statistik, EDA & Tabel Data
│   └── evaluasi.html        # Halaman Pemodelan & Evaluasi
├── requirements.txt         # Daftar dependensi Python
└── README.md
