import os
import pickle
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings('ignore')

def train_and_export(file_sma, file_smk, output_pkl='models/model_mpi_arima.pkl'):
    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)

    # Membaca kedua dataset SMA/MA & SMK/MAK
    df_sma = pd.read_excel(file_sma, header=2)
    df_smk = pd.read_excel(file_smk, header=2)

    df_sma['Jenjang'] = 'SMA/MA'
    df_smk['Jenjang'] = 'SMK/MAK'

    if 'Tingkat XIII - Jumlah' not in df_sma.columns:
        df_sma['Tingkat XIII - Jumlah'] = 0
    if 'Tingkat XIII - %' not in df_sma.columns:
        df_sma['Tingkat XIII - %'] = 0.0

    # Penggabungan (Concat)
    df_raw = pd.concat([df_sma, df_smk], ignore_index=True)

    # Cleaning
    df_clean = df_raw[
        (df_raw['Status Sekolah'] == 'Negeri dan Swasta') &
        (df_raw['Provinsi'] != 'SEKOLAH INDONESIA LUAR NEGERI')
    ].copy()

    num_cols = [
        'Periode', 'Tingkat X - Jumlah', 'Tingkat XI - Jumlah',
        'Tingkat XII - Jumlah', 'Tingkat XIII - Jumlah', 'Jumlah'
    ]
    for col in num_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)

    df_clean = df_clean[df_clean['Periode'] > 0].copy()
    df_clean['Periode'] = df_clean['Periode'].astype(int)
    df_clean['Calon_Lulusan_Jumlah'] = df_clean['Tingkat XII - Jumlah'] + df_clean['Tingkat XIII - Jumlah']

    # Agregasi Nasional & Provinsi
    df_nasional = df_clean.groupby('Periode', as_index=False)[[
        'Tingkat X - Jumlah', 'Tingkat XI - Jumlah', 'Tingkat XII - Jumlah',
        'Tingkat XIII - Jumlah', 'Calon_Lulusan_Jumlah', 'Jumlah'
    ]].sum()

    df_prov = df_clean.groupby(['Provinsi', 'Periode'], as_index=False).agg({
        'Tingkat X - Jumlah': 'sum',
        'Tingkat XI - Jumlah': 'sum',
        'Tingkat XII - Jumlah': 'sum',
        'Tingkat XIII - Jumlah': 'sum',
        'Calon_Lulusan_Jumlah': 'sum',
        'Jumlah': 'sum'
    }).sort_values(['Provinsi', 'Periode'])

    df_kab = df_clean.groupby(['Provinsi', 'Kota/Kab', 'Periode'], as_index=False).agg({
        'Tingkat X - Jumlah': 'sum',
        'Tingkat XI - Jumlah': 'sum',
        'Tingkat XII - Jumlah': 'sum',
        'Tingkat XIII - Jumlah': 'sum',
        'Calon_Lulusan_Jumlah': 'sum',
        'Jumlah': 'sum'
    }).sort_values(['Provinsi', 'Kota/Kab', 'Periode'])

    # Backtesting 2025 pada level provinsi
    eval_records = []
    for prov, grp in df_prov.groupby('Provinsi'):
        grp = grp.sort_values('Periode')
        train_ts = grp[grp['Periode'] <= 2024]['Calon_Lulusan_Jumlah'].values
        actual_2025 = grp[grp['Periode'] == 2025]['Calon_Lulusan_Jumlah'].values[0]
        try:
            pred_bt_2025 = float(ARIMA(train_ts, order=(1, 1, 0)).fit().forecast(steps=1)[0])
        except Exception:
            pred_bt_2025 = float(train_ts[-1] + (train_ts[-1] - train_ts[0]) / max(len(train_ts) - 1, 1))
        ape = abs(actual_2025 - pred_bt_2025) / actual_2025 * 100 if actual_2025 > 0 else 0.0
        eval_records.append({
            'Provinsi': prov,
            'Aktual_2025': int(actual_2025),
            'Prediksi_Backtest_2025': round(pred_bt_2025),
            'APE_%': round(ape, 2)
        })
    df_eval = pd.DataFrame(eval_records)
    mape_nasional = float(mean_absolute_percentage_error(df_eval['Aktual_2025'], df_eval['Prediksi_Backtest_2025']) * 100)
    rmse_nasional = float(np.sqrt(mean_squared_error(df_eval['Aktual_2025'], df_eval['Prediksi_Backtest_2025'])))

    # Fungsi training ARIMA & MPI
    def fit_mpi(df_grouped, group_cols):
        hasil = []
        models_dict = {}
        for keys, grp in df_grouped.groupby(group_cols):
            grp = grp.sort_values('Periode')
            ts_lulusan = grp['Calon_Lulusan_Jumlah'].values
            key_name = keys if isinstance(keys, str) else " | ".join(keys)

            try:
                model = ARIMA(ts_lulusan, order=(1, 1, 0)).fit()
                fc = model.forecast(steps=2)
                pred_2026, pred_2027 = float(fc[0]), float(fc[1])
                aic_val = float(model.aic)
                models_dict[key_name] = {'type': 'arima', 'params': model.params, 'last_val': float(ts_lulusan[-1])}
            except Exception:
                slope = (ts_lulusan[-1] - ts_lulusan[0]) / max(len(ts_lulusan) - 1, 1)
                pred_2026 = float(ts_lulusan[-1] + slope)
                pred_2027 = float(ts_lulusan[-1] + 2 * slope)
                aic_val = np.nan
                models_dict[key_name] = {'type': 'linear_fallback', 'slope': float(slope), 'last_val': float(ts_lulusan[-1])}

            aktual_2025 = float(ts_lulusan[-1])
            pipeline_xi_2025 = float(grp['Tingkat XI - Jumlah'].iloc[-1])
            growth_rate = ((pred_2026 - aktual_2025) / aktual_2025) * 100 if aktual_2025 > 0 else 0.0

            row_dict = dict(zip(group_cols, keys)) if isinstance(keys, tuple) else {group_cols[0]: keys}
            row_dict.update({
                'Aktual_Calon_Lulusan_2025': int(aktual_2025),
                'Pipeline_XI_2025': int(pipeline_xi_2025),
                'Prediksi_ARIMA_2026': round(pred_2026),
                'Prediksi_ARIMA_2027': round(pred_2027),
                'Growth_Rate_%': round(growth_rate, 2),
                'AIC_Model': round(aic_val, 2) if not np.isnan(aic_val) else None
            })
            hasil.append(row_dict)

        df_res = pd.DataFrame(hasil)
        scaler = MinMaxScaler()
        fitur = ['Prediksi_ARIMA_2026', 'Growth_Rate_%', 'Pipeline_XI_2025']
        df_res[['Norm_Volume', 'Norm_Growth', 'Norm_Pipeline']] = scaler.fit_transform(df_res[fitur])
        df_res['MPI_Score'] = (
            0.50 * df_res['Norm_Volume'] +
            0.30 * df_res['Norm_Growth'] +
            0.20 * df_res['Norm_Pipeline']
        ) * 100
        df_res['MPI_Score'] = df_res['MPI_Score'].round(2)
        df_res['Kategori_Strategi_PMB'] = pd.cut(
            df_res['MPI_Score'],
            bins=[-1, 25, 50, 100],
            labels=[
                'Potensi Rendah (Promosi Digital & Beasiswa Daring)',
                'Potensi Sedang (Kunjungan Terjadwal & Expo Pendidikan)',
                'Potensi Tinggi (Prioritas Utama & Kemitraan Intensif)'
            ]
        ).astype(str)
        df_res = df_res.sort_values(by='MPI_Score', ascending=False).reset_index(drop=True)
        df_res.insert(0, 'Peringkat', df_res.index + 1)
        return df_res, models_dict, scaler

    df_mpi_prov, prov_models, scaler_prov = fit_mpi(df_prov, ['Provinsi'])
    df_mpi_kab, kab_models, scaler_kab = fit_mpi(df_kab, ['Provinsi', 'Kota/Kab'])

    # Bundling seluruh artefak model ke dalam satu file Pickle
    artifact = {
        'metadata': {
            'order': (1, 1, 0),
            'mape_nasional': round(mape_nasional, 2),
            'rmse_nasional': round(rmse_nasional, 2),
            'total_provinsi': int(len(df_mpi_prov)),
            'total_kabkota': int(len(df_mpi_kab)),
            'bobot_mpi': {'volume': 0.50, 'growth': 0.30, 'pipeline_xi': 0.20}
        },
        'scaler_prov': scaler_prov,
        'scaler_kab': scaler_kab,
        'models_prov': prov_models,
        'df_mpi_provinsi': df_mpi_prov,
        'df_mpi_kabupaten': df_mpi_kab,
        'df_eval': df_eval,
        'df_nasional': df_nasional,
        'df_prov_tahunan': df_prov,
    }

    with open(output_pkl, 'wb') as f:
        pickle.dump(artifact, f)

    print(f"Model berhasil dilatih dan disimpan ke: {output_pkl}")
    print(f"MAPE: {mape_nasional:.2f}% | RMSE: {rmse_nasional:,.2f}")
    return artifact

if __name__ == '__main__':
    train_and_export(
        file_sma='Dataset - jumlah-peserta-didik-menurut-tingkat-2025-semua-wilayah-sma-ma-sederajat-3 - kabupaten - ASC.xlsx',
        file_smk='Dataset - jumlah-peserta-didik-menurut-tingkat-2025-semua-wilayah-smk-mak-sederajat-4 - kabupaten - ASC.xlsx',
        output_pkl='models/model_mpi_arima.pkl'
    )
