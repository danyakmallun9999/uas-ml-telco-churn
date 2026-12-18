# Proyek UAS Machine Learning: Prediksi Customer Churn Telekomunikasi

## Tahap 1: Masalah & Domain
- **Domain Industri:** Telekomunikasi (layanan internet & telepon berlangganan).
- **Masalah Nyata:** Pelanggan yang berhenti berlangganan (*churn*) menurunkan pendapatan berulang perusahaan, sementara biaya mencari pelanggan baru jauh lebih mahal daripada mempertahankan pelanggan lama.
- **Tujuan Model:** Memprediksi probabilitas seorang pelanggan akan berhenti berlangganan (`Churn = Yes`) berdasarkan profil demografi, layanan yang dipakai, jenis kontrak, dan tagihan.
- **Jenis Masalah ML:** Klasifikasi Biner (*Supervised Learning*).
- **Dataset Asli:** IBM Telco Customer Churn (`data/raw/telco_customer_churn.csv`), 7.043 baris dan 21 kolom (26,54% Churn, 73,46% Bertahan).

## Struktur Folder
- `data/raw/` : Data mentah asli (jangan diubah-ubah).
- `data/processed/` : Data hasil pembersihan & split latih/uji.
- `notebooks/` : Jupyter Notebook eksperimen (EDA, preprocessing, modeling, evaluasi).
- `src/` : Skrip Python modular (pipeline preprocessing & training).
- `models/` : Model terlatih yang disimpan (`.joblib`).
- `app/` : Aplikasi prototipe untuk orang awam (Streamlit/Gradio).
- `reports/figures/` : Grafik hasil eksperimen dan draf laporan akhir.
