# Proyek UAS Machine Learning: Prediksi Customer Churn Telekomunikasi

Proyek Machine Learning *end-to-end* untuk memprediksi risiko pelanggan telekomunikasi berhenti berlangganan (*customer churn*) menggunakan dataset asli **IBM Telco Customer Churn** (7.043 pelanggan, 21 kolom).

- **Aplikasi Web Live:** [https://uas-ml.danyakmallun.dev](https://uas-ml.danyakmallun.dev)
- **Laporan Akhir:** [`reports/laporan_akhir_uas_ml.md`](reports/laporan_akhir_uas_ml.md)
- **Cheat Sheet Tanya-Jawab Dosen:** [`reports/cheat_sheet_qa_dosen.md`](reports/cheat_sheet_qa_dosen.md)

## Ringkasan Hasil Eksperimen (Terverifikasi)
- **Model Terpilih:** Gradient Boosting Classifier (150 pohon, `max_depth=3`, `learning_rate=0.05`)
- **Evaluasi 5-Fold CV (`train.csv`, 5.634 baris):** ROC-AUC `0,850` (±0,012) | PR-AUC `0,670`
- **Evaluasi Test Set (`test.csv`, 1.409 baris, threshold optimal `0,33`):**
  - ROC-AUC: **`0,846`** | PR-AUC: **`0,658`**
  - F1-Score: **`0,625`** | Recall (Cabut): **`72,2%`** (270/374 tertangkap) | Precision: **`55,1%`** | Accuracy: **`77,0%`**
- **Paritas Inferensi Next.js vs scikit-learn:** selisih maksimum probabilitas `0,00000000` pada seluruh 1.409 data uji.

## Struktur Folder
- `data/raw/` : Data mentah asli (`telco_customer_churn.csv`, tidak dimodifikasi).
- `data/processed/` : Hasil split 80/20 berstrata (`train.csv` & `test.csv`).
- `notebooks/` :
  - `01_eda_preprocessing.ipynb` : EDA, cek kualitas data, dan pipeline preprocessing bebas *data leakage*.
  - `02_modeling_evaluation.ipynb` : Perbandingan 4 model (5-Fold CV), *threshold tuning*, evaluasi test set, dan *feature importance*.
- `src/` :
  - `train.py` : Skrip training, evaluasi, penyimpanan model, dan pembuatan grafik.
  - `export_model.py` : Ekspor model terlatih ke `app/src/lib/churn_model.json` (72 KB) + verifikasi numerik.
- `models/` : Model terlatih (`best_churn_model.joblib`) dan ringkasan metrik (`model_metadata.json`).
- `app/` : Aplikasi web prototipe **Next.js (TypeScript)** yang dideploy ke Vercel di `uas-ml.danyakmallun.dev`.
- `reports/` : Laporan akhir (`laporan_akhir_uas_ml.md`), cheat sheet QA (`cheat_sheet_qa_dosen.md`), dan 6 grafik di `reports/figures/`.

## Cara Menjalankan Ulang
```bash
# 1. Latih ulang model & hasilkan grafik evaluasi
.venv/bin/python src/train.py

# 2. Ekspor ulang model ke JSON & verifikasi paritas terhadap scikit-learn
.venv/bin/python src/export_model.py

# 3. Jalankan aplikasi Next.js lokal
cd app && npm install && npm run dev
```
