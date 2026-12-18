# Laporan Akhir Proyek UAS Machine Learning
## Prediksi Risiko Pelanggan Berhenti Berlangganan (*Customer Churn*) pada Layanan Telekomunikasi

- **Prototipe Web Live:** [https://uas-ml.danyakmallun.dev](https://uas-ml.danyakmallun.dev)
- **Repositori Proyek:** `danyakmallun9999/uas-ml-telco-churn`
- **Dataset:** IBM Telco Customer Churn (7.043 pelanggan, 21 kolom)
- **Model Terpilih:** Gradient Boosting Classifier (150 pohon keputusan, *threshold* optimal `0,33`)

---

## Ringkasan Eksekutif

Proyek ini membangun sistem Machine Learning *end-to-end* untuk memprediksi risiko pelanggan telekomunikasi berhenti berlangganan (*churn*). Dengan memanfaatkan dataset asli **IBM Telco Customer Churn** (7.043 data, tingkat *churn* 26,54%), penelitian ini merancang alur *preprocessing* bebas *data leakage*, membandingkan 4 model klasifikasi lewat **5-Fold Stratified Cross-Validation**, mengoptimalkan ambang batas keputusan (*threshold*) pada data latih, serta membungkus model terbaik menjadi aplikasi web Next.js yang dapat langsung digunakan tim operasional di [uas-ml.danyakmallun.dev](https://uas-ml.danyakmallun.dev).

Hasil pengujian akhir pada **1.409 pelanggan data uji** (*test set*) menunjukkan **Gradient Boosting** unggul dengan **ROC-AUC 0,846** dan **PR-AUC 0,658**. Dengan menurunkan *threshold* keputusan dari `0,50` ke `0,33` berdasarkan validasi silang data latih, **Recall kelas *churn* meningkat dari 53,2% menjadi 72,2%** (berhasil mendeteksi **270 dari 374** pelanggan yang benar-benar berhenti langganan) dengan **F1-Score 0,625** dan **Accuracy 77,0%**.

---

## 1. Latar Belakang Masalah & Tujuan

### 1.1 Masalah Bisnis
Pada industri telekomunikasi berbasis langganan (internet dan telepon), kehilangan pelanggan lama (*customer churn*) langsung memotong pendapatan berulang (*recurring revenue*). Biaya mengakuisisi pelanggan baru umumnya jauh lebih tinggi dibanding biaya mempertahankan pelanggan yang sudah ada. Tanpa sistem deteksi dini, tim retensi biasanya baru bertindak setelah pelanggan mengajukan pemutusan layanan.

### 1.2 Perumusan Masalah Machine Learning
- **Jenis Tugas:** Klasifikasi biner (*Supervised Learning*).
- **Target (`Churn`):** `1` (*Yes* = pelanggan berhenti langganan) vs `0` (*No* = pelanggan bertahan).
- **Keluaran Operasional:** Skor probabilitas *churn* (`0%–100%`), label risiko (*Rendah / Sedang / Tinggi*), faktor pemicu utama, dan saran tindakan retensi bagi pengguna non-teknis.

---

## 2. Dataset & Eksplorasi Data (EDA)

Dataset mentah disimpan utuh di `data/raw/telco_customer_churn.csv` dan dieksplorasi pada notebook `notebooks/01_eda_preprocessing.ipynb`.

### 2.1 Ringkasan Data & Kualitas Data
- **Dimensi awal:** 7.043 baris, 21 kolom (`customerID` dibuang karena hanya pengenal unik, menyisakan **19 fitur** + **1 target**).
- **Komposisi fitur:** 3 fitur numerik (`tenure`, `MonthlyCharges`, `TotalCharges`) dan 16 fitur kategorik (demografi, layanan telepon/internet, kontrak, metode pembayaran).
- **Ketidakseimbangan kelas (*Imbalanced*):** 5.174 pelanggan bertahan (**73,46%**) vs 1.869 pelanggan cabut (**26,54%**). Karena rasio ini timpang, metrik *Accuracy* saja tidak cukup (model yang asal menebak semua pelanggan bertahan tetap mendapat akurasi 73,5% namun gagal total mendeteksi *churn*).
- **Kebersihan data:** 0 baris duplikat; ditemukan **11 baris** pada kolom `TotalCharges` berisi spasi kosong (terbaca sebagai teks). Seluruh 11 baris tersebut adalah pelanggan baru dengan `tenure = 0` bulan.

![Distribusi Target Churn](figures/eda_target_distribution.png)

### 2.2 Temuan Utama EDA
1. **Lama langganan (`tenure`) sangat menentukan:** Pelanggan yang cabut jauh lebih baru (median **10 bulan**) dibanding yang bertahan (median **38 bulan**).
2. **Tagihan bulanan (`MonthlyCharges`) lebih tinggi pada kelompok *churn*:** Median tagihan pelanggan cabut **$79,65** vs **$64,43** pada pelanggan bertahan.
3. **Jenis kontrak dan internet menjadi pemisah paling kontras:**
   - Kontrak bulanan (*Month-to-month*): **42,71%** *churn*
   - Internet *Fiber optic*: **41,89%** *churn*
   - Internet *DSL*: **18,96%** *churn*
   - Kontrak 1 tahun: **11,27%** *churn*
   - Tanpa layanan internet: **7,40%** *churn*
   - Kontrak 2 tahun: **2,83%** *churn*

![Churn Berdasarkan Kontrak dan Internet](figures/eda_churn_by_contract_internet.png)

![Distribusi Fitur Numerik](figures/eda_numeric_distributions.png)

---

## 3. Metodologi & Preprocessing Bebas *Data Leakage*

### 3.1 Pemisahan Data (*Train/Test Split*)
Sebelum menghitung statistik apa pun (median, rata-rata, standar deviasi, maupun *encoding*), dataset dibagi secara **Stratified 80/20** (`random_state=42`):
- **Data Latih (`data/processed/train.csv`):** 5.634 baris (4.139 bertahan, 1.495 cabut — **26,54%** *churn*).
- **Data Uji (`data/processed/test.csv`):** 1.409 baris (1.035 bertahan, 374 cabut — **26,54%** *churn*).

Data uji disegel selama proses seleksi model dan pencarian *threshold* untuk mencegah *data leakage* (kebocoran informasi ujian ke proses latihan).

### 3.2 Pipeline Preprocessing (`ColumnTransformer`)
Seluruh transformasi dibungkus di dalam `sklearn.pipeline.Pipeline` pada `src/train.py` sehingga `fit()` hanya dijalankan pada masing-masing fold latih:
- **Fitur Numerik (3 kolom):** `SimpleImputer(strategy="median")` untuk menangani nilai kosong `TotalCharges`, dilanjutkan `StandardScaler()`.
- **Fitur Kategorik (16 kolom):** `SimpleImputer(strategy="most_frequent")`, dilanjutkan `OneHotEncoder(handle_unknown="ignore")`, menghasilkan total **46 fitur numerik** bersih tanpa `NaN`.

### 3.3 Strategi Pemodelan & Penentuan *Threshold*
1. **Baseline & Kandidat Model:** Dimulai dari model linear sederhana (**Logistic Regression Baseline**), lalu dibandingkan dengan **Logistic Regression (Balanced)**, **Random Forest (Balanced)**, dan **Gradient Boosting** (`n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.8`).
2. **Validasi Silang:** Menggunakan **5-Fold Stratified Cross-Validation** pada `train.csv` dengan metrik utama **ROC-AUC** dan **PR-AUC**, serta **F1-Score**, **Recall**, dan **Precision**.
3. **Tuning *Threshold*:** Karena data tidak seimbang, batas probabilitas optimal dicari dari prediksi *out-of-fold* CV pada `train.csv` (rentang `0,20`–`0,70`) untuk memaksimalkan F1-Score, menghasilkan *threshold* optimal **`0,33`** (OOF F1 = **0,6418**).

---

## 4. Hasil Eksperimen & Evaluasi Model

Seluruh eksperimen didokumentasikan dan dieksekusi penuh di `notebooks/02_modeling_evaluation.ipynb` serta `src/train.py`.

### 4.1 Perbandingan Model pada 5-Fold Cross-Validation (`train.csv`)

| Model | CV ROC-AUC | Std ROC-AUC | CV PR-AUC | CV F1 | CV Recall | CV Precision | CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Terpilih)** | **0,850** | 0,012 | **0,670** | 0,590 | 0,529 | **0,668** | **0,805** |
| Random Forest (Balanced) | 0,847 | 0,009 | 0,659 | **0,633** | 0,776 | 0,535 | 0,761 |
| Logistic Regression (Baseline) | 0,846 | 0,013 | 0,661 | 0,593 | 0,543 | 0,655 | 0,803 |
| Logistic Regression (Balanced) | 0,846 | 0,012 | 0,660 | 0,629 | **0,801** | 0,517 | 0,749 |

![Perbandingan Model CV](figures/model_comparison_cv.png)

### 4.2 Evaluasi Akhir pada Data Uji (`test.csv`, 1.409 Pelanggan)

Perbandingan seluruh model pada *test set* (pada *threshold* default `0,50`):

| Model | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **0,846** | **0,658** | 0,594 | 0,532 | **0,672** | **0,807** |
| Random Forest (Balanced) | 0,843 | 0,654 | **0,629** | 0,781 | 0,527 | 0,756 |
| Logistic Regression (Baseline) | 0,842 | 0,634 | 0,604 | 0,559 | 0,657 | 0,806 |
| Logistic Regression (Balanced) | 0,841 | 0,632 | 0,613 | **0,783** | 0,503 | 0,737 |

Dampak penyesuaian *threshold* pada model terbaik (**Gradient Boosting**) di *test set*:

| Skenario Threshold | ROC-AUC | PR-AUC | F1-Score | Recall (Cabut) | Precision (Cabut) | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (`0,50`) | 0,846 | 0,658 | 0,594 | 53,2% (199/374) | 67,2% | 80,7% |
| **Optimal CV (`0,33`)** | **0,846** | **0,658** | **0,625** | **72,2% (270/374)** | **55,1%** | **77,0%** |

![Kurva ROC dan PR pada Test Set](figures/test_roc_pr_curves.png)

### 4.3 Analisis Confusion Matrix & Fitur Paling Berpengaruh
Pada *test set* (1.409 pelanggan) dengan *threshold* `0,33`:
- **True Positive (TP) = 270:** Pelanggan yang benar-benar cabut dan berhasil terdeteksi dini.
- **False Negative (FN) = 104:** Pelanggan yang cabut tetapi lolos dari deteksi.
- **True Negative (TN) = 815:** Pelanggan bertahan yang diprediksi aman.
- **False Positive (FP) = 220:** Pelanggan bertahan yang ikut masuk daftar pantau/promo retensi.

Lima fitur dengan kontribusi terbesar pada Gradient Boosting (konsisten dengan temuan EDA):
1. `Contract_Month-to-month`: **35,7%**
2. `tenure`: **14,8%**
3. `MonthlyCharges`: **8,6%**
4. `InternetService_Fiber optic`: **8,4%**
5. `TotalCharges`: **8,0%**

![Confusion Matrix dan Feature Importance](figures/best_model_confusion_and_importance.png)

---

## 5. Implementasi Prototipe Aplikasi Web

Untuk menjembatani hasil eksperimen agar bisa dipakai langsung oleh pengguna awam (tim CS/retensi), model terbaik dibungkus menjadi aplikasi web **Next.js (TypeScript)** dan dideploy ke **Vercel** pada domain kustom [https://uas-ml.danyakmallun.dev](https://uas-ml.danyakmallun.dev).

- **Ekspor Model Tanpa Server Python Terpisah:** Skrip `src/export_model.py` mengekspor seluruh parameter preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) dan 150 pohon keputusan Gradient Boosting ke file ringan `app/src/lib/churn_model.json` (**72 KB**).
- **Verifikasi Paritas Numerik:** Mesin inferensi TypeScript (`app/src/lib/predict.ts`) menggunakan perbandingan `Math.fround()` (setara `float32` scikit-learn). Pengujian ulang terhadap seluruh **1.409 baris `test.csv`** menghasilkan selisih maksimum probabilitas sebesar **0,00000000** terhadap `models/best_churn_model.joblib`.
- **Uji Endpoint Live (`POST /api/predict`):**
  - Skenario pelanggan baru berisiko (3 bulan, kontrak bulanan, Fiber optic, tanpa proteksi, tagihan $94,50) menghasilkan skor **77,1% (Risiko Tinggi)**.
  - Skenario pelanggan setia (54 bulan, kontrak 2 tahun, DSL, lengkap proteksi, pembayaran otomatis) menghasilkan skor **2,2% (Risiko Rendah)**.

---

## 6. Limitasi & Pengembangan Lanjutan

1. **Cakupan Data Historis:** Dataset publik IBM Telco merupakan *snapshot* satu waktu dan belum memuat log keluhan pelanggan, frekuensi gangguan jaringan, atau histori perubahan paket.
2. **Konteks Mata Uang & Pasar:** Nilai tagihan masih dalam USD mengikuti dataset asli; untuk penerapan di operator lokal Indonesia diperlukan kalibrasi ulang dengan data lokal.
3. **Penjelasan Per-Pelanggan:** Panel faktor pemicu di aplikasi web saat ini memadukan skor model dengan aturan berbasis temuan EDA & *feature importance* global. Pada iterasi berikutnya dapat ditingkatkan menjadi kontribusi lokal berbasis **TreeSHAP** per baris.
4. **Monitoring *Data Drift*:** Perubahan harga paket atau promo kompetitor dapat menggeser distribusi fitur; model perlu dilatih ulang secara berkala (misalnya per kuartal).

---

## 7. Kesimpulan & Rekomendasi Bisnis

- Proyek berhasil membangun sistem prediksi *customer churn* secara menyeluruh dari data mentah hingga aplikasi web live ([uas-ml.danyakmallun.dev](https://uas-ml.danyakmallun.dev)) dengan performa uji **ROC-AUC 0,846**, **F1-Score 0,625**, dan **Recall 72,2%** pada *threshold* `0,33`.
- **Rekomendasi Retensi:** Fokuskan anggaran retensi pada pelanggan **kontrak bulanan**, **lama langganan < 12 bulan**, dan pengguna **Fiber optic tanpa Online Security / Tech Support** melalui insentif migrasi kontrak tahunan serta bonus layanan proteksi.
