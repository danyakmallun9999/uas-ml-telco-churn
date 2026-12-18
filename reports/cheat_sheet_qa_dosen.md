# Cheat Sheet Siap Tanya-Jawab (QA) Dosen — UAS Machine Learning

Gunakan panduan ini sebelum presentasi/sidang UAS. Semua angka di bawah berasal langsung dari hasil eksperimen terverifikasi di proyek ini.

---

## Skenario Demo Cepat 2 Menit (`https://uas-ml.danyakmallun.dev`)
1. Buka **[https://uas-ml.danyakmallun.dev](https://uas-ml.danyakmallun.dev)**.
2. Klik tombol **"Pelanggan baru rawan cabut"** -> tunjukkan skor langsung keluar **77,1% (Risiko Tinggi)** beserta 4 faktor pemicu dan saran retensi.
3. Ubah **Jenis kontrak** dari *Bulanan* menjadi *2 Tahun* lalu klik **Hitung risiko churn** -> tunjukkan penurunan risiko secara instan (membuktikan kontrak adalah fitur paling dominan: 35,7%).
4. Klik **"Pelanggan setia kontrak 2 tahun"** -> skor turun ke **2,2% (Risiko Rendah)**.
5. Gulir ke bawah untuk menunjukkan **transparansi metrik data uji** (ROC-AUC 0,846; Recall 72,2%; F1 0,625) dan grafik *feature importance*.

---

## 10 Pertanyaan yang Paling Sering Ditanyakan Dosen + Jawaban Lugas

### 1. Kenapa memilih kasus Customer Churn dan bukan dataset standar seperti Iris atau Titanic?
> Karena *Customer Churn* adalah masalah bisnis nyata di industri telekomunikasi dengan tantangan ML yang lengkap: datanya campuran numerik dan kategorik (19 fitur), ada *missing value* tersembunyi di `TotalCharges`, dan targetnya tidak seimbang (26,54% *churn*). Selain itu, hasil modelnya langsung bisa dibungkus menjadi alat bantu kerja tim retensi.

### 2. Kenapa tidak pakai Accuracy saja sebagai patokan utama?
> Karena datanya *imbalanced* (73,5% bertahan, 26,5% cabut). Model "malas" yang menebak semua pelanggan pasti bertahan pun tetap dapat akurasi 73,5%, padahal gagal 100% mendeteksi pelanggan yang mau cabut. Makanya kita pakai **ROC-AUC** dan **PR-AUC** untuk menilai daya pisah model, serta **Recall** dan **F1-Score** pada kelas *churn*.

### 3. Bagaimana memastikan proyek ini bebas *data leakage*?
> Ada tiga lapis pengaman:
> 1. Data dibagi duluan **80/20 berstrata** (`train.csv` 5.634 baris, `test.csv` 1.409 baris) sebelum menghitung median, rata-rata, atau *encoding*.
> 2. Semua preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) dibungkus di dalam `sklearn.pipeline.Pipeline` sehingga `fit()` hanya terjadi pada data latih di tiap fold CV.
> 3. *Threshold* `0,33` juga dicari dari prediksi *out-of-fold* CV pada data latih, bukan diintip dari `test.csv`.

### 4. Di EDA ada 11 nilai kosong di `TotalCharges`. Kenapa tidak dihapus saja barisnya?
> Setelah dicek, 11 baris itu bukan data rusak acak, melainkan pelanggan yang baru bergabung (`tenure = 0` bulan). Daripada membuang data valid dan membuat kode rapuh saat dipakai di produksi, kita tangani otomatis lewat `SimpleImputer(strategy="median")` di dalam pipeline.

### 5. Kenapa memilih Gradient Boosting padahal Logistic Regression selisih ROC-AUC-nya tipis?
> Di 5-Fold CV maupun Test Set, Gradient Boosting konsisten tertinggi di **ROC-AUC (0,850 CV / 0,846 Test)** dan paling unggul di **PR-AUC (0,670 CV / 0,658 Test)**, yang penting untuk kelas minoritas. Gradient Boosting juga mampu menangkap interaksi non-linear (misalnya gabungan kontrak bulanan + Fiber optic + tanpa Tech Support) yang tidak langsung tertangkap model linear.

### 6. Kenapa *threshold* diturunkan dari `0,50` ke `0,33`?
> Di *threshold* `0,50`, Gradient Boosting hanya menangkap **53,2%** pelanggan yang benar-benar cabut (banyak yang lolos). Untuk bisnis telco, kehilangan pelanggan (*False Negative*) jauh lebih mahal daripada memberi promo retensi ke pelanggan yang sebenarnya aman (*False Positive*). Dengan *threshold* `0,33`, Recall naik ke **72,2%** (270 dari 374 pelanggan cabut tertangkap) dan F1-Score naik dari **0,594** ke **0,625**.

### 7. Jelaskan angka Confusion Matrix pada data uji!
> Dari 1.409 pelanggan di `test.csv` (374 cabut, 1.035 bertahan) pada *threshold* `0,33`:
> - **270 TP:** Benar terdeteksi mau cabut.
> - **104 FN:** Lolos dari deteksi (masih jadi ruang perbaikan).
> - **815 TN:** Benar diprediksi bertahan.
> - **220 FP:** Pelanggan aman yang ikut ditandai berisiko (trade-off wajar demi menaikkan Recall).

### 8. Model dilatih pakai Python scikit-learn, kok bisa jalan di Next.js/Vercel tanpa backend Python?
> Kita mengekspor seluruh parameter preprocessing dan 150 pohon keputusan Gradient Boosting ke file JSON ringan (`churn_model.json`, 72 KB) lewat `src/export_model.py`, lalu menjalankannya langsung di Next.js API Route (`/api/predict`) dengan presisi `float32` (`Math.fround`). Hasilnya diverifikasi ulang di 1.409 data uji dan selisih probabilitasnya terhadap scikit-learn adalah **0,00000000** (identik).

### 9. Apa fitur paling berpengaruh dan apakah masuk akal secara bisnis?
> Sangat masuk akal: **Kontrak Bulanan (35,7%)**, **Lama Langganan/tenure (14,8%)**, **Tagihan Bulanan (8,6%)**, **Internet Fiber Optic (8,4%)**, dan **Total Tagihan (8,0%)**. Pelanggan baru dengan tagihan tinggi tanpa ikatan kontrak tahunan dan tanpa layanan proteksi/dukungan teknis memang paling mudah berpindah ke kompetitor.

### 10. Apa kelemahan/limitasi model ini kalau mau dipakai beneran di perusahaan?
> Dataset ini hanya *snapshot* satu waktu tanpa data keluhan CS atau gangguan jaringan, harganya masih dalam USD, penjelasan faktor per-pelanggan di UI masih berbasis aturan EDA (bisa ditingkatkan ke TreeSHAP), dan di produksi butuh pemantauan *data drift* serta pelatihan ulang berkala.
