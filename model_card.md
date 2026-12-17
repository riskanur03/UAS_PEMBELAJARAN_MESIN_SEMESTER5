# Model Card — Prediksi Niat Beli Pelanggan E-Commerce (`Revenue`)

## 1. Tujuan & Kasus Penggunaan
- **Tujuan Model:** Memperkirakan probabilitas terjadinya pembelian (`Revenue` / kelas positif) pada sesi kunjungan belanja daring untuk membantu prioritas tindak lanjut atau penawaran promosi secara terukur.
- **Pengguna Sasaran:** Peneliti/analis data dan pengambil keputusan operasional/pemasaran e-commerce (keputusan akhir tetap disertai pertimbangan kapasitas tindak lanjut dan biaya intervensi).
- **Di Luar Cakupan (*Out of Scope*):** Bukan alat keputusan otomatis tanpa pengawasan manusia pada transaksi berisiko tinggi, dan tidak menyimpulkan hubungan kausalitas langsung antarfitur/prediksi.

## 2. Dataset & Lisensi
- **Dataset:** *Online Shoppers Purchasing Intention Dataset* (`online_shoppers_intention.csv`, UCI ID `468`, DOI `https://doi.org/10.24432/C5F88Q`).
- **Lisensi:** *Creative Commons Attribution 4.0 International* (`CC BY 4.0`).
- **Prapemrosesan & Pemisahan:** Dibersihkan ke `12205` baris (`clean_rows`) dan dibagi terstratifikasi `80:20` dengan `SEED = 42` menjadi data latih `9764` baris (`train_rows`) dan data uji `2441` baris (`test_rows`). Seluruh *preprocessing* dienkapsulasi di dalam `Pipeline` untuk mencegah *data leakage*.

## 3. Arsitektur & Konfigurasi Model
- **Algoritma Terpilih:** `GradientBoostingClassifier` di dalam `Pipeline` (`preprocess` + `model`), `SEED = 42`.
- **Hyperparameter Terbaik:** `learning_rate = 0.05`, `max_depth = 4`, `n_estimators = 100`.
- **Lingkungan Terverifikasi:** Python `3.12.6` (`Windows-11-10.0.26300-SP0`), `numpy` `2.4.4`, `pandas` `3.0.3`, `scikit-learn` `1.9.0`.

## 4. Metrik Kinerja & Analisis Threshold (`SEED = 42`)
- **Cross-Validation (`roc_auc` terbaik):** `0.9308`.
- **Evaluasi Test Set (`n = 2441`):** `ROC-AUC = 0.9375`, `PR-AUC = 0.7502`.
- **Perbandingan Threshold pada Test Set (`n = 2441`):**
  - `0.3`: `TP = 291`, `FP = 167`, `FN = 91`, `TN = 1892` | `precision = 0.6354`, `recall = 0.7618`, `specificity = 0.9189`, `f1 = 0.6929`.
  - `0.5`: `TP = 235`, `FP = 89`, `FN = 147`, `TN = 1970` | `precision = 0.7253`, `recall = 0.6152`, `specificity = 0.9568`, `f1 = 0.6657`.
  - `0.7`: `TP = 154`, `FP = 32`, `FN = 228`, `TN = 2027` | `precision = 0.8280`, `recall = 0.4031`, `specificity = 0.9845`, `f1 = 0.5423`.

## 5. Kinerja per Segmen (Test Set, Threshold `0.50`)
- `PageValues == 0` (`n = 1898`, pos rate `0.0379`): `TP = 0`, `FP = 0`, `FN = 72`, `TN = 1826`, `precision = 0.0000`, `recall = 0.0000`, `f1 = 0.0000`, `ROC-AUC = 0.8757`, `PR-AUC = 0.1959`.
- `PageValues > 0` (`n = 543`, pos rate `0.5709`): `TP = 235`, `FP = 89`, `FN = 75`, `TN = 144`, `precision = 0.7253`, `recall = 0.7581`, `f1 = 0.7413`, `ROC-AUC = 0.7748`, `PR-AUC = 0.8183`.
- `VisitorType == Returning_Visitor` (`n = 2084`, pos rate `0.1368`): `precision = 0.6708`, `recall = 0.5719`, `f1 = 0.6174`, `ROC-AUC = 0.9341`, `PR-AUC = 0.6883`.
- `VisitorType == New_Visitor` (`n = 344`, pos rate `0.2820`): `precision = 0.9000`, `recall = 0.7423`, `f1 = 0.8136`, `ROC-AUC = 0.9446`, `PR-AUC = 0.8974`.
- `Month in {Nov, Dec}` (`n = 967`, pos rate `0.2048`): `precision = 0.7255`, `recall = 0.5606`, `f1 = 0.6325`, `ROC-AUC = 0.8827`, `PR-AUC = 0.7040`.

## 6. Keterbatasan, Bias & Etika
- **Pola Kesalahan & Segmen:** Pada threshold `0.50`, sesi dengan `PageValues == 0` (prevalensi `0.0379`) menghasilkan `0` prediksi positif (`72` kasus positif aktual menjadi `FN`), sedangkan pada `PageValues > 0` (prevalensi `0.5709`) muncul `89` `FP` dan `75` `FN`. Menurunkan threshold ke `0.3` menaikkan `recall` (`0.7618`) tetapi menambah `FP` (`167`).
- **Ketergantungan Data & Musiman:** Pola sesi belanja daring dapat bergeser lintas periode/musim (seperti bulan akhir tahun `Nov`/`Dec`) dan tidak mencakup konteks offline atau data pribadi sensitif.
- **Etika & Keamanan:** Dataset publik berlisensi `CC BY 4.0` tanpa informasi identitas pribadi, token, kata sandi, atau kredensial.