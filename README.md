# Prediksi Niat Beli Pelanggan E-Commerce (`Revenue`) — Proyek P14 & UAS

- **Penyusun:** Riska Nurnajmah (`241730028`, Kelas `5 INF A`)
- **Dosen / Rekan Penulis:** Ahmad Tabrani (Universitas Islam Negeri Sultan Maulana Hasanuddin Banten, `ahmad.tabrani@uinbanten.ac.id`) — pencantuman dan urutan penulis mengikuti kesepakatan *authorship* dan kontribusi akademik sebelum *submission*.
- **GitHub:** `https://github.com/riskanur03`
- **Arsip Pengumpulan P14:** `241730028_RiskaNurnajmah_Proyek_P14.zip`

## 1. Ringkasan Proyek & Keputusan yang Dibantu
Proyek ini memprediksi probabilitas terjadinya transaksi pembelian (`Revenue` / kelas positif) pada sesi kunjungan belanja daring berdasarkan fitur sesi dan perilaku navigasi pengguna, sehingga membantu penentuan prioritas tindak lanjut promosi atau penawaran secara terukur. Unit analisis berupa sesi kunjungan belanja daring pada dataset *Online Shoppers Purchasing Intention Dataset*.

## 2. Sumber Data & Lisensi
- **Dataset:** *Online Shoppers Purchasing Intention Dataset* (`online_shoppers_intention.csv`, UCI ID `468`).
- **Tautan Resmi:** `https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset` (DOI: `https://doi.org/10.24432/C5F88Q`).
- **Kreator / Sumber:** C. Sakar dan Yomi Kastro (didonasikan ke UCI Machine Learning Repository pada 30 Agustus 2018; mencakup 12.330 sesi selama periode 1 tahun dengan 84,5% kelas negatif / 10.422 sesi dan 1.908 sesi kelas positif).
- **Lisensi:** *Creative Commons Attribution 4.0 International* (`CC BY 4.0`), mengizinkan pembagian dan adaptasi untuk berbagai keperluan dengan atribusi yang sesuai.
- **Catatan Privasi & Keamanan:** Tidak menyertakan data pribadi sensitif, token, kata sandi, maupun kredensial.

## 3. Struktur Folder
Pastikan struktur folder berikut terjaga saat mengekstrak atau mengemas `241730028_RiskaNurnajmah_Proyek_P14.zip`:

- `data/raw/online_shoppers_intention.csv` — berkas dataset mentah resmi dari UCI (tidak diubah langsung saat pemodelan).
- `src/pipeline_train.py` — pembersihan data, *split* 80:20 terstratifikasi (`SEED = 42`), *preprocessing* di dalam `Pipeline`, pencarian *hyperparameter*, serta penyimpanan `outputs/cv_results.csv` dan `outputs/summary_metrics.json`.
- `src/evaluate_threshold_segments.py` — pelatihan ulang *pipeline* terpilih pada data latih (`SEED = 42`), evaluasi *threshold* (`0.3`, `0.5`, `0.7`) pada *test set*, dan analisis segmen (`PageValues`, `VisitorType`, `Month in {Nov, Dec}`).
- `outputs/` — keluaran metrik, hasil *cross-validation*, dan analisis *threshold* / segmen.
- `README.md`, `requirements.txt`, `model_card.md` — dokumentasi reproduksibilitas dan kartu model.

## 4. Lingkungan & Reproduksibilitas (`SEED = 42`)
Lingkungan yang terverifikasi saat menjalankan skrip:
- **Python:** `3.12.6` (`Windows-11-10.0.26300-SP0`)
- **Pustaka:** `numpy` `2.4.4`, `pandas` `3.0.3`, `scikit-learn` `1.9.0`, `matplotlib`

Pasang dependensi dari `requirements.txt` sebelum menjalankan kode:

```powershell
python -m pip install -r requirements.txt