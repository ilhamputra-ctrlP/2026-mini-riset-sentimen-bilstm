# Klasifikasi Emosi Tweet Bahasa Indonesia: BiLSTM vs TF-IDF + Logistic Regression

Kode pendamping makalah **"Klasifikasi Emosi Teks Twitter Bahasa Indonesia: Perbandingan BiLSTM dan TF-IDF + Logistic Regression"**
(Tugas Mini Riset, mata kuliah TIF1347 Kecerdasan Buatan, klaster E: Deep Learning, modalitas teks).

- Penulis: [Nama Penulis 1], [Nama Penulis 2], [Nama Penulis 3]
- Notebook Kaggle (publik): [TEMPEL LINK NOTEBOOK KAGGLE]
- Makalah: lihat `AI2026_Kelompok<No>_<JudulSingkat>.pdf`

## Ringkasan

Klasifikasi emosi lima kelas (`anger`, `fear`, `happy`, `love`, `sadness`) pada tweet berbahasa Indonesia.

| Metode | Peran | Keterangan |
|---|---|---|
| TF-IDF + Logistic Regression | Baseline | n-gram kata, `GridSearch` pada data validasi |
| BiLSTM (PyTorch) | Metode utama | Dilatih dari nol, masked max-pooling, Adam, early stopping pada macro-F1 validasi |

Hasil pada test set (rata-rata ± simpangan baku, 3 seed):

| Metode | Akurasi | Macro-F1 |
|---|---|---|
| TF-IDF + LR | 0,6388 | 0,6501 |
| BiLSTM | 0,5443 ± 0,0009 | 0,5582 ± 0,0057 |

Pada dataset ini baseline klasik mengungguli BiLSTM. Analisis lengkap ada di makalah.

## Dataset

- **Indonesian Twitter Emotion Dataset** (Kaggle, uploader: wahyuikbalmaulana), https://www.kaggle.com/datasets/wahyuikbalmaulana/indonesian-twitter-emotion-dataset.
- Sesuai dengan korpus EmoT: M. S. Saputri, R. Mahendra, dan M. Adriani, IALP 2018 (4.403 tweet; 4.389 tweet setelah pembersihan dan penghapusan duplikat).
- Lisensi: [LISENSI DARI HALAMAN DATASET KAGGLE].
- Dataset **tidak disertakan** di repositori ini. Tambahkan dari Kaggle saat menjalankan notebook (lihat di bawah).

## Cara mereproduksi (Kaggle, direkomendasikan)

1. Buka halaman dataset di Kaggle, klik **New Notebook** (dataset otomatis terpasang di `/kaggle/input`).
   Alternatif: buat notebook baru lalu **Add Input** dan pilih dataset tersebut.
2. Impor `notebook_emosi_bilstm.ipynb` (File → Import Notebook), atau salin sel-selnya.
3. Di panel kanan, aktifkan **Accelerator: GPU T4**. Tidak perlu internet dan tidak perlu `pip install` (semua pustaka sudah ada di Kaggle).
4. Di sel konfigurasi, biarkan `DATA_PATH`, `TEXT_COL`, dan `LABEL_COL` bernilai `"AUTO"`.
   Jika deteksi otomatis salah, isi manual, misalnya `DATA_PATH = "/kaggle/input/<nama-dataset>/<file>.csv"`.
5. Jalankan semua sel: **Run All**. Satu kali jalan memakan waktu singkat (sekitar 0,3 menit per seed untuk BiLSTM pada T4, di luar waktu tuning).
6. Hasil tersimpan di `/kaggle/working` (tab **Output** pada notebook).

## Keluaran

| Berkas | Dipakai di makalah |
|---|---|
| `split_indices.npz` | Indeks train/val/test (split terstratifikasi 70/15/15, seed 42) |
| `tuning_tfidf_lr.csv`, `tuning_bilstm.csv` | Pencarian hyperparameter (Tabel I) |
| `tabel_II_hasil_test.csv` | Tabel II: akurasi dan macro-F1 pada test set |
| `tabel_III_f1_per_kelas.csv` | Tabel III: F1 per kelas |
| `tabel_IV_ablation.csv` | Ablation (hanya jika sel ablation dijalankan) |
| `gambar1_kurva_pelatihan.png` | Gambar 1: kurva loss dan macro-F1 validasi |
| `gambar2_confusion_matrix.png` | Gambar 2: confusion matrix BiLSTM pada test set |

## Protokol eksperimen

- **Split:** terstratifikasi 70/15/15 (3.072 / 658 / 659 tweet), dengan seed split tetap = 42 untuk semua metode.
- **Tanpa kebocoran:** pencarian hyperparameter dan early stopping hanya memakai data validasi. Test set dievaluasi **sekali** setelah konfigurasi final ditetapkan.
- **Seed model:** 42, 123, 2026. Hasil dilaporkan sebagai rata-rata ± simpangan baku (ddof = 1).
- **Metrik:** macro-F1 (utama, karena kelas tidak seimbang), akurasi, F1 per kelas, confusion matrix.
- **Praproses:** huruf kecil, pembersihan URL dan mention, penghapusan data kosong dan duplikat, tokenisasi, panjang urutan maksimal 100 token, padding, kosakata maksimal 30.000. Praproses dipasang hanya pada data latih.

Konfigurasi terpilih:

| | Nilai |
|---|---|
| BiLSTM | embedding 200, hidden 64, dropout 0,3, lr 1e-3, batch 32, panjang maks 100 |
| TF-IDF + LR | n-gram (1,2), C = 10 |

## Lingkungan

Tesla T4 (1 GPU digunakan), RAM 33,7 GB, Python 3.13.16, PyTorch 2.11.0 (CUDA 13.0), scikit-learn 1.6.1.
Angka dapat berbeda sedikit pada versi pustaka atau perangkat keras yang berbeda, walaupun seed telah ditetapkan.

## Penggunaan AI generatif

Claude (Anthropic) digunakan untuk membantu menyusun kerangka, menulis dan men-debug kode, serta menyunting bahasa.
Seluruh eksperimen dijalankan oleh penulis, dan semua hasil, analisis, serta referensi diperiksa oleh penulis.

## Sitasi

Jika memakai kode ini, silakan kutip makalah di atas dan korpus EmoT:

> M. S. Saputri, R. Mahendra, dan M. Adriani, "Emotion classification on Indonesian Twitter dataset," in Proc. Int. Conf. Asian Lang. Process. (IALP), 2018, pp. 90–95.
