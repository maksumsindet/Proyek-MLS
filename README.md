# StatML Studio

<p align="center">
    <img src="assets/Logo_UNY.png" width="160" alt="Logo UNY">
</p>

<h1 align="center">PROYEK MACHINE LEARNING</h1>

<p align="center">
    Universitas Negeri Yogyakarta
</p>

Aplikasi web interaktif untuk analisis **Supervised Learning** dan **Unsupervised Learning** berbasis **Python Streamlit**. Proyek ini dikembangkan untuk memenuhi tugas *Project-Based Learning: Machine Learning Model Deployment* pada mata kuliah Pembelajaran Mesin Statistika, Program Sarjana Statistika, FMIPA Universitas Negeri Yogyakarta.

## Tautan Pengumpulan

- **URL Aplikasi Ter-deploy** di https://proyek-mls-4yn5h8nqtxgmnui85d4tvk.streamlit.app/
- **URL Repository GitHub** di https://github.com/maksumsindet/Proyek-MLS

## Anggota Kelompok Tim E

Daftar anggota diurutkan menaik berdasarkan NIM.

| NIM | Nama Anggota | Pembagian Tugas |
| :--- | :--- | :--- |
| `24031030001` | Muhammad Dahron Mustofa Maksum | Arsitektur Aplikasi, Pengembangan Pipeline Supervised dan Unsupervised, Penanganan Data Imbalanced, Implementasi UI, dan Deployment Streamlit |
| `24031030002` | Chitra Rumaisha Ulfa | Perancangan Konten Beranda dan Modul Unggah Data, Kajian Metode Louvain Clustering, Pengecekan Deployment, serta Dokumentasi README |
| `24031030009` | Muhammad Ridlolloh | Pengujian Fungsional Aplikasi, Evaluasi Kasus Data Imbalanced, Identifikasi Bug Antarmuka, serta Validasi Hasil Evaluasi Model |
| `24031030028` | Jesica Meilia Mutiara Anjani | Riset dan Perancangan Referensi Desain UI/UX, Penyesuaian Deskripsi Metode Analisis, serta Koordinasi Tim |
| `24031030029` | Sakti Mahamboro | Pengelolaan Aset Identitas UNY, Kolaborasi Pembaruan UI, Penanganan Data Imbalanced, Penyusunan Dataset Contoh, serta Pengujian |

## Fitur Utama Aplikasi

1. **Beranda** menampilkan deskripsi singkat aplikasi, ringkasan KPI, alur kerja analisis, spesifikasi batasan sistem, daftar metode yang didukung, identitas anggota kelompok Tim E, serta tombol navigasi cepat ke seluruh modul.
2. **Unggah Data** mendukung unggah dataset berformat `.csv` dengan deteksi otomatis pemisah koma atau titik koma maupun pemuatan dataset contoh bawaan, serta menampilkan jumlah observasi, jumlah variabel, komposisi tipe variabel, ringkasan *missing values*, dan statistik deskriptif.
3. **Supervised Learning** menyediakan pemilihan variabel target dan fitur, deteksi rekomendasi tugas Klasifikasi atau Regresi, pemilihan algoritma, pengaturan parameter, proporsi dan metode pembagian data termasuk **Data Uji Seimbang**, penanganan *missing value* seperti Median, Mean, Modus, KNN, atau Hapus Baris, transformasi fitur numerik yaitu Box-Cox, Yeo-Johnson, dan Log1p, penanganan data *imbalanced* yaitu Class Weight Balanced, Random Oversampling, Random Undersampling, dan SMOTE, peringatan otomatis serta **Ringkasan Distribusi Kelas**, metrik evaluasi, grafik interaktif, tabel prediksi, dan unduh model `.pkl`.
4. **Unsupervised Learning** menyediakan pemilihan fitur numerik, pemilihan algoritma clustering Baseline dan Advanced Clustering, pengaturan parameter, imputasi, transformasi fitur numerik, scaling fitur, metrik evaluasi internal yaitu Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index serta metrik khusus algoritma, visualisasi proyeksi 2D, profil cluster, grafik diagnostik, dan unduh model `.pkl`.
5. **Hasil dan Unduh** menyajikan konsolidasi hasil model Supervised dan Unsupervised, riwayat perbandingan eksperimen dalam satu sesi, serta tombol unduh hasil prediksi, keanggotaan cluster, ringkasan evaluasi dalam format CSV, dan model terlatih `.pkl`.

## Algoritma yang Diimplementasikan

### Supervised Learning Klasifikasi
- Random Forest Classifier
- Decision Tree Classifier
- Support Vector Machine SVC
- AdaBoost Classifier
- Bagging Classifier
- Gradient Boosting Classifier
- Logistic Regression

### Supervised Learning Regresi
- Random Forest Regressor
- Decision Tree Regressor
- Support Vector Regression SVR
- Regresi Nonlinear Polinomial atau B-Spline
- AdaBoost Regressor
- Bagging Regressor
- Gradient Boosting Regressor

### Unsupervised Learning Baseline dan Advanced Clustering
- K-Means sebagai Baseline
- Agglomerative Clustering atau Hierarchical
- Fuzzy C-Means / FCM sebagai Advanced Clustering
- Gaussian Mixture Model / GMM - EM sebagai Advanced Clustering
- DBSCAN sebagai Advanced Clustering
- Graph-Based Louvain Clustering sebagai Advanced Clustering
- Mean-Shift / Seeking Clustering sebagai Advanced Clustering

## Dataset Contoh untuk Pengujian

Enam file CSV tersedia pada folder `data/` untuk menguji berbagai kondisi data.
1. `data/iris_klasifikasi_clustering.csv` berisi 150 baris x 5 kolom, data bersih untuk Klasifikasi multikelas `Species` maupun Clustering 4 fitur morfologi.
2. `data/kelulusan_mahasiswa_klasifikasi.csv` berisi 200 baris x 5 kolom, data bersih untuk Klasifikasi biner `lulus`.
3. `data/diabetes_regresi.csv` berisi 442 baris x 11 kolom, data terstandar bernilai negatif dan positif untuk Regresi `progression` maupun Clustering dengan transformasi Yeo-Johnson.
4. `data/deteksi_fraud_imbalanced_missing.csv` berisi 250 baris x 6 kolom, data *imbalanced* sekitar 90% normal vs 10% fraud, fitur kategorik, dan sekitar 4% *missing value* untuk menguji SMOTE, Oversampling, Class Weight, serta imputasi.
5. `data/harga_rumah_regresi_skewed.csv` berisi 220 baris x 6 kolom, fitur numerik positif *skewed* ke kanan, fitur kategorik, dan sekitar 4% *missing value* untuk menguji Regresi, Box-Cox, dan Log1p.
6. `data/pelanggan_clustering_outlier.csv` berisi 240 baris x 4 kolom, data 3 cluster dengan *outlier* dan *missing value* untuk menguji DBSCAN, FCM, GMM, Louvain, dan Mean-Shift.

## Teknologi dan Library

- Menggunakan bahasa **Python** dengan framework **Streamlit**
- Di-deploy pada platform **Streamlit Community Cloud**
- **Library utama** pada `requirements.txt` meliputi `streamlit`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `plotly`, dan `networkx`

## Batasan Teknis

- Format dataset berupa CSV maksimal 5 MB
- Jumlah observasi maksimal 5.000 baris
- Jumlah variabel maksimal 30 kolom
- Komputasi dijalankan sepenuhnya di CPU tanpa database, autentikasi, atau backend API terpisah

## Petunjuk Penggunaan Aplikasi

1. Buka aplikasi melalui tautan ter-deploy pada web browser di https://proyek-mls-4yn5h8nqtxgmnui85d4tvk.streamlit.app/
2. Pada halaman **Beranda**, periksa ringkasan modul dan gunakan menu navigasi di sidebar kiri atau tombol navigasi cepat untuk berpindah halaman.
3. Buka modul **Unggah Data** untuk mengunggah file CSV milik Anda atau klik **Muat Dataset Contoh** untuk menguji dataset bawaan. Periksa pratinjau data, ringkasan *missing values*, dan statistik deskriptif.
4. Pilih modul analisis yang diinginkan.
   - Pada **Supervised Learning**, pilih variabel target dan fitur, tentukan jenis tugas Klasifikasi atau Regresi, pilih algoritma, atur parameter, pembagian data, imputasi, transformasi, serta penanganan *imbalanced*, lalu klik **Jalankan Analisis Supervised**.
   - Pada **Unsupervised Learning**, pilih fitur numerik, pilih algoritma clustering, atur parameter, imputasi, transformasi, dan metode scaling, lalu klik **Jalankan Analisis Clustering**.
5. Buka modul **Hasil dan Unduh** untuk meninjau ringkasan evaluasi, tabel perbandingan model dalam satu sesi, serta mengunduh hasil CSV maupun model terlatih `.pkl`.

Untuk menjalankan secara lokal dari source code, jalankan `pip install -r requirements.txt` lalu `streamlit run app.py`.

## Struktur Folder

```text
Proyek-MLS/
├── app.py                  # File utama Streamlit dan navigasi sidebar
├── requirements.txt
├── assets/                 # Aset gambar Logo UNY
├── data/                   # Dataset contoh CSV
└── src/
    ├── ui/                 # Tema Plotly, CSS, Bootstrap Icons, dan komponen tata letak
    ├── data/               # Validasi CSV, dataset contoh, dan ringkasan variabel
    ├── model/
    │   ├── supervised/     # Daftar algoritma, pembuatan model, preprocessing, resampling, evaluasi, dan plot
    │   └── unsupervised/   # Daftar algoritma, FCM, graf Louvain, metrik, model, dan diagnostik
    └── views/              # Halaman UI Streamlit per modul
```

## Ringkasan Modul Kode

### Model dan Preprocessing di `src/model/`

| File | Isi dan Fungsi Utama |
| :--- | :--- |
| `src/model/__init__.py` | Simpan model ke format `.pkl` melalui `serialize_model` dan `model_filename` |
| `src/model/transforms.py` | Imputasi Median, Mean, Modus, dan KNN serta transformasi Box-Cox, Yeo-Johnson, dan Log1p |
| `src/model/supervised/algorithms.py` | Daftar algoritma Klasifikasi dan Regresi beserta catatan metode |
| `src/model/supervised/estimators.py` | Pembuatan objek model Supervised pada `CLASSIFIER_FACTORIES` dan `REGRESSOR_FACTORIES` |
| `src/model/supervised/preprocessing.py` | Pembersihan baris, validasi target, split latih/uji, `balanced_test_split`, dan `ColumnTransformer` |
| `src/model/supervised/resampling.py` | Penanganan data *imbalanced* pada data latih yaitu Class Weight, Oversampling, Undersampling, dan SMOTE |
| `src/model/supervised/evaluation.py` | Metrik evaluasi, *feature importance*, `check_class_imbalance_warnings`, dan `build_class_distribution` |
| `src/model/supervised/pipeline.py` | Alur utama `run_supervised_analysis` |
| `src/model/supervised/plots.py` | Grafik Confusion Matrix, ROC, Aktual vs Prediksi, Residual, dan Feature Importance |
| `src/model/unsupervised/algorithms.py` | Daftar algoritma Clustering beserta catatan metode |
| `src/model/unsupervised/fcm.py` | Implementasi `FuzzyCMeans` serta indeks validitas PC, PE, dan XB |
| `src/model/unsupervised/graph.py` | Graf kemiripan k-NN dan Graph-Based Louvain melalui `fit_louvain` |
| `src/model/unsupervised/metrics.py` | Scaling fitur, estimasi `eps` DBSCAN, Silhouette, Davies-Bouldin, dan Calinski-Harabasz |
| `src/model/unsupervised/models.py` | Pemanggilan model K-Means, Agglomerative, FCM, GMM, DBSCAN, Louvain, dan Mean-Shift |
| `src/model/unsupervised/pipeline.py` | Alur utama `run_unsupervised_analysis` dan profil cluster |
| `src/model/unsupervised/plots.py` | Scatter 2D cluster, distribusi ukuran, dan heatmap profil |
| `src/model/unsupervised/diagnostics.py` | Grafik diagnostik FCM, GMM, DBSCAN k-dist, Elbow K-Means, dan Silhouette |

### Data dan Halaman UI

| Folder / File | Isi dan Fungsi Utama |
| :--- | :--- |
| `src/data/` | `loader.py` untuk validasi CSV, `samples.py` untuk 6 dataset contoh, dan `profiling.py` untuk ringkasan serta rekomendasi tugas |
| `src/views/` | Halaman `home.py`, `upload.py`, `upload_preview.py`, `supervised.py`, `supervised_params.py`, `supervised_results.py`, `unsupervised.py`, `unsupervised_params.py`, `unsupervised_results.py`, `results.py`, dan `options.py` |
| `src/ui/` | `theme.py` untuk palet biru UNY dan tema Plotly, `css_base.py`, `css_widgets.py`, dan `components.py` |
