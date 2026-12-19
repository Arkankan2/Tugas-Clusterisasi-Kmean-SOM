PROYEK STUDI KASUS CLUSTERING: PERBANDINGAN K-MEANS DAN SELF-ORGANIZING MAP (SOM)
====================================================================================
DISUSUN OLEH:
Muhammad Arkan Naim (241011123)
NauraTsabita (241011058)
Asriyani Nurdin (241011073)
Syahrul Ramadhan (241011125)

1. Deskripsi Singkat Proyek
---------------------------
Proyek ini membandingkan kinerja algoritma K-Means dan Self-Organizing Map (SOM)
pada dataset Wine bawaan scikit-learn (178 sampel, 13 fitur kimia numerik, 3 kelas)
dengan tiga konfigurasi pada jumlah cluster k = 3:
  1) K-Means (baseline, n_init = 10)
  2) SOM-A (grid 1 x k, satu neuron = satu cluster)
  3) SOM-B (dua tahap: SOM grid 10 x 10 + K-Means pada bobot neuron)

Evaluasi mencakup metrik internal (Silhouette, Davies-Bouldin, Calinski-Harabasz,
SSE), metrik eksternal (ARI, NMI, Purity), uji stabilitas pada 10 random seed,
kualitas peta SOM (quantization error & topographic error), eksplorasi data, dampak
standardisasi, analisis centroid K-Means, serta eksperimen hyperparameter SOM-B.

2. Kebutuhan Lingkungan & Instalasi
-----------------------------------
- Versi Python yang digunakan: Python 3.11 (3.11.9)
- Perintah instalasi library:
    pip install numpy pandas scikit-learn matplotlib scipy minisom
  (Daftar versi persis yang terpasang tersedia pada file requirements.txt)

3. Urutan Menjalankan Program
-----------------------------
Jalankan kedua script secara berurutan dari folder proyek:
    python kmeans_vs_som.py
    python analisis_tambahan.py

Catatan:
- kmeans_vs_som.py menjalankan pemilihan k (k = 2..10), pelatihan K-Means, SOM-A,
  dan SOM-B (k = 3, seed = 42), uji stabilitas (seed 0..9), serta membuat
  visualisasi 01 s.d. 05.
- analisis_tambahan.py menjalankan eksplorasi data, uji dampak standardisasi,
  ekstraksi profil centroid K-Means, serta eksperimen hyperparameter SOM-B.

4. Lokasi & Daftar Output di Folder hasil/
------------------------------------------
Seluruh tabel CSV dan gambar PNG hasil eksekusi otomatis disimpan di folder hasil/.

A. File CSV:
- hasil/eksplorasi_data.csv
  Statistik deskriptif 13 fitur Wine (count, mean, std, min, kuartil, max, missing,
  range). Dipakai pada Tabel 1.1 laporan.
- hasil/distribusi_kelas.csv
  Jumlah dan persentase sampel per kelas asli Wine (0, 1, 2). Dipakai pada Bab 1
  laporan.
- hasil/dampak_standardisasi.csv
  Perbandingan metrik K-Means (k = 3, seed = 42) tanpa standardisasi vs dengan
  StandardScaler. Dipakai pada Tabel 3.1 laporan.
- hasil/pemilihan_k.csv
  Nilai SSE dan Silhouette K-Means untuk k = 2..10. Dipakai pada Tabel 3.2 laporan.
- hasil/perbandingan_metrik.csv
  Perbandingan metrik internal, eksternal, dan waktu komputasi untuk K-Means,
  SOM-A, dan SOM-B (k = 3, seed = 42). Dipakai pada Tabel 4.1 laporan.
- hasil/stabilitas.csv
  Hasil uji stabilitas 10 random seed (ARI antar-run, Silhouette, ARI vs label).
  Dipakai pada Tabel 4.2 laporan.
- hasil/eksperimen_hyperparameter.csv
  Hasil eksperimen variasi grid, sigma, dan iterasi SOM-B (QE, TE, metrik internal,
  eksternal, waktu). Dipakai pada Tabel 4.3 laporan.
- hasil/centroid_kmeans.csv
  Nilai centroid K-Means (skala z-score) beserta rentang antar-centroid tiap fitur.
  Dipakai pada Tabel 4.4 laporan.
- hasil/label_cluster_per_sampel.csv
  Data fitur asli, label asli, dan label cluster hasil K-Means, SOM-A, serta SOM-B
  untuk seluruh 178 sampel Wine (file pelengkap inspeksi per sampel).

B. File Gambar (PNG):
- hasil/01_pemilihan_k.png
  Grafik Metode Elbow (SSE) dan Silhouette per k (k = 2..10). Dipakai pada
  Gambar 3.1 laporan.
- hasil/02_pca_perbandingan.png
  Proyeksi PCA 2D label asli dan hasil clustering ketiga konfigurasi. Dipakai pada
  Gambar 4.1 laporan.
- hasil/03_confusion_matrix.png
  Confusion matrix hasil clustering K-Means, SOM-A, dan SOM-B terhadap kelas asli.
  Dipakai pada Gambar 4.2 laporan.
- hasil/04_som_umatrix.png
  U-Matrix SOM-B beserta posisi BMU sampel dan peta cluster neuron K-Means. Dipakai
  pada Gambar 4.3 laporan.
- hasil/05_som_component_planes.png
  Component planes SOM-B untuk 13 fitur kimia (skala terstandardisasi). Dipakai
  pada Gambar 4.4 laporan.
- hasil/06_centroid_kmeans.png
  Heatmap profil centroid K-Means (z-score) diurutkan dari pemisah terkuat.
  Dipakai pada Gambar 4.5 laporan.
- hasil/07_eksperimen_hyperparameter.png
  Diagram batang perbandingan QE, TE, dan ARI pada 7 konfigurasi hyperparameter
  SOM-B. Dipakai pada Gambar 4.6 laporan.
