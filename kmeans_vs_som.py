"""
Tugas Clustering: Perbandingan K-Means dan Self-Organizing Map (SOM)
=====================================================================

Script ini membandingkan K-Means dan SOM pada SATU dataset yang sama
dengan tiga pendekatan:

  1. K-Means (baseline)
  2. SOM-A : SOM dengan grid 1 x k (satu neuron = satu cluster)
  3. SOM-B : SOM dua tahap -> SOM grid besar (mis. 10 x 10), lalu bobot
             neuronnya di-cluster dengan K-Means menjadi k cluster
             (pendekatan Vesanto & Alhoniemi, 2000)

Evaluasi:
  - Internal  : Silhouette, Davies-Bouldin, Calinski-Harabasz, SSE
  - Eksternal : ARI, NMI, Purity (hanya jika dataset punya label)
  - Stabilitas: diulang dengan beberapa random seed
  - Waktu komputasi
  - Kualitas peta SOM: quantization error & topographic error

Default dataset: Wine (bawaan scikit-learn, 178 sampel, 13 fitur, 3 kelas).
Bisa diganti dengan CSV sendiri, contoh:
    python kmeans_vs_som.py --data mall_customers.csv --drop CustomerID --k 5
    python kmeans_vs_som.py --data iris.csv --label-col species

Kebutuhan:
    pip install numpy pandas scikit-learn matplotlib scipy minisom
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")  # simpan gambar ke file, tanpa membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from minisom import MiniSom
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Memuat data
# ---------------------------------------------------------------------------
def load_data(path=None, label_col=None, drop_cols=None):
    """Mengembalikan (X, y, feature_names, nama_dataset). y = None jika tanpa label."""
    if path is None:
        wine = load_wine()
        return wine.data, wine.target, list(wine.feature_names), "Wine (scikit-learn)"

    df = pd.read_csv(path)
    if drop_cols:
        df = df.drop(columns=drop_cols)

    y = None
    if label_col:
        # Label hanya dipakai untuk evaluasi eksternal, TIDAK untuk melatih model
        y = pd.factorize(df[label_col])[0]
        df = df.drop(columns=[label_col])

    # Hanya fitur numerik yang dipakai (K-Means dan SOM berbasis jarak Euclidean)
    num = df.select_dtypes(include=[np.number])
    skipped = set(df.columns) - set(num.columns)
    if skipped:
        print(f"[info] Kolom non-numerik diabaikan: {sorted(skipped)}")
    num = num.dropna()
    if y is not None:
        y = y[num.index]
    return num.values.astype(float), y, list(num.columns), os.path.basename(path)


# ---------------------------------------------------------------------------
# 2. Fungsi bantu evaluasi
# ---------------------------------------------------------------------------
def sse(X, labels):
    """Sum of Squared Errors terhadap centroid tiap cluster (dihitung di ruang X)."""
    total = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        total += ((pts - pts.mean(axis=0)) ** 2).sum()
    return total


# Menghitung metrik eksternal Purity dari label asli dan label hasil clustering.
# Input: y_true (array label kelas asli), labels (array label cluster prediksi).
# Output: nilai float Purity pada rentang [0, 1].
def purity(y_true, labels):
    """Menghitung Purity cluster terhadap label asli (input: y_true, labels; output: float)."""
    cm = contingency_matrix(y_true, labels)
    return cm.max(axis=0).sum() / cm.sum()


def evaluate(X, labels, y_true=None):
    """Menghitung semua metrik. Metrik internal butuh minimal 2 cluster."""
    res = {"n_cluster_terbentuk": len(np.unique(labels))}
    if res["n_cluster_terbentuk"] >= 2:
        res["silhouette"] = silhouette_score(X, labels)
        res["davies_bouldin"] = davies_bouldin_score(X, labels)
        res["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    else:
        res["silhouette"] = res["davies_bouldin"] = res["calinski_harabasz"] = np.nan
    res["sse"] = sse(X, labels)
    if y_true is not None:
        res["ARI"] = adjusted_rand_score(y_true, labels)
        res["NMI"] = normalized_mutual_info_score(y_true, labels)
        res["purity"] = purity(y_true, labels)
    return res


def align_labels(y_true, labels):
    """Menyamakan nomor cluster dengan nomor kelas (Hungarian) agar warna plot
    dan confusion matrix mudah dibandingkan. Tidak mengubah nilai metrik."""
    cm = contingency_matrix(y_true, labels)
    row, col = linear_sum_assignment(-cm)
    classes, clusters = np.unique(y_true), np.unique(labels)
    mapping = {clusters[c]: classes[r] for r, c in zip(row, col)}
    nxt = max(classes) + 1
    for c in clusters:  # cluster yang tidak terpasangkan diberi nomor baru
        if c not in mapping:
            mapping[c] = nxt
            nxt += 1
    return np.array([mapping[l] for l in labels])


# ---------------------------------------------------------------------------
# 3. Model
# ---------------------------------------------------------------------------
# Menjalankan algoritma K-Means pada data fitur terstandardisasi.
# Input: X (matriks fitur), k (jumlah cluster), seed (nilai random_state).
# Output: tuple (labels array hasil prediksi, objek model KMeans terlatih).
def run_kmeans(X, k, seed):
    """Melatih K-Means (n_init=10) pada X dan mengembalikan (labels, model KMeans)."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X)
    return labels, km


def run_som_a(X, k, seed, sigma, lr, n_iter):
    """SOM grid 1 x k: setiap neuron dianggap satu cluster."""
    som = MiniSom(1, k, X.shape[1], sigma=sigma, learning_rate=lr,
                  neighborhood_function="gaussian", random_seed=seed)
    som.random_weights_init(X)
    som.train(X, n_iter, random_order=True, verbose=False)
    labels = np.array([som.winner(x)[1] for x in X])  # indeks kolom neuron pemenang
    return labels, som


def run_som_b(X, k, seed, grid, sigma, lr, n_iter):
    """SOM dua tahap: latih SOM grid besar, lalu cluster bobot neuron dengan K-Means."""
    gx, gy = grid
    som = MiniSom(gx, gy, X.shape[1], sigma=sigma, learning_rate=lr,
                  neighborhood_function="gaussian", random_seed=seed)
    som.pca_weights_init(X)
    som.train(X, n_iter, random_order=True, verbose=False)

    weights = som.get_weights().reshape(-1, X.shape[1])          # (gx*gy, n_fitur)
    neuron_labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(weights)

    # Setiap data mengikuti label neuron pemenangnya (Best Matching Unit)
    bmu_idx = np.array([np.ravel_multi_index(som.winner(x), (gx, gy)) for x in X])
    labels = neuron_labels[bmu_idx]
    return labels, som, neuron_labels.reshape(gx, gy)


# ---------------------------------------------------------------------------
# 4. Visualisasi
# ---------------------------------------------------------------------------
def plot_k_selection(X, k_range, seed, out):
    sses, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sses.append(km.inertia_)
        sils.append(silhouette_score(X, km.labels_))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(list(k_range), sses, "o-")
    ax[0].set(title="Metode Elbow", xlabel="k", ylabel="SSE (inertia)")
    ax[1].plot(list(k_range), sils, "o-", color="tab:orange")
    ax[1].set(title="Silhouette per k", xlabel="k", ylabel="Silhouette")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "01_pemilihan_k.png"), dpi=130)
    plt.close(fig)
    return pd.DataFrame({"k": list(k_range), "SSE": sses, "silhouette": sils})


# Memproyeksikan data ke 2 komponen utama PCA dan memplot hasil clustering tiap metode.
# Input: X (matriks fitur), results (dict nama metode -> label), y (label asli/None), out (folder simpan).
# Output: tidak ada (menyimpan file 02_pca_perbandingan.png di folder out).
def plot_pca(X, results, y, out):
    """Membuat plot sebar PCA 2D perbandingan cluster tiap metode dan menyimpannya ke PNG."""
    Z = PCA(n_components=2).fit_transform(X)
    panels = ([("Label asli", y)] if y is not None else []) + list(results.items())
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4))
    for a, (name, lab) in zip(np.atleast_1d(axes), panels):
        a.scatter(Z[:, 0], Z[:, 1], c=lab, cmap="tab10", s=18, edgecolor="k", linewidth=0.3)
        a.set(title=name, xlabel="PC1", ylabel="PC2")
    fig.suptitle("Hasil clustering diproyeksikan ke 2 komponen utama (PCA)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "02_pca_perbandingan.png"), dpi=130)
    plt.close(fig)


# Menggambar confusion matrix (contingency matrix) antara kelas asli dan label cluster tiap metode.
# Input: y (label asli), results (dict nama metode -> label selaras), out (folder simpan).
# Output: tidak ada (menyimpan file 03_confusion_matrix.png di folder out).
def plot_confusion(y, results, out):
    """Memplot confusion matrix terhadap kelas asli dan menyimpannya ke PNG."""
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8))
    for a, (name, lab) in zip(np.atleast_1d(axes), results.items()):
        cm = contingency_matrix(y, lab)
        a.imshow(cm, cmap="Blues")
        a.set_xticks(range(cm.shape[1]))
        a.set_yticks(range(cm.shape[0]))
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                a.text(j, i, cm[i, j], ha="center", va="center")
        a.set(title=name, xlabel="Cluster", ylabel="Kelas asli")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "03_confusion_matrix.png"), dpi=130)
    plt.close(fig)


# Menggambar U-Matrix SOM-B beserta posisi BMU sampel dan peta cluster neuron hasil K-Means.
# Input: som (model MiniSom), neuron_labels (grid label cluster neuron), X (fitur), y (label asli/None), out (folder simpan).
# Output: tidak ada (menyimpan file 04_som_umatrix.png di folder out).
def plot_umatrix(som, neuron_labels, X, y, out):
    """Memplot U-Matrix SOM-B (kiri) dan peta cluster neuron (kanan), lalu menyimpan ke PNG."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    im = ax[0].pcolor(som.distance_map().T, cmap="bone_r")
    fig.colorbar(im, ax=ax[0], label="Jarak rata-rata ke tetangga")
    if y is not None:  # tandai posisi BMU tiap data menurut kelas aslinya
        markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
        rng = np.random.default_rng(0)
        for x, t in zip(X, y):
            w = som.winner(x)
            jit = rng.uniform(-0.2, 0.2, 2)
            ax[0].plot(w[0] + 0.5 + jit[0], w[1] + 0.5 + jit[1], markers[t % 8],
                       color=plt.cm.tab10(t), markersize=5, markeredgecolor="k",
                       markeredgewidth=0.3)
        handles = [
            plt.Line2D([], [], marker=markers[t % 8], color="w",
                       markerfacecolor=plt.cm.tab10(t), markeredgecolor="k",
                       markeredgewidth=0.4, markersize=6, label=f"Kelas {t}")
            for t in sorted(np.unique(y))
        ]
        ax[0].legend(handles=handles, fontsize=8, loc="upper right", framealpha=0.85)
    ax[0].set_title("U-Matrix SOM-B (gelap = batas antar cluster)")
    ax[1].pcolor(neuron_labels.T, cmap="tab10", vmin=0, vmax=9, edgecolors="w")
    ax[1].set_title("Cluster neuron hasil K-Means pada bobot SOM")
    for a in ax:
        a.set_aspect("equal")
        a.set(xlabel="Posisi neuron (sumbu-x grid)", ylabel="Posisi neuron (sumbu-y grid)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "04_som_umatrix.png"), dpi=130)
    plt.close(fig)


# Menggambar component planes SOM-B yang menunjukkan distribusi bobot setiap fitur pada grid neuron.
# Input: som (model MiniSom), feature_names (daftar nama fitur), out (folder simpan).
# Output: tidak ada (menyimpan file 05_som_component_planes.png di folder out).
def plot_component_planes(som, feature_names, out):
    """Memplot component planes tiap fitur pada SOM-B dan menyimpannya ke PNG."""
    W = som.get_weights()
    n = len(feature_names)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.1 * rows))
    for i, a in enumerate(axes.ravel()):
        if i >= n:
            a.axis("off")
            continue
        im = a.pcolor(W[:, :, i].T, cmap="coolwarm")
        a.set_title(feature_names[i][:22], fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    fig.suptitle("Component planes SOM-B (nilai bobot tiap fitur, skala terstandardisasi)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "05_som_component_planes.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Program utama
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Perbandingan K-Means vs SOM")
    p.add_argument("--data", help="Path CSV (kosongkan untuk dataset Wine)")
    p.add_argument("--label-col", help="Nama kolom label (opsional, hanya untuk evaluasi)")
    p.add_argument("--drop", nargs="*", default=[], help="Kolom yang dibuang, mis. ID")
    p.add_argument("--k", type=int, default=3, help="Jumlah cluster")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grid", type=int, nargs=2, default=[10, 10], help="Ukuran grid SOM-B")
    p.add_argument("--sigma", type=float, default=1.5, help="Sigma awal SOM-B")
    p.add_argument("--lr", type=float, default=0.5, help="Learning rate awal SOM")
    p.add_argument("--iter", type=int, default=5000, help="Jumlah iterasi training SOM")
    p.add_argument("--n-runs", type=int, default=10, help="Jumlah seed untuk uji stabilitas")
    p.add_argument("--out", default="hasil", help="Folder output")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    X_raw, y, feats, name = load_data(args.data, args.label_col, args.drop)
    print(f"Dataset : {name} | {X_raw.shape[0]} sampel, {X_raw.shape[1]} fitur"
          f" | label: {'ada' if y is not None else 'tidak ada'}")

    # Standardisasi WAJIB: fitur dengan skala besar akan mendominasi jarak Euclidean
    X = StandardScaler().fit_transform(X_raw)

    # --- Langkah 1: pemilihan k ---------------------------------------------
    k_table = plot_k_selection(X, range(2, 11), args.seed, args.out)
    k_table.to_csv(os.path.join(args.out, "pemilihan_k.csv"), index=False)
    print("\nPemilihan k (K-Means):")
    print(k_table.round(3).to_string(index=False))
    print(f"-> k yang dipakai: {args.k}")

    # --- Langkah 2: jalankan ketiga model dengan seed utama ------------------
    sigma_a = 1.0  # grid 1 x k kecil, sigma tidak boleh terlalu besar
    t0 = time.perf_counter(); lab_km, _ = run_kmeans(X, args.k, args.seed); t_km = time.perf_counter() - t0
    t0 = time.perf_counter(); lab_a, som_a = run_som_a(X, args.k, args.seed, sigma_a, args.lr, args.iter); t_a = time.perf_counter() - t0
    t0 = time.perf_counter(); lab_b, som_b, neuron_lab = run_som_b(X, args.k, args.seed, args.grid, args.sigma, args.lr, args.iter); t_b = time.perf_counter() - t0

    results = {"K-Means": lab_km, f"SOM-A (1x{args.k})": lab_a,
               f"SOM-B ({args.grid[0]}x{args.grid[1]} + K-Means)": lab_b}
    times = dict(zip(results, [t_km, t_a, t_b]))

    rows = []
    for nm, lab in results.items():
        r = evaluate(X, lab, y)
        r["waktu_detik"] = times[nm]
        rows.append({"metode": nm, **r})
    table = pd.DataFrame(rows).set_index("metode")
    table.to_csv(os.path.join(args.out, "perbandingan_metrik.csv"))
    print("\nPerbandingan metrik (seed utama):")
    print(table.round(4).T.to_string())
    print("Catatan: Silhouette, CH, ARI, NMI, Purity -> makin besar makin baik;"
          " Davies-Bouldin & SSE -> makin kecil makin baik.")

    # Kualitas peta SOM
    print("\nKualitas peta SOM:")
    for nm, som in [("SOM-A", som_a), ("SOM-B", som_b)]:
        print(f"  {nm}: quantization error = {som.quantization_error(X):.4f}, "
              f"topographic error = {som.topographic_error(X):.4f}")

    # Kesepakatan antar metode (tidak butuh label)
    print("\nKesepakatan antar metode (ARI antar hasil clustering):")
    names = list(results)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(f"  {names[i]}  vs  {names[j]}: "
                  f"{adjusted_rand_score(results[names[i]], results[names[j]]):.4f}")

    # --- Langkah 3: uji stabilitas -------------------------------------------
    seeds = list(range(args.n_runs))
    stab = {nm: [] for nm in names}
    for s in seeds:
        stab[names[0]].append(run_kmeans(X, args.k, s)[0])
        stab[names[1]].append(run_som_a(X, args.k, s, sigma_a, args.lr, args.iter)[0])
        stab[names[2]].append(run_som_b(X, args.k, s, args.grid, args.sigma, args.lr, args.iter)[0])

    stab_rows = []
    for nm, labs in stab.items():
        pair = [adjusted_rand_score(labs[i], labs[j])
                for i in range(len(labs)) for j in range(i + 1, len(labs))]
        sil = [silhouette_score(X, l) if len(np.unique(l)) > 1 else np.nan for l in labs]
        row = {"metode": nm,
               "ARI_antar_run_mean": np.mean(pair), "ARI_antar_run_std": np.std(pair),
               "silhouette_mean": np.nanmean(sil), "silhouette_std": np.nanstd(sil)}
        if y is not None:
            ari = [adjusted_rand_score(y, l) for l in labs]
            row["ARI_vs_label_mean"] = np.mean(ari)
            row["ARI_vs_label_std"] = np.std(ari)
        stab_rows.append(row)
    stab_table = pd.DataFrame(stab_rows).set_index("metode")
    stab_table.to_csv(os.path.join(args.out, "stabilitas.csv"))
    print(f"\nStabilitas ({args.n_runs} seed berbeda):")
    print(stab_table.round(4).T.to_string())
    print("ARI_antar_run mendekati 1 = hasil konsisten walau seed diganti.")

    # --- Langkah 4: visualisasi ----------------------------------------------
    vis = {nm: (align_labels(y, l) if y is not None else l) for nm, l in results.items()}
    plot_pca(X, vis, y, args.out)
    if y is not None:
        plot_confusion(y, vis, args.out)
        mp = dict(zip(lab_b, vis[names[2]]))
        neuron_lab_vis = np.vectorize(lambda v: mp.get(v, v))(neuron_lab)
    else:
        neuron_lab_vis = neuron_lab
    plot_umatrix(som_b, neuron_lab_vis, X, y, args.out)
    plot_component_planes(som_b, feats, args.out)

    # Simpan label tiap sampel untuk diperiksa
    out_df = pd.DataFrame(X_raw, columns=feats)
    if y is not None:
        out_df["label_asli"] = y
    for nm, lab in results.items():
        out_df[nm] = lab
    out_df.to_csv(os.path.join(args.out, "label_cluster_per_sampel.csv"), index=False)

    print(f"\nSemua tabel dan gambar disimpan di folder: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
