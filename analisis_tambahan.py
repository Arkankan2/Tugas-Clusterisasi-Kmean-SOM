"""
Analisis Tambahan Tugas Clustering: K-Means vs Self-Organizing Map (SOM)
========================================================================

Melengkapi kmeans_vs_som.py untuk:
  1. Langkah 2 : Eksplorasi data (statistik deskriptif, cek nilai hilang, rentang skala)
  2. Langkah 3 : Uji dampak standardisasi pada K-Means (tanpa vs dengan StandardScaler)
  3. Pertanyaan 6 : Ekstraksi dan visualisasi centroid K-Means untuk dibandingkan
                    dengan component planes SOM-B
  4. Langkah 11 : Eksperimen hyperparameter SOM-B (ukuran grid, sigma, dan jumlah iterasi)

Mengimpor fungsi evaluasi dan model langsung dari kmeans_vs_som.py agar konsisten.
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from kmeans_vs_som import (
    align_labels,
    evaluate,
    load_data,
    run_kmeans,
    run_som_b,
)


def explore_data(X_raw, y, feature_names, out_dir):
    """Langkah 2: Statistik deskriptif, nilai hilang, distribusi kelas, dan rentang skala."""
    df = pd.DataFrame(X_raw, columns=feature_names)
    desc = df.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    desc["missing"] = df.isnull().sum()
    desc["range"] = desc["max"] - desc["min"]
    desc.to_csv(os.path.join(out_dir, "eksplorasi_data.csv"))

    if y is not None:
        counts = pd.Series(y).value_counts().sort_index()
        class_df = pd.DataFrame({
            "kelas": counts.index,
            "jumlah_sampel": counts.values,
            "persentase": (counts.values / len(y) * 100).round(2),
        })
        class_df.to_csv(os.path.join(out_dir, "distribusi_kelas.csv"), index=False)

    print("=== EKSPLORASI DATA WINE ===")
    print(f"Jumlah sampel: {X_raw.shape[0]}, Jumlah fitur: {X_raw.shape[1]}")
    print(f"Total missing values: {int(df.isnull().sum().sum())}")
    print(desc[["mean", "std", "min", "max", "range", "missing"]].round(3).to_string())
    return desc


def compare_standardization(X_raw, y, k, seed, out_dir):
    """Langkah 3: Bandingkan K-Means tanpa standardisasi vs dengan StandardScaler."""
    X_std = StandardScaler().fit_transform(X_raw)
    rows = []
    for label_mode, X_in in [("Tanpa Standardisasi", X_raw), ("Dengan StandardScaler (z-score)", X_std)]:
        labs, _ = run_kmeans(X_in, k, seed)
        m = evaluate(X_in, labs, y)
        rows.append({"kondisi": label_mode, **m})
    df_std = pd.DataFrame(rows).set_index("kondisi")
    df_std.to_csv(os.path.join(out_dir, "dampak_standardisasi.csv"))
    print("\n=== DAMPAK STANDARDISASI (K-Means, k=3, seed=42) ===")
    print(df_std.round(4).T.to_string())
    return df_std


def analyze_kmeans_centroids(X_std, y, feature_names, k, seed, out_dir):
    """Ekstraksi centroid K-Means yang telah diselaraskan labelnya dengan kelas asli."""
    labs, km = run_kmeans(X_std, k, seed)
    aligned = align_labels(y, labs) if y is not None else labs

    # Hitung centroid berdasarkan label yang sudah diselaraskan (0, 1, 2)
    centroids = []
    cluster_ids = sorted(np.unique(aligned))
    for c in cluster_ids:
        centroids.append(X_std[aligned == c].mean(axis=0))
    cent_df = pd.DataFrame(centroids, columns=feature_names, index=[f"Cluster {c}" for c in cluster_ids]).T
    cent_df["Rentang_Antar_Centroid"] = cent_df.max(axis=1) - cent_df.min(axis=1)
    cent_df_sorted = cent_df.sort_values("Rentang_Antar_Centroid", ascending=False)
    cent_df_sorted.to_csv(os.path.join(out_dir, "centroid_kmeans.csv"))

    # Visualisasi heatmap centroid K-Means (urutan fitur sesuai peringkat pemisah)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    data_plot = cent_df_sorted[[f"Cluster {c}" for c in cluster_ids]].values
    im = ax.imshow(data_plot, cmap="coolwarm", aspect="auto", vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(len(cluster_ids)))
    ax.set_xticklabels([f"Cluster {c}\n(n={int((aligned == c).sum())})" for c in cluster_ids])
    ax.set_yticks(range(len(cent_df_sorted)))
    ax.set_yticklabels(cent_df_sorted.index)
    for i in range(data_plot.shape[0]):
        for j in range(data_plot.shape[1]):
            ax.text(j, i, f"{data_plot[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="Nilai Centroid (z-score)")
    ax.set_title("Profil Centroid K-Means (Skala Terstandardisasi, Diurutkan dari Pemisah Terkuat)")
    ax.set_xlabel("Cluster K-Means (diselaraskan ke kelas Wine)")
    ax.set_ylabel("Fitur Kimia Wine")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "06_centroid_kmeans.png"), dpi=140)
    plt.close(fig)

    print("\n=== CENTROID K-MEANS (z-score, diurutkan dari rentang terbesar) ===")
    print(cent_df_sorted.round(3).to_string())
    return cent_df_sorted


def run_hyperparameter_experiments(X_std, y, k, seed, out_dir):
    """Langkah 11: Eksperimen hyperparameter SOM-B (variasi ukuran grid dan sigma)."""
    configs = [
        # (grup, label_konfigurasi, grid, sigma, lr, n_iter)
        ("Baseline", "Grid 10x10, sigma=1.5, iter=5000", (10, 10), 1.5, 0.5, 5000),
        ("Ukuran Grid", "Grid 5x5, sigma=1.5, iter=5000", (5, 5), 1.5, 0.5, 5000),
        ("Ukuran Grid", "Grid 15x15, sigma=1.5, iter=5000", (15, 15), 1.5, 0.5, 5000),
        ("Radius Sigma", "Grid 10x10, sigma=0.5, iter=5000", (10, 10), 0.5, 0.5, 5000),
        ("Radius Sigma", "Grid 10x10, sigma=3.0, iter=5000", (10, 10), 3.0, 0.5, 5000),
        ("Jumlah Iterasi", "Grid 10x10, sigma=1.5, iter=500", (10, 10), 1.5, 0.5, 500),
        ("Jumlah Iterasi", "Grid 10x10, sigma=1.5, iter=10000", (10, 10), 1.5, 0.5, 10000),
    ]

    rows = []
    for grup, nama, grid, sigma, lr, n_iter in configs:
        t0 = time.perf_counter()
        labs, som, _ = run_som_b(X_std, k, seed, grid, sigma, lr, n_iter)
        dt = time.perf_counter() - t0
        m = evaluate(X_std, labs, y)
        rows.append({
            "grup": grup,
            "konfigurasi": nama,
            "grid": f"{grid[0]}x{grid[1]}",
            "sigma": sigma,
            "lr": lr,
            "iter": n_iter,
            "quantization_error": som.quantization_error(X_std),
            "topographic_error": som.topographic_error(X_std),
            "ARI": m.get("ARI", np.nan),
            "NMI": m.get("NMI", np.nan),
            "purity": m.get("purity", np.nan),
            "silhouette": m.get("silhouette", np.nan),
            "davies_bouldin": m.get("davies_bouldin", np.nan),
            "calinski_harabasz": m.get("calinski_harabasz", np.nan),
            "sse": m.get("sse", np.nan),
            "waktu_detik": dt,
        })

    df_exp = pd.DataFrame(rows)
    df_exp.to_csv(os.path.join(out_dir, "eksperimen_hyperparameter.csv"), index=False)

    # Plot ringkasan pengaruh hyperparameter terhadap QE, TE, dan ARI
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    labels_short = [
        "10x10\n(Base)", "5x5\n(Grid)", "15x15\n(Grid)",
        "sig=0.5\n(Sigma)", "sig=3.0\n(Sigma)", "iter=500\n(Iter)", "iter=10k\n(Iter)"
    ]
    x_pos = np.arange(len(labels_short))
    colors = ["#2b5c8f", "#59a14f", "#59a14f", "#e15759", "#e15759", "#f28e2b", "#f28e2b"]

    for ax, col, title, ylabel in [
        (axes[0], "quantization_error", "Quantization Error (makin kecil makin baik)", "Quantization Error"),
        (axes[1], "topographic_error", "Topographic Error (makin kecil makin baik)", "Topographic Error"),
        (axes[2], "ARI", "Adjusted Rand Index (makin besar makin baik)", "ARI"),
    ]:
        bars = ax.bar(x_pos, df_exp[col], color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels_short, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, df_exp[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01 * max(df_exp[col]),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Pengaruh Hyperparameter SOM-B terhadap Kualitas Peta dan ARI (seed=42)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "07_eksperimen_hyperparameter.png"), dpi=140)
    plt.close(fig)

    print("\n=== EKSPERIMEN HYPERPARAMETER SOM-B ===")
    cols_show = ["konfigurasi", "quantization_error", "topographic_error", "ARI", "NMI", "purity", "silhouette", "waktu_detik"]
    print(df_exp[cols_show].round(4).to_string(index=False))
    return df_exp


def main():
    out_dir = "hasil"
    os.makedirs(out_dir, exist_ok=True)
    X_raw, y, feats, _ = load_data()
    X_std = StandardScaler().fit_transform(X_raw)

    explore_data(X_raw, y, feats, out_dir)
    compare_standardization(X_raw, y, k=3, seed=42, out_dir=out_dir)
    analyze_kmeans_centroids(X_std, y, feats, k=3, seed=42, out_dir=out_dir)
    run_hyperparameter_experiments(X_std, y, k=3, seed=42, out_dir=out_dir)


if __name__ == "__main__":
    main()
