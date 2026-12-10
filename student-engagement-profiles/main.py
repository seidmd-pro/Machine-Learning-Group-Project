"""Explore synthetic student engagement profiles with K-means.

Run from this directory with: python main.py
All generated data are synthetic and are not real student records.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATA_PATH = DATA_DIR / "students.csv"
FEATURES = ["attendance_rate", "assignment_submission_rate", "platform_sessions_per_week"]
K_VALUES = range(2, 7)


def create_demo_dataset(n=120, seed=42):
    """Make a reproducible, illustrative dataset with varied participation patterns."""
    rng = np.random.default_rng(seed)
    # Mixture components are only for generating a teaching example. They are not
    # supplied as labels to the clustering algorithm.
    centers = [(92, 90, 9.8), (92, 54, 1.8), (53, 54, 2.5)]
    spreads = [(4, 8, 1.5), (4, 9, 1.0), (9, 10, 1.2)]
    counts = [42, 38, n - 80]
    blocks = []
    for center, spread, count in zip(centers, spreads, counts):
        block = rng.normal(center, spread, size=(count, 3))
        block[:, 0:2] = np.clip(block[:, 0:2], 0, 100)
        block[:, 2] = np.clip(block[:, 2], 0, 14)
        blocks.append(block)
    values = np.vstack(blocks)
    rng.shuffle(values)
    return pd.DataFrame({
        "student_id": [f"STU{i:03d}" for i in range(1, n + 1)],
        "attendance_rate": values[:, 0].round(1),
        "assignment_submission_rate": values[:, 1].round(1),
        "platform_sessions_per_week": values[:, 2].round(1),
    })


def main():
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        create_demo_dataset().to_csv(DATA_PATH, index=False)
        print("Created synthetic demonstration data at", DATA_PATH)
    students = pd.read_csv(DATA_PATH)

    missing_columns = set(FEATURES + ["student_id"]) - set(students.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    features = students[FEATURES].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise ValueError("Selected feature columns contain missing or non-numeric values.")
    if students["student_id"].duplicated().any():
        raise ValueError("student_id values must be unique.")

    print("\\n===== DATASET CHECK =====")
    print(f"Rows: {len(students)} | Duplicate rows: {students.duplicated().sum()}")
    print("Missing values by feature:\\n", features.isna().sum().to_string())
    print("\\nFeature summary:\\n", features.describe().round(2).to_string())

    print("\\n===== K-MEANS: LECTURE STEPS =====")
    print("1. Choose K: compare candidate cluster counts using silhouette and inertia.")
    scaled = StandardScaler().fit_transform(features)
    print("2. Initialize: use 20 reproducible centroid initializations per candidate K.")
    inertias, silhouettes, hierarchical_silhouettes = [], [], []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        print(f"3-5. Assign, update, and repeat until convergence (candidate K={k}).")
        labels = model.fit_predict(scaled)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(scaled, labels))
        hierarchical_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(scaled)
        hierarchical_silhouettes.append(silhouette_score(scaled, hierarchical_labels))
    scores = dict(zip(K_VALUES, silhouettes))
    selected_k = max(scores, key=scores.get)
    print("\\n===== MODEL SELECTION =====")
    for k, inertia, silhouette, h_silhouette in zip(K_VALUES, inertias, silhouettes, hierarchical_silhouettes):
        print(f"K={k}: K-means inertia={inertia:.2f}, K-means silhouette={silhouette:.3f}, hierarchical silhouette={h_silhouette:.3f}")
    print(f"Selected K={selected_k} by highest silhouette among tested values.")
    h_selected = hierarchical_silhouettes[list(K_VALUES).index(selected_k)]
    if abs(scores[selected_k] - h_selected) < 1e-12:
        print(f"At K={selected_k}, both methods have the same silhouette score ({scores[selected_k]:.3f}).")
    else:
        winner = "K-means" if scores[selected_k] > h_selected else "hierarchical"
        print(f"At K={selected_k}, {winner} has the higher silhouette score.")
    comparison = pd.DataFrame({
        "k": list(K_VALUES),
        "kmeans_silhouette": silhouettes,
        "hierarchical_silhouette": hierarchical_silhouettes,
    })
    comparison.to_csv(OUTPUT_DIR / "method_comparison.csv", index=False)

    final_model = KMeans(n_clusters=selected_k, random_state=42, n_init=20)
    students["cluster"] = final_model.fit_predict(scaled)
    print("6. Inspect: review cluster sizes, profiles, quality scores, and stability below.")
    profile = students.groupby("cluster")[FEATURES].mean().round(1)
    profile.insert(0, "student_count", students.groupby("cluster").size())
    profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv")
    students.to_csv(DATA_DIR / "clustered_students.csv", index=False)
    print("\\n===== CLUSTER PROFILES (original units) =====")
    print(profile.to_string())

    # Silhouette uses label-invariant geometry. ARI compares assignments without
    # assuming that numeric cluster IDs retain the same meaning across runs.
    seed_labels = []
    stability_rows = []
    for seed in [0, 21, 42, 84, 100]:
        model = KMeans(n_clusters=selected_k, random_state=seed, n_init=20)
        labels = model.fit_predict(scaled)
        seed_labels.append(labels)
        stability_rows.append({
            "seed": seed,
            "inertia": round(model.inertia_, 3),
            "silhouette": round(silhouette_score(scaled, labels), 3),
            "ari_vs_seed_0": 1.0 if seed == 0 else round(adjusted_rand_score(seed_labels[0], labels), 3),
        })
    pd.DataFrame(stability_rows).to_csv(OUTPUT_DIR / "stability_results.csv", index=False)
    print("\\n===== RANDOM-SEED STABILITY =====")
    print(pd.DataFrame(stability_rows).to_string(index=False))

    # A consistent editorial palette distinguishes this project from the supplied sample.
    ink, muted, teal, coral, paper = "#18324B", "#63798B", "#13A89E", "#F07C59", "#F4F7F5"
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=paper)
    ax.set_facecolor(paper)
    ax.plot(list(K_VALUES), inertias, color=teal, linewidth=3, marker="o", markersize=8)
    ax.fill_between(list(K_VALUES), inertias, min(inertias) * 0.92, color=teal, alpha=0.10)
    ax.set(title="How compact are the groups?", xlabel="Number of groups", ylabel="Within-group variation")
    ax.set_xticks(list(K_VALUES)); ax.grid(axis="y", color="#D9E3E3", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#C5D2D5")
    ax.tick_params(colors=muted); ax.title.set_color(ink); ax.xaxis.label.set_color(ink); ax.yaxis.label.set_color(ink)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "elbow_method.png", dpi=180, facecolor=paper); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=paper)
    ax.set_facecolor(paper)
    ax.plot(list(K_VALUES), silhouettes, color=teal, linewidth=3, marker="o", markersize=8, label="K-means")
    ax.plot(list(K_VALUES), hierarchical_silhouettes, color=coral, linewidth=2.5, marker="D", markersize=6, label="Hierarchical / Ward")
    ax.axvline(selected_k, color=ink, linewidth=1, linestyle=(0, (3, 3)), alpha=0.55)
    ax.annotate(f"Chosen K = {selected_k}", (selected_k, max(silhouettes)), xytext=(10, -24), textcoords="offset points", color=ink, fontsize=9)
    ax.set(title="Do the groups separate clearly?", xlabel="Number of groups", ylabel="Silhouette score")
    ax.set_xticks(list(K_VALUES)); ax.set_ylim(0, 0.75); ax.grid(axis="y", color="#D9E3E3", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#C5D2D5")
    ax.tick_params(colors=muted); ax.title.set_color(ink); ax.xaxis.label.set_color(ink); ax.yaxis.label.set_color(ink)
    ax.legend(frameon=False, labelcolor=ink, loc="lower left", ncol=2)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "silhouette_scores.png", dpi=180, facecolor=paper); plt.close(fig)
    print("\\nSaved charts and result CSV files under outputs/ and data/.")


if __name__ == "__main__":
    main()
