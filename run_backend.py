"""
Run the whole backend analysis and save every table and plot for the report.

    python run_backend.py

Results go to  outputs/<dataset>/  (CSV tables, PNG plots, summary.txt).

Change the settings in the block below, then run again. The mentor-dependent
choice is K_BY_DATASET: set it once the mentor confirms, and re-run.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as A
import pipeline as P

# ───────────────────────── SETTINGS ─────────────────────────
DATASETS = {
    "mtech": "Mtechlabeldataset_sample.csv",
    "xapi": "xAPI-Edu-Data_sample.csv",
}
# Number of clusters per dataset. K=2 chosen for stability (see robustness_checks.py); mentor to confirm.
K_BY_DATASET = {"mtech": 2, "xapi": 2}
SCALING = "standard"        # "standard" or "minmax" (the other one is still compared)
DROP_DUPLICATES = True      # the mentor's note says remove duplicates
CV_FOLDS = 5
CV_REPEATS = 5              # repeat the cross-validation this many times (steadier scores)
OUT_DIR = Path("outputs")
# ─────────────────────────────────────────────────────────────

try:
    import matplotlib
    matplotlib.use("Agg")           # draw to files, no window needed
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


def save_csv(df, path, index=False):
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"  saved {path}")


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


def plot_k_selection(k_table, chosen_k, path):
    panels = [("Inertia", "Elbow: Inertia (lower = tighter)"),
              ("Silhouette", "Silhouette (higher = better)"),
              ("Davies-Bouldin", "Davies-Bouldin (lower = better)"),
              ("Calinski-Harabasz", "Calinski-Harabasz (higher = better)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.plot(k_table["K"], k_table[col], marker="o", color="#23364D")
        ax.axvline(chosen_k, color="#B65A4B", ls="--", lw=1, label=f"K used = {chosen_k}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("K")
        ax.set_xticks(k_table["K"])
        ax.legend(fontsize=8)
    save_fig(fig, path)


def plot_heatmap(matrix, title, path):
    n = len(matrix)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.7), max(5, n * 0.6)))
    im = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(matrix.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(matrix.index, fontsize=8)
    for i in range(n):
        for j in range(n):
            v = matrix.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig(fig, path)


def plot_importance(imp, method, path):
    class_cols = [c for c in imp.columns if c not in ("Feature", "Mean |impact|")]
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    if class_cols:
        left = np.zeros(len(top))
        for c in class_cols:
            ax.barh(top["Feature"], top[c], left=left, label=c)
            left += top[c].to_numpy()
        ax.legend(title="Cluster", fontsize=8)
    else:
        ax.barh(top["Feature"], top["Mean |impact|"], color="#23364D")
    label = "Mean |SHAP value|" if method == "shap" else "Permutation importance"
    ax.set_xlabel(label)
    ax.set_title(f"Feature importance for the cluster labels ({method})")
    save_fig(fig, path)


def plot_classifiers(table, path):
    pivot = table.pivot(index="Model", columns="Balance", values="F1")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot.bar(ax=ax, rot=20)
    ax.set_ylabel("F1 (macro, cross-validated)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Classifier comparison by imbalance handling")
    ax.legend(title="Balance")
    save_fig(fig, path)


def run_one(name, csv_path):
    k = K_BY_DATASET[name]
    out = OUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}  ({csv_path}, K={k}) ===")
    raw = pd.read_csv(csv_path)
    lines = [f"Dataset: {name} ({csv_path})", f"Rows in file: {len(raw)}"]

    # 1 duplicates, 2 scaling
    prep = P.preprocess(raw, scaling=SCALING, drop_duplicates=DROP_DUPLICATES)
    n_dup = prep["n_duplicates_removed"]
    lines += [f"Duplicate rows removed: {n_dup}  -> rows analysed: {len(prep['df'])}",
              f"Scaling used for clustering: {SCALING}"]
    scalers = P.compare_scalers(raw.drop_duplicates().reset_index(drop=True) if DROP_DUPLICATES else raw, k)
    save_csv(scalers, out / "scaler_comparison.csv")

    # 5, 6 K selection with Calinski-Harabasz
    k_table = P.evaluate_k_values(prep["X_scaled"])
    sug = P.suggest_k(k_table)
    save_csv(k_table, out / "k_selection.csv")
    lines += [f"K chosen for the analysis: {k}",
              f"K preferred by each criterion: {sug['per_metric']}",
              f"Suggestion: K={sug['suggested_k']} ({sug['note']})"]
    if HAS_MPL:
        plot_k_selection(k_table, k, out / "k_selection.png")

    # clustering at the chosen K
    df, _, metrics = P.run_kmeans(prep, k)
    lines += [f"Silhouette: {metrics['silhouette']:.3f}",
              f"Davies-Bouldin: {metrics['davies_bouldin']:.3f}",
              f"Calinski-Harabasz: {metrics['calinski_harabasz']:.1f}"]

    # 4 correlations
    corr = A.correlation_analysis(df, prep["available_cols"])
    save_csv(corr["pearson"], out / "correlation_pearson.csv", index=True)
    save_csv(corr["spearman"], out / "correlation_spearman.csv", index=True)
    save_csv(corr["high_pairs"], out / "correlation_high_pairs.csv")
    if HAS_MPL:
        plot_heatmap(corr["pearson"], "Pearson correlation", out / "correlation_pearson.png")
        plot_heatmap(corr["spearman"], "Spearman correlation", out / "correlation_spearman.png")
    lines.append(f"Feature pairs with |r| >= {corr['threshold']}: {len(corr['high_pairs'])}")

    # 3 imbalance
    bal = A.class_balance(df["kmeans_label"])
    save_csv(bal["counts"].rename("Students").rename_axis("Cluster").reset_index(), out / "class_balance.csv")
    lines.append(f"Cluster sizes: {bal['counts'].to_dict()}  (imbalance ratio {bal['imbalance_ratio']:.2f})")

    # 7 classifiers under each imbalance mode
    frames, notes = [], []
    for mode in ("none", "class_weight", "smote"):
        res = A.compare_classifiers(prep["X_scaled"], df["kmeans_label"], cv=CV_FOLDS, balance=mode, repeats=CV_REPEATS)
        t = res["table"].copy()
        t.insert(0, "Balance", res["balance_used"])
        frames.append(t)
        notes += res["notes"]
    comp = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Balance", "Model"])
    save_csv(comp, out / "classifier_comparison.csv")
    if HAS_MPL:
        plot_classifiers(comp, out / "classifier_comparison.png")
    best = comp.sort_values("F1", ascending=False).iloc[0]
    lines.append(f"Best classifier: {best['Model']} ({best['Balance']}) F1={best['F1']:.3f}, accuracy={best['Accuracy']:.3f}")
    lines += [f"Note: {n}" for n in dict.fromkeys(notes)]

    # 8 SHAP
    expl = A.explain_model(prep["X_scaled"], df["kmeans_label"], prep["available_cols"],
                           class_names=[f"cluster {c}" for c in np.unique(df["kmeans_label"])])
    save_csv(expl["importance"], out / "shap_importance.csv")
    if HAS_MPL:
        plot_importance(expl["importance"], expl["method"], out / "shap_importance.png")
    lines += [f"Explanation method: {expl['method']}",
              "Top features: " + ", ".join(expl["importance"]["Feature"].head(3))]
    lines.append("Caution: the cluster labels come from K-Means on the same features, so high "
                 "classifier scores show the clusters are learnable, not independent prediction.")

    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join("  " + l for l in lines))


def main():
    if not HAS_MPL:
        print("matplotlib is not installed: tables will be saved but not plots.\n"
              "Run  pip install matplotlib  and re-run for the PNG plots.")
    warnings.filterwarnings("ignore")
    for name, path in DATASETS.items():
        if not Path(path).exists():
            print(f"Skipping {name}: {path} not found in this folder.")
            continue
        run_one(name, path)
    print(f"\nDone. Open the '{OUT_DIR}' folder.")


if __name__ == "__main__":
    sys.exit(main())
