"""
Three robustness checks for the Mtech data. No mentor input needed.

    python robustness_checks.py

1. ROW 159: Roll Number 159 has CGPA 9.11 while the class is at 66-93, so it is
   probably a typo for 91.1. We do not change the data silently. Instead we compare:
       as-is      : the file exactly as given
       removed    : row 159 dropped
       corrected  : CGPA set to 91.1 (a hypothesis, not a confirmed fact)
   If the three give about the same clusters and scores, the typo does not matter.

2. REDUNDANT FEATURES: drop one feature from every strongly correlated pair
   (|r| >= 0.7) and see whether the clusters get clearer.
   Caution: Silhouette / DBI / CH on different feature sets are not strictly
   comparable, so read them as hints, not as proof.

3. STABILITY: for K = 2, 3, 4, how much do the clusters change when a few students
   are left out? Measured with ARI (1.0 = identical grouping, ~0 = unrelated).
   Two tests: leave one student out, and keep a random 90% of students (20 times).
   A K whose clusters fall apart when one student is removed is a poor choice.

Results go to  outputs/robustness/ .
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import analysis as A
import pipeline as P

CSV = "Mtechlabeldataset_sample.csv"
ROLL_COL, ROLL_ID, BAD_COL, FIXED_VALUE = "Roll Number", 159, "CGPA(%)", 91.1
K = 2                       # same K as run_backend.py; change both together
CV_FOLDS, CV_REPEATS = 5, 5
CORR_THRESHOLD = 0.7
OUT = Path("outputs") / "robustness"


def summarise(label, raw, k=K):
    """Cluster one version of the data and return a metrics row plus the labelled frame."""
    prep = P.preprocess(raw)
    df, _, m = P.run_kmeans(prep, k)
    comp = A.compare_classifiers(prep["X_scaled"], df["kmeans_label"], cv=CV_FOLDS,
                                 balance="class_weight", repeats=CV_REPEATS)
    best = comp["table"].iloc[0]
    row = {"Version": label, "Students": len(df), "Features": len(prep["available_cols"]),
           "Silhouette": m["silhouette"], "Davies-Bouldin": m["davies_bouldin"],
           "Calinski-Harabasz": m["calinski_harabasz"],
           "Cluster sizes": str(sorted(df["cluster"].value_counts().to_dict().items())),
           "Best classifier": best["Model"], "Best F1": best["F1"], "Best F1 (std)": best["F1 (std)"]}
    return row, df, prep


def row159_check(raw, lines):
    idx = raw.index[raw[ROLL_COL] == ROLL_ID]
    if len(idx) != 1:
        lines.append(f"Row check skipped: Roll Number {ROLL_ID} not found exactly once.")
        return
    i = idx[0]
    lines.append(f"Roll Number {ROLL_ID}: {BAD_COL} = {raw.loc[i, BAD_COL]} "
                 f"(class median {raw[BAD_COL].median():.1f}, min of the others {raw.drop(i)[BAD_COL].min():.1f})")

    as_is = raw.copy()
    removed = raw.drop(index=i).reset_index(drop=True)
    corrected = raw.copy()
    corrected.loc[i, BAD_COL] = FIXED_VALUE

    r1, d1, p1 = summarise("as-is (CGPA 9.11)", as_is)
    r2, d2, _ = summarise("row removed", removed)
    r3, d3, _ = summarise(f"corrected (CGPA {FIXED_VALUE})", corrected)
    table = pd.DataFrame([r1, r2, r3])

    # how the pipeline's own clipping treated the bad value
    pos = list(d1[P.get_id_column(d1)]).index(ROLL_ID)
    lines.append(f"After the pipeline's 1st/99th percentile clipping, the as-is CGPA became {d1.iloc[pos][BAD_COL]:.1f}.")

    # label agreement on the students present in all versions (ARI ignores label numbering)
    ids = P.get_id_column(d1)
    common = d2[ids].tolist()
    a = d1.set_index(ids).loc[common, "kmeans_label"].to_numpy()
    b = d2.set_index(ids).loc[common, "kmeans_label"].to_numpy()
    c = d3.set_index(ids).loc[common, "kmeans_label"].to_numpy()
    table["Agreement with as-is (ARI)"] = [1.0, adjusted_rand_score(a, b), adjusted_rand_score(a, c)]
    tier_as_is = d1.set_index(ids).loc[ROLL_ID, "cluster"]
    tier_fixed = d3.set_index(ids).loc[ROLL_ID, "cluster"]
    lines.append(f"Roll {ROLL_ID} lands in tier '{tier_as_is}' as-is and '{tier_fixed}' when corrected.")
    table.to_csv(OUT / "row159_comparison.csv", index=False, encoding="utf-8-sig")
    lines.append("")
    lines.append(table.round(3).to_string(index=False))
    return table


def pick_redundant(raw, features, threshold):
    """Greedy: while a pair has |r| >= threshold, drop the feature with the larger mean |r| to the others."""
    data = raw[features].apply(pd.to_numeric, errors="coerce")
    corr = data.corr().abs()
    keep = list(features)
    dropped = []
    while True:
        sub = corr.loc[keep, keep].to_numpy().copy()
        np.fill_diagonal(sub, 0)
        if sub.max() < threshold or len(keep) <= 3:
            break
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        mean_i, mean_j = sub[i].mean(), sub[j].mean()
        drop = keep[i] if mean_i >= mean_j else keep[j]
        dropped.append((drop, keep[i] if drop == keep[j] else keep[j], float(sub[i, j])))
        keep.remove(drop)
    return keep, dropped


def redundant_features_check(raw, lines):
    feats = [c for c in P.MTECH_FEATURE_COLS if c in P.clean_columns(raw).columns]
    keep, dropped = pick_redundant(P.clean_columns(raw), feats, CORR_THRESHOLD)
    lines.append(f"Dropped as redundant (|r| >= {CORR_THRESHOLD}): "
                 + ("; ".join(f"{d} (r={r:.2f} with {w})" for d, w, r in dropped) or "none"))
    cleaned = P.clean_columns(raw)
    reduced = cleaned.drop(columns=[d for d, _, _ in dropped])

    rows = []
    for label, data in (("all features", cleaned), ("redundant features removed", reduced)):
        for k in (2, 3, 4):
            r, _, _ = summarise(label, data, k)
            r["K"] = k
            rows.append(r)
    table = pd.DataFrame(rows)[["Version", "K", "Features", "Silhouette", "Davies-Bouldin",
                                "Calinski-Harabasz", "Best classifier", "Best F1", "Best F1 (std)"]]
    table.to_csv(OUT / "redundant_features_comparison.csv", index=False, encoding="utf-8-sig")
    lines.append("")
    lines.append(table.round(3).to_string(index=False))
    lines.append("")
    lines.append("Note: scores from different feature sets live in different spaces, so treat "
                 "the comparison as a hint only.")


def _labels(df, k):
    prep = P.preprocess(df)
    out, _, _ = P.run_kmeans(prep, k)
    return out.set_index(P.get_id_column(out))["kmeans_label"]


def stability_check(name, csv_path, ks=(2, 3, 4), n_loo=40, n_sub=20):
    """ARI between the full-data clusters and clusters after leaving students out."""
    raw = P.clean_columns(pd.read_csv(csv_path))
    if P.get_id_column(raw) is None:                 # fixed IDs, so students stay matched after rows are removed
        raw.insert(0, "Student ID", range(1, len(raw) + 1))
    rng = np.random.RandomState(0)
    loo_rows = rng.choice(len(raw), min(n_loo, len(raw)), replace=False)
    rows = []
    for k in ks:
        base = _labels(raw, k)
        loo = []
        for i in loo_rows:
            lab = _labels(raw.drop(index=raw.index[i]), k)
            loo.append(adjusted_rand_score(base.loc[lab.index], lab))
        sub = []
        for seed in range(n_sub):
            lab = _labels(raw.sample(frac=0.9, random_state=seed), k)
            sub.append(adjusted_rand_score(base.loc[lab.index], lab))
        rows.append({"Dataset": name, "K": k,
                     "Leave-one-out ARI (mean)": np.mean(loo), "Leave-one-out ARI (min)": np.min(loo),
                     "90% subsample ARI (mean)": np.mean(sub), "90% subsample ARI (min)": np.min(sub)})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(CSV)
    lines = ["=== 1. Row 159 check ==="]
    row159_check(raw, lines)
    lines += ["", "=== 2. Redundant-feature check ==="]
    redundant_features_check(raw, lines)
    lines += ["", "=== 3. Cluster stability (ARI: 1.0 = same clusters, ~0 = unrelated) ==="]
    frames = [stability_check("mtech", CSV)]
    if Path("xAPI-Edu-Data_sample.csv").exists():
        frames.append(stability_check("xapi", "xAPI-Edu-Data_sample.csv"))
    stab = pd.concat(frames, ignore_index=True)
    stab.to_csv(OUT / "stability.csv", index=False, encoding="utf-8-sig")
    lines += [stab.round(2).to_string(index=False), "",
              "Stable clusters (ARI near 1) are a necessary sign of a good K, but not proof that the groups are meaningful."]
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved in {OUT}")


if __name__ == "__main__":
    main()
