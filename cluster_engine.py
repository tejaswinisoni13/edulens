"""
cluster_engine.py - the machine-learning part of the EduLens "Advanced Cluster Analysis" page.

It takes the small student-level OULAD file made by oulad_prep.py and:
    1. picks outcome-independent engagement / academic features and scales them,
    2. fits K-Means, Agglomerative (Ward) and DBSCAN,
    3. calculates Silhouette, Davies-Bouldin, Calinski-Harabasz and K-Means inertia (WCSS) for real,
    4. reduces the data to 2 dimensions with PCA for plotting,
    5. profiles every group and labels it High-performing / Moderate / Potentially at-risk
       ONLY from the group's real feature values,
    6. compares the groups with the ACTUAL dataset outcome (final_result) as an outside check.

Nothing here is hard-coded or invented: every score in the result comes from the data you pass in.

IMPORTANT (also shown on the page):
    Clustering finds groups of similar students. It does NOT predict dropout. final_result is never
    used as an input; it is only used afterwards to see how the groups line up with what really happened.

This file has no Streamlit code, so it can be tested on its own:
    python cluster_engine.py                       # uses data/oulad_processed/oulad_student_level.parquet
    python cluster_engine.py path/to/file.parquet
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    pairwise_distances_argmin,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
K_RANGE = list(range(2, 9))          # K-Means is tried for K = 2 ... 8
SILHOUETTE_SAMPLE = 8000             # silhouette is O(n^2): one fixed random sample, same for every algorithm
AGGLO_SAMPLE = 4000                  # Ward linkage needs an n x n distance table: fit on a sample, then assign the rest
MIN_STUDENTS = 50
TIER_THRESHOLD = 0.25                # a group is "high"/"low" if its index is at least this many SD from average
DBSCAN_EPS_PERCENTILES = [60, 75, 85, 92, 97]   # eps candidates come from the k-distance curve
DBSCAN_REFERENCE_PERCENTILE = 85
DBSCAN_MAX_NOISE = 30.0              # % noise above which DBSCAN is not considered usable
DBSCAN_MIN_CLUSTER_SHARE = 1.0       # % of clustered students the 2nd largest cluster must hold
OUTCOME_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]

# Columns that sit too close to the real outcome - never allowed as clustering inputs.
OUTCOME_RELATED_COLUMNS = {"final_result", "unregistered", "date_unregistration", "exam_score",
                           "n_assessments_submitted", "submission_rate"}

FEATURE_LABELS = {
    "total_clicks": "Total clicks",
    "active_days": "Active days",
    "active_weeks": "Active weeks",
    "clicks_per_active_day": "Clicks per active day",
    "clicks_first_4_weeks": "Clicks in first 4 weeks",
    "n_activity_types": "Activity types used",
    "clicks_forumng": "Forum clicks",
    "weighted_score": "Weighted coursework score",
    "n_late_submissions": "Late submissions",
}
# heavily right-skewed counts: log(1 + x) is applied before scaling so a few very busy students
# do not dominate the distance calculation
LOG_FEATURES = {"total_clicks", "clicks_first_4_weeks", "clicks_forumng"}

_ENGAGEMENT = ["total_clicks", "active_days", "active_weeks", "clicks_per_active_day",
               "clicks_first_4_weeks", "n_activity_types", "clicks_forumng"]
FEATURE_SETS = {
    "combined": {
        "title": "Engagement + academic performance",
        "features": _ENGAGEMENT + ["weighted_score", "n_late_submissions"],
        "index_features": ["weighted_score", "total_clicks", "active_days", "active_weeks"],
        "tiers": ("High-performing", "Moderate", "Potentially at-risk"),
        "note": "Only students with at least one click record AND at least one scored coursework item "
                "can be grouped on these features.",
    },
    "engagement": {
        "title": "Engagement only",
        "features": list(_ENGAGEMENT),
        "index_features": ["total_clicks", "active_days", "active_weeks"],
        "tiers": ("High engagement", "Moderate engagement", "Low engagement"),
        "note": "Every student with at least one click record can be grouped. Marks are not used, so "
                "groups describe engagement only, not performance.",
    },
}

ALGO_KMEANS, ALGO_AGGLO, ALGO_DBSCAN = "K-Means", "Agglomerative (Ward)", "DBSCAN"
ALGORITHMS = [ALGO_KMEANS, ALGO_AGGLO, ALGO_DBSCAN]


def _noop(p, t):
    return None


# ----------------------------------------------------------------------------------------------
# Preparation: choose rows + features, log-transform skewed counts, scale
# ----------------------------------------------------------------------------------------------
def prepare(df: pd.DataFrame, feature_set: str = "combined") -> dict:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{feature_set}'. Choose from: {', '.join(FEATURE_SETS)}.")
    spec = FEATURE_SETS[feature_set]
    feats = list(spec["features"])
    needed = feats + ["has_vle_record", "final_result", "student_key"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("The dataset is missing column(s): " + ", ".join(missing)
                         + ". Re-run oulad_prep.py to rebuild the processed file.")
    leaked = sorted(set(feats) & OUTCOME_RELATED_COLUMNS)
    if leaked:
        raise ValueError("Outcome-related column(s) cannot be clustering inputs: " + ", ".join(leaked))

    X_all = df[feats].apply(pd.to_numeric, errors="coerce").astype("float64")
    has_vle = df["has_vle_record"].astype(bool)
    eligible = X_all.notna().all(axis=1) & has_vle
    n_eligible = int(eligible.sum())
    if n_eligible < MIN_STUDENTS:
        raise ValueError(f"Only {n_eligible} students have all the needed values; at least {MIN_STUDENTS} "
                         f"are required for clustering.")

    X_raw = X_all[eligible].reset_index(drop=True)
    X_t = X_raw.copy()
    for c in feats:
        if c in LOG_FEATURES:
            X_t[c] = np.log1p(X_t[c])
    scaler = StandardScaler()
    Z = scaler.fit_transform(X_t)

    idx_cols = [feats.index(c) for c in spec["index_features"]]
    index_score = Z[:, idx_cols].mean(axis=1)

    # students that could not be grouped, and why (reported honestly on the page)
    rest = df[~eligible]
    reasons = []
    for pos in rest.index:
        if not bool(has_vle.loc[pos]):
            reasons.append("No click record in the learning platform")
        else:
            absent = [FEATURE_LABELS[c] for c in feats if pd.isna(X_all.at[pos, c])]
            reasons.append("No value for: " + ", ".join(absent))
    nc = pd.DataFrame({"reason": reasons, "final_result": rest["final_result"].astype(str).to_numpy()})
    if len(nc):
        nc_tab = (nc.groupby(["reason", "final_result"]).size().unstack(fill_value=0)
                  .reindex(columns=OUTCOME_ORDER, fill_value=0))
        nc_tab.insert(0, "students", nc_tab.sum(axis=1))
        nc_tab = nc_tab.sort_values("students", ascending=False).reset_index()
    else:
        nc_tab = pd.DataFrame(columns=["reason", "students"] + OUTCOME_ORDER)

    return {
        "spec": spec, "features": feats, "X_raw": X_raw, "Z": Z, "scaler": scaler,
        "index_score": index_score, "eligible_pos": df.index[eligible],
        "student_key": df.loc[eligible, "student_key"].astype(str).to_numpy(),
        "final_result": df.loc[eligible, "final_result"].astype(str).to_numpy(),
        "not_clustered": nc_tab, "n_total": int(len(df)), "n_eligible": n_eligible,
    }


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def evaluate_labels(Z, labels, sil_idx, wcss=None) -> dict:
    """Silhouette (on the shared sample), Davies-Bouldin and Calinski-Harabasz. Noise (-1) is ignored."""
    labels = np.asarray(labels)
    mask = labels >= 0
    n_clusters = int(len(set(labels[mask].tolist())))
    out = {"n_clusters": n_clusters, "noise_pct": float((~mask).mean() * 100),
           "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan,
           "wcss": np.nan if wcss is None else float(wcss)}
    if n_clusters >= 2 and int(mask.sum()) > n_clusters:
        Zm, lm = Z[mask], labels[mask]
        out["davies_bouldin"] = float(davies_bouldin_score(Zm, lm))
        out["calinski_harabasz"] = float(calinski_harabasz_score(Zm, lm))
        si = sil_idx[mask[sil_idx]]
        if len(set(labels[si].tolist())) >= 2:
            out["silhouette"] = float(silhouette_score(Z[si], labels[si]))
    return out


def describe_silhouette(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "not defined"
    if v >= 0.70:
        return "strong structure"
    if v >= 0.50:
        return "reasonable structure"
    if v >= 0.25:
        return "weak structure (groups overlap a lot)"
    return "very weak structure (almost no real separation)"


# ----------------------------------------------------------------------------------------------
# K-Means
# ----------------------------------------------------------------------------------------------
def _elbow_k(ks, wcss) -> int:
    """Elbow = point furthest below the straight line joining the first and last WCSS values."""
    x = (np.array(ks, float) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(wcss, float) - wcss[-1]) / (wcss[0] - wcss[-1])
    gap = (1 - x) - y
    return int(ks[int(np.argmax(gap))])


def kmeans_sweep(Z, sil_idx, progress=_noop):
    rows, fits = [], {}
    for i, k in enumerate(K_RANGE):
        progress(10 + int(30 * i / len(K_RANGE)), f"K-Means with K = {k} ...")
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        m = evaluate_labels(Z, km.labels_, sil_idx, wcss=km.inertia_)
        rows.append({"K": k, "Silhouette": m["silhouette"], "Davies-Bouldin": m["davies_bouldin"],
                     "Calinski-Harabasz": m["calinski_harabasz"], "WCSS (inertia)": m["wcss"]})
        fits[k] = km
    tab = pd.DataFrame(rows)
    ranks = pd.DataFrame({
        "sil": tab["Silhouette"].rank(ascending=False, method="min"),
        "db": tab["Davies-Bouldin"].rank(ascending=True, method="min"),
        "ch": tab["Calinski-Harabasz"].rank(ascending=False, method="min"),
    })
    tab["Mean rank"] = ranks.mean(axis=1)
    # lowest mean rank wins; a tie goes to the smaller K (simpler model)
    best = tab.sort_values(["Mean rank", "K"]).iloc[0]
    suggested = int(best["K"])
    votes = {
        "Silhouette": int(tab.loc[tab["Silhouette"].idxmax(), "K"]),
        "Davies-Bouldin": int(tab.loc[tab["Davies-Bouldin"].idxmin(), "K"]),
        "Calinski-Harabasz": int(tab.loc[tab["Calinski-Harabasz"].idxmax(), "K"]),
    }
    elbow = _elbow_k(tab["K"].tolist(), tab["WCSS (inertia)"].tolist())
    return tab, fits, suggested, elbow, votes


# ----------------------------------------------------------------------------------------------
# Agglomerative (Ward) - fitted on a sample, remaining students go to the nearest group centre
# ----------------------------------------------------------------------------------------------
def run_agglomerative(Z, k, rng):
    n = len(Z)
    m = min(AGGLO_SAMPLE, n)
    pos = rng.choice(n, m, replace=False) if m < n else np.arange(n)
    L = linkage(Z[pos], method="ward")
    sample_labels = fcluster(L, t=k, criterion="maxclust") - 1
    ids = np.unique(sample_labels)
    centres = np.vstack([Z[pos][sample_labels == c].mean(axis=0) for c in ids])
    labels = pairwise_distances_argmin(Z, centres)
    d = dendrogram(L, truncate_mode="lastp", p=min(24, m), no_plot=True)
    cut = float((L[-k, 2] + L[-(k - 1), 2]) / 2) if k >= 2 and len(L) >= k else None
    return labels, {"icoord": d["icoord"], "dcoord": d["dcoord"], "leaves": d["ivl"],
                    "cut_height": cut, "sample_size": int(m)}


# ----------------------------------------------------------------------------------------------
# DBSCAN
# ----------------------------------------------------------------------------------------------
def run_dbscan(Z, sil_idx, progress=_noop):
    min_samples = 2 * Z.shape[1]                    # common rule of thumb: 2 x number of features
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Z)
    kdist = np.sort(nn.kneighbors(Z)[0][:, -1])
    trials, fits = [], {}
    for i, pct in enumerate(DBSCAN_EPS_PERCENTILES):
        eps = float(np.percentile(kdist, pct))
        progress(70 + int(18 * i / len(DBSCAN_EPS_PERCENTILES)), f"DBSCAN with eps = {eps:.2f} ...")
        t0 = time.time()
        lab = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(Z)
        mask = lab >= 0
        counts = np.bincount(lab[mask]) if mask.any() else np.array([], int)
        n_cl = int(len(counts))
        shares = np.sort(counts)[::-1] / max(int(mask.sum()), 1) * 100 if n_cl else np.array([])
        valid = bool(n_cl >= 2 and shares[1] >= DBSCAN_MIN_CLUSTER_SHARE
                     and (~mask).mean() * 100 <= DBSCAN_MAX_NOISE)
        met = evaluate_labels(Z, lab, sil_idx) if valid else None
        trials.append({"eps percentile": pct, "eps": round(eps, 3), "clusters found": n_cl,
                       "noise %": round(float((~mask).mean() * 100), 1),
                       "largest cluster %": round(float(shares[0]), 1) if n_cl else 0.0,
                       "2nd largest %": round(float(shares[1]), 1) if n_cl >= 2 else 0.0,
                       "usable": valid, "Silhouette": met["silhouette"] if met else np.nan,
                       "seconds": round(time.time() - t0, 1)})
        fits[pct] = lab
    tab = pd.DataFrame(trials)
    usable = tab[tab["usable"]]
    if len(usable):
        chosen = int(usable.sort_values("Silhouette", ascending=False).iloc[0]["eps percentile"])
        suitable, reason = True, ("DBSCAN found separate dense groups at the chosen eps (see the trials "
                                  "table); its scores ignore the noise points.")
    else:
        chosen = DBSCAN_REFERENCE_PERCENTILE
        row = tab[tab["eps percentile"] == chosen].iloc[0]
        suitable = False
        if row["clusters found"] <= 1:
            reason = ("DBSCAN joined almost all students into one dense group "
                      f"(noise {row['noise %']}%). Student behaviour here is a smooth continuum with no "
                      "gaps between groups, which is exactly the situation DBSCAN cannot split.")
        else:
            reason = ("DBSCAN only produced tiny or very noisy clusters at every eps tried, so it gives "
                      "no useful grouping for this data.")
    return fits[chosen], {"trials": tab, "chosen_percentile": chosen, "suitable": suitable,
                          "reason": reason, "min_samples": int(min_samples),
                          "eps": float(tab[tab["eps percentile"] == chosen].iloc[0]["eps"]),
                          "kdist": kdist[:: max(1, len(kdist) // 400)].tolist()}


# ----------------------------------------------------------------------------------------------
# Cluster ordering, tiers, profiles
# ----------------------------------------------------------------------------------------------
def relabel_by_index(labels, index_score):
    """Cluster 0 = highest average index (best engagement/performance). Noise stays -1."""
    labels = np.asarray(labels)
    ids = [c for c in np.unique(labels) if c >= 0]
    order = sorted(ids, key=lambda c: -float(index_score[labels == c].mean()))
    mapping = {old: new for new, old in enumerate(order)}
    out = np.array([mapping.get(int(c), -1) for c in labels])
    return out


def cluster_name(cid: int) -> str:
    return "Noise" if cid < 0 else f"Cluster {cid + 1}"


def tier_for(index_mean: float, tiers) -> str:
    if index_mean >= TIER_THRESHOLD:
        return tiers[0]
    if index_mean <= -TIER_THRESHOLD:
        return tiers[2]
    return tiers[1]


def _describe(zrow: pd.Series, thresh: float = 0.3) -> str:
    hi = zrow[zrow >= thresh].sort_values(ascending=False).head(3)
    lo = zrow[zrow <= -thresh].sort_values().head(3)
    parts = []
    if len(hi):
        parts.append("Above the class average: " + ", ".join(
            f"{FEATURE_LABELS[f]} ({v:+.1f} SD)" for f, v in hi.items()))
    if len(lo):
        parts.append("Below the class average: " + ", ".join(
            f"{FEATURE_LABELS[f]} ({v:+.1f} SD)" for f, v in lo.items()))
    return ". ".join(parts) + "." if parts else "Close to the class average on every feature."


def profile_algorithm(prep, labels, algo):
    feats, Z, X_raw = prep["features"], prep["Z"], prep["X_raw"]
    index_score, tiers = prep["index_score"], prep["spec"]["tiers"]
    ids = [c for c in np.unique(labels) if c >= 0]
    n = len(labels)
    rows, zrows, raw_mean, raw_med = [], {}, {}, {}
    for c in ids + ([-1] if (labels < 0).any() else []):
        m = labels == c
        name = cluster_name(c)
        if c >= 0:
            im = float(index_score[m].mean())
            tier = tier_for(im, tiers)
            z = pd.Series(Z[m].mean(axis=0), index=feats)
            desc = _describe(z)
        else:
            im, tier = np.nan, "Not grouped (noise)"
            z = pd.Series(Z[m].mean(axis=0), index=feats)
            desc = "Students DBSCAN could not place in any dense group."
        zrows[name] = z
        raw_mean[name] = X_raw[m].mean()
        raw_med[name] = X_raw[m].median()
        rows.append({"cluster": name, "cluster_id": int(c), "tier": tier, "index": im,
                     "students": int(m.sum()), "share_pct": float(m.mean() * 100), "description": desc})
    table = pd.DataFrame(rows)
    # real outcome check (never used to build the clusters)
    fr = pd.Series(prep["final_result"])
    names = pd.Series([cluster_name(int(c)) for c in labels])
    counts = pd.crosstab(names, fr).reindex(columns=OUTCOME_ORDER, fill_value=0)
    counts = counts.reindex(table["cluster"])
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    out = {"table": table, "profile_z": pd.DataFrame(zrows).T,
           "profile_mean": pd.DataFrame(raw_mean).T, "profile_median": pd.DataFrame(raw_med).T,
           "outcome_counts": counts, "outcome_pct": pct}
    # how well groups line up with real outcomes (external check; noise ignored)
    ok = labels >= 0
    if len(ids) >= 2 and ok.sum() > 10:
        out["nmi_vs_outcome"] = float(normalized_mutual_info_score(fr[ok], labels[ok]))
        out["ari_vs_outcome"] = float(adjusted_rand_score(fr[ok], labels[ok]))
    else:
        out["nmi_vs_outcome"] = out["ari_vs_outcome"] = np.nan
    return out


# ----------------------------------------------------------------------------------------------
# Verdict: which algorithm did better, and why
# ----------------------------------------------------------------------------------------------
def make_verdict(comp: pd.DataFrame, dbscan_info: dict, k_used: int) -> dict:
    ok = comp[comp["Status"] == "Compared"].copy()
    caveat = ("Silhouette, Davies-Bouldin and Calinski-Harabasz all reward compact, round groups, so "
              "they naturally favour K-Means and Ward over DBSCAN. DBSCAN's scores, when shown, leave out "
              "its noise points, so they are not a like-for-like comparison.")
    if ok.empty:
        return {"winner": None, "text": "No algorithm produced a usable grouping.", "caveat": caveat,
                "weak_structure": True}
    r = pd.DataFrame({
        "sil": ok["Silhouette"].rank(ascending=False, method="min"),
        "db": ok["Davies-Bouldin"].rank(ascending=True, method="min"),
        "ch": ok["Calinski-Harabasz"].rank(ascending=False, method="min"),
    })
    ok["rank"] = r.mean(axis=1)
    ok["order"] = ok["Algorithm"].map({a: i for i, a in enumerate(ALGORITHMS)})
    best = ok.sort_values(["rank", "order"]).iloc[0]            # a tie goes to the simpler/faster K-Means
    winner = str(best["Algorithm"])
    wins = []
    for col, better in [("Silhouette", "max"), ("Davies-Bouldin", "min"), ("Calinski-Harabasz", "max")]:
        v = ok[col]
        top = ok.loc[v.idxmax() if better == "max" else v.idxmin(), "Algorithm"]
        wins.append(f"{col}: {top} ({ok.set_index('Algorithm').loc[top, col]:.3f})")
    sil_best = float(ok["Silhouette"].max())
    ordered = ok.sort_values(["rank", "order"])
    tie = False
    if len(ordered) >= 2:
        a, b = ordered.iloc[0], ordered.iloc[1]
        tie = bool(abs(a["Silhouette"] - b["Silhouette"]) < 0.02
                   and abs(a["Davies-Bouldin"] - b["Davies-Bouldin"]) / max(a["Davies-Bouldin"], 1e-9) < 0.05
                   and abs(a["Calinski-Harabasz"] - b["Calinski-Harabasz"]) / max(a["Calinski-Harabasz"], 1e-9) < 0.05)
    text = (f"{winner} ranked first at K = {k_used} (best average rank over the three scores). "
            f"Best per score - " + "; ".join(wins) + ". ")
    if tie:
        text += (f"The two best algorithms are practically tied (scores within 2% / 5%), so the difference "
                 f"is too small to matter; K-Means is simpler to explain, faster, and gives the WCSS value. ")
    if not dbscan_info["suitable"]:
        text += "DBSCAN was not compared because it is not suitable for this data: " + dbscan_info["reason"] + " "
    text += (f"The best silhouette is {sil_best:.2f}, which means {describe_silhouette(sil_best)}.")
    return {"winner": winner, "text": text, "caveat": caveat, "weak_structure": sil_best < 0.5, "tie": tie}


# ----------------------------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------------------------
def run_analysis(df: pd.DataFrame, feature_set: str = "combined", k: Optional[int] = None,
                 progress: Callable = _noop) -> dict:
    t0 = time.time()
    rng = np.random.RandomState(RANDOM_STATE)
    progress(2, "Preparing and scaling features ...")
    prep = prepare(df, feature_set)
    Z, n = prep["Z"], len(prep["Z"])
    sil_idx = np.sort(rng.choice(n, min(SILHOUETTE_SAMPLE, n), replace=False))

    k_tab, km_fits, suggested, elbow, votes = kmeans_sweep(Z, sil_idx, progress)
    k_used = int(k) if k is not None else suggested
    if k_used not in km_fits:
        raise ValueError(f"K must be between {K_RANGE[0]} and {K_RANGE[-1]}.")
    index_score = prep["index_score"]

    algos, timings = {}, {}
    # --- K-Means
    t = time.time()
    km = km_fits[k_used]
    lab_km = relabel_by_index(km.labels_, index_score)
    met_km = evaluate_labels(Z, lab_km, sil_idx, wcss=km.inertia_)
    timings[ALGO_KMEANS] = time.time() - t
    algos[ALGO_KMEANS] = (lab_km, met_km)

    # --- Agglomerative
    progress(45, "Agglomerative (Ward) clustering ...")
    t = time.time()
    lab_ag_raw, dendro = run_agglomerative(Z, k_used, rng)
    lab_ag = relabel_by_index(lab_ag_raw, index_score)
    met_ag = evaluate_labels(Z, lab_ag, sil_idx)
    timings[ALGO_AGGLO] = time.time() - t
    algos[ALGO_AGGLO] = (lab_ag, met_ag)

    # --- DBSCAN
    progress(68, "Checking whether DBSCAN suits this data ...")
    t = time.time()
    lab_db_raw, db_info = run_dbscan(Z, sil_idx, progress)
    lab_db = relabel_by_index(lab_db_raw, index_score)
    met_db = evaluate_labels(Z, lab_db, sil_idx) if db_info["suitable"] else {
        **evaluate_labels(Z, lab_db, sil_idx), "silhouette": np.nan, "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan}
    timings[ALGO_DBSCAN] = time.time() - t
    algos[ALGO_DBSCAN] = (lab_db, met_db)

    progress(90, "Profiling groups and checking against real outcomes ...")
    comp_rows, results = [], {}
    for name in ALGORITHMS:
        lab, met = algos[name]
        results[name] = {"labels": lab, "metrics": met, **profile_algorithm(prep, lab, name)}
        status = "Compared"
        if name == ALGO_DBSCAN and not db_info["suitable"]:
            status = "Not suitable"
        comp_rows.append({
            "Algorithm": name, "Clusters found": met["n_clusters"],
            "Noise %": met["noise_pct"] if name == ALGO_DBSCAN else 0.0,
            "Silhouette": met["silhouette"], "Davies-Bouldin": met["davies_bouldin"],
            "Calinski-Harabasz": met["calinski_harabasz"],
            "WCSS (inertia)": met["wcss"] if name == ALGO_KMEANS else np.nan,
            "Time (s)": round(timings[name], 1), "Status": status})
    comp = pd.DataFrame(comp_rows)
    verdict = make_verdict(comp, db_info, k_used)

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    xy = pca.transform(Z)
    loadings = pd.DataFrame(pca.components_.T, index=prep["features"], columns=["PC1", "PC2"])

    students = pd.DataFrame({
        "student_key": prep["student_key"],
        "final_result": prep["final_result"],
        "index_score": index_score,
        "PC1": xy[:, 0], "PC2": xy[:, 1],
    })
    for name, tag in [(ALGO_KMEANS, "kmeans"), (ALGO_AGGLO, "agglomerative"), (ALGO_DBSCAN, "dbscan")]:
        lab = results[name]["labels"]
        tier_map = dict(zip(results[name]["table"]["cluster_id"], results[name]["table"]["tier"]))
        students[f"{tag}_cluster"] = [cluster_name(int(c)) for c in lab]
        students[f"{tag}_tier"] = [tier_map[int(c)] for c in lab]
        if name == ALGO_DBSCAN and not db_info["suitable"]:
            students[f"{tag}_tier"] = "Not applicable (DBSCAN not suitable)"
    students = students.set_index("student_key")

    ari_agree = float(adjusted_rand_score(lab_km, lab_ag))
    progress(100, "Done.")
    return {
        "feature_set": feature_set, "title": prep["spec"]["title"], "note": prep["spec"]["note"],
        "features": prep["features"], "feature_labels": {c: FEATURE_LABELS[c] for c in prep["features"]},
        "log_features": sorted(set(prep["features"]) & LOG_FEATURES),
        "index_features": prep["spec"]["index_features"], "tiers": prep["spec"]["tiers"],
        "n_total": prep["n_total"], "n_eligible": prep["n_eligible"],
        "not_clustered": prep["not_clustered"],
        "k_table": k_tab, "suggested_k": suggested, "elbow_k": elbow, "k_votes": votes, "k_used": k_used,
        "comparison": comp, "verdict": verdict, "dbscan": db_info, "dendrogram": dendro,
        "algorithms": results, "students": students,
        "pca": {"explained": pca.explained_variance_ratio_.tolist(),
                "total_explained": float(pca.explained_variance_ratio_.sum()), "loadings": loadings},
        "agreement_ari_kmeans_vs_agglo": ari_agree,
        "outcome_check": pd.DataFrame([
            {"Algorithm": a, "NMI vs real outcome": results[a]["nmi_vs_outcome"],
             "ARI vs real outcome": results[a]["ari_vs_outcome"]} for a in ALGORITHMS]),
        "settings": {
            "random_state": RANDOM_STATE, "silhouette_sample": int(len(sil_idx)),
            "agglomerative_fit_sample": dendro["sample_size"], "dbscan_min_samples": db_info["min_samples"],
            "dbscan_eps": db_info["eps"], "tier_threshold_sd": TIER_THRESHOLD,
            "scaler": "StandardScaler (mean 0, standard deviation 1)",
            "kmeans": f"n_init=10, random_state={RANDOM_STATE}, K tried: {K_RANGE[0]}-{K_RANGE[-1]}",
        },
        "seconds": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/oulad_processed/oulad_student_level.parquet"
    data = pd.read_parquet(path)
    for fs in FEATURE_SETS:
        R = run_analysis(data, fs, progress=lambda p, t: print(f"  [{p:3d}%] {t}", flush=True))
        print(f"\n=== {R['title']}: {R['n_eligible']:,} of {R['n_total']:,} students grouped "
              f"({R['seconds']}s), K = {R['k_used']} ===")
        print(R["k_table"].round(3).to_string(index=False))
        print(R["comparison"].round(3).to_string(index=False))
        print(R["verdict"]["text"])
        print(R["algorithms"][ALGO_KMEANS]["table"][["cluster", "tier", "students", "share_pct"]].round(1).to_string(index=False))
