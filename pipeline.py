"""
Shared data-preprocessing and K-Means pipeline for the Student Performance
Analytics Dashboard. Supports 'mtech', 'xapi', and 'synthetic' schemas.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler

RANDOM_STATE = 42
N_CLUSTERS = 2   # confirmed with mentor; K=2 gave the most stable clusters (see robustness_checks.py)
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler}

# Schema 1: Mtech-style academic dataset
MTECH_FEATURE_COLS = [
    "10th Score(%)",
    "12th Score(%)",
    "CGPA(%)",
    "AVG",
    "QUIZ Attempt",
    "Attendance",
    "Aim/Objective",
    "Prior Knowledge of subject",
    "Resource Visited",
    "No. of Replies Posted",
    "No. of views on forum",
]
QUIZ_COLS = ["QUIZ 1", "QUIZ 2", "QUIZ 3", "QUIZ 4", "QUIZ 5", "QUIZ 6"]

# Schema 2: xAPI-Edu-Data-style behavioral dataset
XAPI_NUMERIC_COLS = ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"]
XAPI_BINARY_MAP = {
    "StudentAbsenceDays": {"Under-7": 0, "Above-7": 1},
    "ParentAnsweringSurvey": {"No": 0, "Yes": 1},
    "ParentschoolSatisfaction": {"Bad": 0, "Good": 1},
}
XAPI_FEATURE_COLS = XAPI_NUMERIC_COLS + list(XAPI_BINARY_MAP.keys())

# Schema 3: Synthetic academic & behavioral dataset (1,200 student records)
SYNTHETIC_SUBJECT_COLS = [
    "Subject_1_Marks",
    "Subject_2_Marks",
    "Subject_3_Marks",
    "Subject_4_Marks",
    "Subject_5_Marks",
]
SYNTHETIC_ASSESSMENT_COLS = [
    "Midterm_Average",
    "Final_Exam_Average",
    "Assignment_Average",
    "Quiz_Average",
]
SYNTHETIC_ATTENDANCE_RAW_COLS = ["Total_Classes", "Classes_Attended"]
SYNTHETIC_ENGAGEMENT_NUM_COLS = [
    "Attendance_Percentage",
    "Previous_Semester_GPA",
    "Current_Semester_GPA",
    "Study_Hours_Per_Day",
    "Assignment_Completion_Percentage",
    "Previous_Backlogs",
]
SYNTHETIC_BINARY_MAP = {
    "Extra_Class_Attended": {"no": 0, "false": 0, "0": 0, "yes": 1, "true": 1, "1": 1},
    "Academic_Support": {"no": 0, "false": 0, "0": 0, "yes": 1, "true": 1, "1": 1},
}
SYNTHETIC_META_COLS = ["Course", "Semester"]
SYNTHETIC_EXCLUDED_CLUSTER_COLS = {
    "Student_ID",
    "Student ID",
    "Roll Number",
    "Performance_Category",
    "Dropout_Risk",
    "Course",
    "Semester",
    "Total_Classes",
    "Classes_Attended",
}
SYNTHETIC_FEATURE_COLS = (
    SYNTHETIC_SUBJECT_COLS
    + SYNTHETIC_ASSESSMENT_COLS
    + SYNTHETIC_ENGAGEMENT_NUM_COLS
    + list(SYNTHETIC_BINARY_MAP.keys())
)
SYNTHETIC_DETECTION_COLS = set(
    SYNTHETIC_SUBJECT_COLS
    + SYNTHETIC_ASSESSMENT_COLS
    + SYNTHETIC_ATTENDANCE_RAW_COLS
    + SYNTHETIC_ENGAGEMENT_NUM_COLS
    + list(SYNTHETIC_BINARY_MAP.keys())
    + ["Performance_Category", "Dropout_Risk"]
)

# Features where a HIGHER value is worse. They are flipped (1 - value) when the clusters are
# ranked into tiers, so that e.g. more absence days or backlogs lowers a cluster's score.
HIGHER_IS_WORSE = {"StudentAbsenceDays", "Previous_Backlogs"}

SCORE_LABELS = {
    "mtech": "Avg Academic Score",
    "xapi": "Avg Engagement Score",
    "synthetic": "Avg Subject Marks (/100)",
}

CLUSTER_COLORS = {
    "High-Performing": "#10b981",
    "Moderate": "#f59e0b",
    "At-Risk": "#ef4444",
}

RISK_LEVEL = {
    "High-Performing": "Low",
    "Moderate": "Medium",
    "At-Risk": "High",
}


def tier_names(n_clusters: int = N_CLUSTERS) -> list:
    if n_clusters <= 2:
        return ["High-Performing", "At-Risk"]
    return ["High-Performing", "Moderate", "At-Risk"]


def clean_columns(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if "Roll Number" in df.columns and "Student ID" not in df.columns:
        df = df.rename(columns={"Roll Number": "Student ID"})
    return df


def get_id_column(df: pd.DataFrame):
    for candidate in ("Student_ID", "Student ID", "Roll Number"):
        if candidate in df.columns:
            return candidate
    return None


def is_synthetic_dataset(df: pd.DataFrame) -> bool:
    """Return True only when the DataFrame clearly matches the synthetic academic schema."""
    cols = {str(c).replace("\ufeff", "").strip() for c in df.columns}
    hits = sum(c in cols for c in SYNTHETIC_DETECTION_COLS)
    has_key_academic = any(
        c in cols for c in SYNTHETIC_SUBJECT_COLS + ["Current_Semester_GPA", "Previous_Semester_GPA"]
    )
    has_key_attendance_or_risk = any(
        c in cols for c in ["Attendance_Percentage", "Classes_Attended", "Dropout_Risk", "Performance_Category"]
    )
    return hits >= 5 and has_key_academic and has_key_attendance_or_risk


def detect_dataset_type(df: pd.DataFrame):
    if is_synthetic_dataset(df):
        return "synthetic"
    mtech_hits = sum(c in df.columns for c in MTECH_FEATURE_COLS)
    xapi_hits = sum(c in df.columns for c in XAPI_NUMERIC_COLS + list(XAPI_BINARY_MAP.keys()))

    if mtech_hits >= 3 and mtech_hits >= xapi_hits:
        return "mtech"
    if xapi_hits >= 3:
        return "xapi"
    return None


def map_binary_series(series: pd.Series, mapping: dict) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    lower_map = {str(k).strip().lower(): float(v) for k, v in mapping.items()}

    def _convert(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
            fval = float(val)
            return fval if np.isfinite(fval) else np.nan
        s = str(val).strip().lower()
        if s in lower_map:
            return lower_map[s]
        try:
            fval = float(s)
            return fval if np.isfinite(fval) else np.nan
        except ValueError:
            return np.nan

    return series.map(_convert)


def validate_numeric_features(df: pd.DataFrame, feature_cols):
    df = df.copy()
    invalid_counts = {}
    for col in feature_cols:
        if col not in df.columns:
            continue
        before = int(df[col].isna().sum())
        converted = pd.to_numeric(df[col], errors="coerce")
        converted = converted.where(np.isfinite(converted), np.nan)
        invalid = int(converted.isna().sum() - before)
        if invalid > 0:
            invalid_counts[col] = invalid
        df[col] = converted
    return df, invalid_counts


def detect_iqr_outliers(df: pd.DataFrame, feature_cols):
    result = {}
    for col in feature_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            count = 0
        else:
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((s < lo) | (s > hi)).sum())
        if count:
            result[col] = count
    return result


def remove_duplicates(df: pd.DataFrame, subset=None):
    before = len(df)
    out = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    return out, before - len(out)


def _standard_numeric_pipeline(df: pd.DataFrame, available_cols, scaling: str = "standard"):
    df = df.copy().reset_index(drop=True)
    df, invalid_counts = validate_numeric_features(df, available_cols)
    outliers = detect_iqr_outliers(df, available_cols)

    clipping_bounds = {}
    for col in available_cols:
        s = df[col].dropna()
        if len(s) > 0:
            lo = float(s.quantile(0.01))
            hi = float(s.quantile(0.99))
            if not np.isfinite(lo):
                lo = float(s.min())
            if not np.isfinite(hi):
                hi = float(s.max())
            if lo > hi:
                lo, hi = hi, lo
        else:
            lo, hi = 0.0, 0.0
        clipping_bounds[col] = (lo, hi)
        df[col] = df[col].clip(lower=lo, upper=hi)

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(df[available_cols])
    df[available_cols] = X_imputed

    if scaling not in SCALERS:
        raise ValueError(f"scaling must be one of {list(SCALERS)}, got {scaling!r}.")
    scaler = SCALERS[scaling]()
    X_scaled = scaler.fit_transform(X_imputed)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    n_samples, n_feats = X_scaled.shape
    n_comp = min(2, n_samples, n_feats)
    if n_comp >= 2:
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        X_pca = pca.fit_transform(X_scaled)
        df["pca_x"] = X_pca[:, 0]
        df["pca_y"] = X_pca[:, 1]
        pca_var = pca.explained_variance_ratio_
    elif n_comp == 1:
        pca = PCA(n_components=1, random_state=RANDOM_STATE)
        X_pca = pca.fit_transform(X_scaled)
        df["pca_x"] = X_pca[:, 0]
        df["pca_y"] = 0.0
        pca_var = np.array([float(pca.explained_variance_ratio_[0]), 0.0])
    else:
        pca = None
        df["pca_x"] = 0.0
        df["pca_y"] = 0.0
        pca_var = np.array([0.0, 0.0])

    return {
        "df": df,
        "X_scaled": X_scaled,
        "available_cols": list(available_cols),
        "imputer": imputer,
        "scaler": scaler,
        "scaling": scaling,
        "pca": pca,
        "pca_variance": pca_var,
        "invalid_counts": invalid_counts,
        "outliers": outliers,
        "clipping_bounds": clipping_bounds,
    }


def _prep_mtech(df: pd.DataFrame, scaling: str = "standard") -> dict:
    available_cols = [c for c in MTECH_FEATURE_COLS if c in df.columns]
    if not available_cols:
        raise ValueError("No Mtech-style feature columns found.")

    result = _standard_numeric_pipeline(df, available_cols, scaling)
    out_df = result["df"]
    out_df["primary_score"] = (
        out_df["AVG"] if "AVG" in out_df.columns else out_df[available_cols].mean(axis=1)
    )

    result["dataset_type"] = "mtech"
    result["quiz_cols"] = [c for c in QUIZ_COLS if c in out_df.columns]
    return result


def _prep_xapi(df: pd.DataFrame, scaling: str = "standard") -> dict:
    df = df.copy().reset_index(drop=True)
    if "Class" in df.columns:
        df["actual_class"] = df["Class"].map({"H": "High", "M": "Medium", "L": "Low"})

    for col, mapping in XAPI_BINARY_MAP.items():
        if col in df.columns:
            df[col] = map_binary_series(df[col], mapping)

    available_cols = [c for c in XAPI_FEATURE_COLS if c in df.columns]
    if not available_cols:
        raise ValueError("No xAPI-style feature columns found.")

    result = _standard_numeric_pipeline(df, available_cols, scaling)
    out_df = result["df"]
    numeric_present = [c for c in XAPI_NUMERIC_COLS if c in out_df.columns]
    out_df["primary_score"] = (
        out_df[numeric_present].mean(axis=1) if numeric_present else out_df[available_cols].mean(axis=1)
    )

    result["dataset_type"] = "xapi"
    result["quiz_cols"] = []
    return result


def verify_attendance_series(df: pd.DataFrame) -> dict:
    """Verify Attendance_Percentage using Classes_Attended / Total_Classes * 100 safely."""
    n = len(df)
    att_reported = (
        pd.to_numeric(df["Attendance_Percentage"], errors="coerce")
        if "Attendance_Percentage" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    attended = (
        pd.to_numeric(df["Classes_Attended"], errors="coerce")
        if "Classes_Attended" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    total = (
        pd.to_numeric(df["Total_Classes"], errors="coerce")
        if "Total_Classes" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )

    valid_ratio_mask = attended.notna() & total.notna() & (total > 0) & (attended >= 0)
    computed_pct = pd.Series(np.nan, index=df.index, dtype=float)
    computed_pct.loc[valid_ratio_mask] = (
        attended.loc[valid_ratio_mask] / total.loc[valid_ratio_mask]
    ) * 100.0

    invalid_class_counts = int(
        (
            (attended.notna() & (attended < 0))
            | (total.notna() & (total <= 0))
            | (attended.notna() & total.notna() & (total > 0) & (attended > total))
        ).sum()
    )

    discrepancy_mask = att_reported.notna() & computed_pct.notna() & ((att_reported - computed_pct).abs() > 0.5)
    n_discrepancies = int(discrepancy_mask.sum())

    verified = att_reported.where(np.isfinite(att_reported), computed_pct)
    filled_from_counts = int((att_reported.isna() & computed_pct.notna()).sum())

    return {
        "verified_attendance": verified,
        "computed_attendance": computed_pct,
        "reported_attendance": att_reported,
        "filled_from_counts": filled_from_counts,
        "n_discrepancies": n_discrepancies,
        "invalid_class_counts": invalid_class_counts,
        "n_rows": n,
    }


def _prep_synthetic(df: pd.DataFrame, scaling: str = "standard") -> dict:
    df = df.copy().reset_index(drop=True)

    raw_dropout = (
        df["Dropout_Risk"].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})
        if "Dropout_Risk" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=object)
    )
    raw_perf_cat = (
        df["Performance_Category"].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})
        if "Performance_Category" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=object)
    )

    att_info = verify_attendance_series(df)
    df["Verified_Attendance_Percentage"] = att_info["verified_attendance"]
    df["Computed_Attendance_Percentage"] = att_info["computed_attendance"]
    if "Attendance_Percentage" in df.columns:
        df["Attendance_Percentage"] = att_info["verified_attendance"]
    elif att_info["verified_attendance"].notna().any():
        df["Attendance_Percentage"] = att_info["verified_attendance"]

    for col, mapping in SYNTHETIC_BINARY_MAP.items():
        if col in df.columns:
            df[col] = map_binary_series(df[col], mapping)

    cluster_cols = [
        c for c in SYNTHETIC_FEATURE_COLS
        if c in df.columns and c not in SYNTHETIC_EXCLUDED_CLUSTER_COLS
    ]
    if not cluster_cols:
        raise ValueError("No valid numeric/binary analytical columns found for synthetic dataset.")

    result = _standard_numeric_pipeline(df, cluster_cols, scaling)
    out_df = result["df"]

    subj_present = [c for c in SYNTHETIC_SUBJECT_COLS if c in out_df.columns]
    fallback_acad = [
        c for c in ["Midterm_Average", "Final_Exam_Average", "Quiz_Average", "Assignment_Average"]
        if c in out_df.columns
    ]
    if subj_present:
        out_df["primary_score"] = out_df[subj_present].mean(axis=1)
    elif fallback_acad:
        out_df["primary_score"] = out_df[fallback_acad].mean(axis=1)
    else:
        out_df["primary_score"] = out_df[cluster_cols].mean(axis=1)

    if "Midterm_Average" in out_df.columns and "Final_Exam_Average" in out_df.columns:
        out_df["Exam_Gap_Final_Minus_Midterm"] = out_df["Final_Exam_Average"] - out_df["Midterm_Average"]
    if "Previous_Semester_GPA" in out_df.columns and "Current_Semester_GPA" in out_df.columns:
        out_df["GPA_Change"] = out_df["Current_Semester_GPA"] - out_df["Previous_Semester_GPA"]

    out_df["Actual_Dropout_Risk"] = raw_dropout
    out_df["Actual_Performance_Category"] = raw_perf_cat

    result["dataset_type"] = "synthetic"
    result["quiz_cols"] = []
    result["attendance_audit"] = att_info
    return result


def preprocess(df_raw: pd.DataFrame, dataset_type: str = None,
               scaling: str = "standard", drop_duplicates: bool = False) -> dict:
    df = clean_columns(df_raw).reset_index(drop=True)
    n_dup = 0
    if drop_duplicates:
        df, n_dup = remove_duplicates(df)
    dtype = dataset_type or detect_dataset_type(df)
    if dtype is None:
        raise ValueError("This file doesn't match any supported dataset schema.")

    if dtype == "synthetic":
        result = _prep_synthetic(df, scaling)
    elif dtype == "mtech":
        result = _prep_mtech(df, scaling)
    elif dtype == "xapi":
        result = _prep_xapi(df, scaling)
    else:
        raise ValueError(f"Unsupported dataset_type: {dtype!r}")

    result["n_duplicates_removed"] = n_dup
    id_col = get_id_column(result["df"])
    if id_col is None:
        result["df"].insert(0, "Student ID", range(1, len(result["df"]) + 1))
        id_col = "Student ID"

    result["id_col"] = id_col
    result["score_label"] = SCORE_LABELS.get(dtype, "Avg Score")
    return result


def evaluate_k_values(X_scaled, k_values=range(2, 7)) -> pd.DataFrame:
    rows = []
    n_samples = len(X_scaled)
    for k in k_values:
        if k < 2 or k >= n_samples:
            continue
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(X_scaled)
        rows.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(X_scaled, labels),
            "Davies-Bouldin": davies_bouldin_score(X_scaled, labels),
            "Calinski-Harabasz": calinski_harabasz_score(X_scaled, labels),
        })
    return pd.DataFrame(rows)


def suggest_k(k_table: pd.DataFrame) -> dict:
    if k_table.empty:
        raise ValueError("k_table is empty.")
    ks = k_table["K"].to_numpy(dtype=float)
    inertia = k_table["Inertia"].to_numpy(dtype=float)

    if len(ks) >= 3:
        x = (ks - ks[0]) / (ks[-1] - ks[0])
        span = inertia[0] - inertia[-1]
        y = (inertia - inertia[-1]) / span if span else np.zeros_like(inertia)
        dx, dy = x[-1] - x[0], y[-1] - y[0]
        d = np.abs(dx * (y - y[0]) - dy * (x - x[0])) / np.hypot(dx, dy)
        elbow = int(ks[int(np.argmax(d))])
    else:
        elbow = int(ks[0])

    per_metric = {
        "Elbow": elbow,
        "Silhouette": int(k_table.loc[k_table["Silhouette"].idxmax(), "K"]),
        "Davies-Bouldin": int(k_table.loc[k_table["Davies-Bouldin"].idxmin(), "K"]),
    }
    if "Calinski-Harabasz" in k_table.columns:
        per_metric["Calinski-Harabasz"] = int(k_table.loc[k_table["Calinski-Harabasz"].idxmax(), "K"])

    votes = pd.Series(per_metric).value_counts()
    n_top = int(votes.iloc[0])
    leaders = [int(k) for k in votes.index[votes == n_top]]
    tied = len(leaders) > 1
    sil = k_table.set_index("K")["Silhouette"]
    top = max(leaders, key=lambda k: (sil.get(k, -1), -k)) if tied else leaders[0]
    note = (
        f"{n_top} of {len(per_metric)} criteria prefer K={top}."
        + (" The criteria are split, so treat K as a judgement call." if n_top < 3 or tied else "")
    )
    return {
        "per_metric": per_metric,
        "suggested_k": top,
        "agreement": f"{n_top} of {len(per_metric)}",
        "note": note,
    }


def compare_scalers(df_raw: pd.DataFrame, n_clusters: int = N_CLUSTERS, dataset_type: str = None) -> pd.DataFrame:
    rows, labels = [], {}
    for name in SCALERS:
        prep = preprocess(df_raw, dataset_type, scaling=name)
        df, _, m = run_kmeans(prep, n_clusters)
        labels[name] = df["kmeans_label"].to_numpy()
        rows.append({
            "Scaler": name,
            "Silhouette": m["silhouette"],
            "Davies-Bouldin": m["davies_bouldin"],
            "Calinski-Harabasz": m["calinski_harabasz"],
        })
    out = pd.DataFrame(rows)
    out["ARI vs standard labels"] = [
        float(adjusted_rand_score(labels["standard"], labels[n])) for n in out["Scaler"]
    ]
    return out


def _cluster_performance_scores(df: pd.DataFrame, label_col: str, feature_cols):
    normalized = df[feature_cols].copy()
    for col in feature_cols:
        lo, hi = normalized[col].min(), normalized[col].max()
        rng = hi - lo
        normalized[col] = (normalized[col] - lo) / rng if rng != 0 else 0.0
        if col in HIGHER_IS_WORSE and rng != 0:
            normalized[col] = 1.0 - normalized[col]

    return {
        cid: float(normalized.loc[df[label_col] == cid].mean().mean())
        for cid in sorted(df[label_col].unique())
    }


def assign_risk_tiers(df, label_col="kmeans_label", output_col="cluster", feature_cols=None):
    feature_cols = list(feature_cols or MTECH_FEATURE_COLS)
    n_clusters = len(df[label_col].unique())
    if n_clusters < 2:
        raise ValueError("Need at least 2 clusters to assign risk tiers.")

    scores = _cluster_performance_scores(df, label_col, feature_cols)
    ranked = sorted(scores, key=scores.get, reverse=True)

    mapping = {}
    for i, cid in enumerate(ranked):
        if i == 0:
            mapping[cid] = "High-Performing"
        elif i == n_clusters - 1:
            mapping[cid] = "At-Risk"
        else:
            mapping[cid] = "Moderate"

    result = df.copy()
    result[output_col] = result[label_col].map(mapping)
    return result, scores


def run_kmeans(prep: dict, n_clusters=N_CLUSTERS):
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")

    df = prep["df"].copy().reset_index(drop=True)
    X_scaled = prep["X_scaled"]
    feature_cols = prep["available_cols"]

    n_samples = len(df)
    if n_clusters >= n_samples:
        raise ValueError(f"n_clusters ({n_clusters}) must be smaller than number of students ({n_samples}).")

    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    df["kmeans_label"] = model.fit_predict(X_scaled)

    df, cluster_scores = assign_risk_tiers(
        df, label_col="kmeans_label", output_col="cluster", feature_cols=feature_cols
    )
    df["risk_level"] = df["cluster"].map(RISK_LEVEL)

    metrics = {
        "n_clusters": n_clusters,
        "silhouette": float(silhouette_score(X_scaled, df["kmeans_label"])),
        "davies_bouldin": float(davies_bouldin_score(X_scaled, df["kmeans_label"])),
        "calinski_harabasz": float(calinski_harabasz_score(X_scaled, df["kmeans_label"])),
        "cluster_sizes": df["cluster"].value_counts().to_dict(),
        "cluster_performance_scores": cluster_scores,
    }

    if "actual_class" in df.columns:
        valid = df["actual_class"].notna()
        if valid.sum() >= 2:
            metrics["ari_vs_actual_class"] = float(
                adjusted_rand_score(df.loc[valid, "actual_class"], df.loc[valid, "kmeans_label"])
            )
            metrics["nmi_vs_actual_class"] = float(
                normalized_mutual_info_score(df.loc[valid, "actual_class"], df.loc[valid, "kmeans_label"])
            )

    return df, model, metrics


def add_derived_grade(df: pd.DataFrame, score_col="primary_score") -> pd.DataFrame:
    result = df.copy()
    if score_col not in result.columns:
        return result

    result["Grade"] = pd.cut(
        result[score_col],
        bins=[-np.inf, 50, 60, 75, np.inf],
        labels=["F", "B", "A", "O"],
        right=False,
    )
    return result