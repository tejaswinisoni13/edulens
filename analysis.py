"""
Backend analysis helpers that sit on top of pipeline.py.

Nothing here changes what pipeline.py returns, so the dashboard keeps working.
The frontend can import any function below when it adds a page for it.

    correlation_analysis()   Pearson + Spearman matrices and strongly-correlated pairs
    class_balance()          size of each cluster and the imbalance ratio
    compare_classifiers()    SVM / KNN / Decision Tree / Logistic Regression /
                             Random Forest, cross-validated, with imbalance handling
    explain_model()          SHAP values for a fitted tree model, with a permutation-
                             importance fallback if `shap` is not installed
    run_classification_suite()  one call that does all of the above for the cluster labels

IMPORTANT (say this in the report): the targets here are K-Means cluster labels, and
K-Means built them from the same features the classifiers see. High accuracy therefore
shows the clusters are separable and learnable, not that the model predicts something
independent. The SHAP plot shows which features define each cluster.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

try:  # optional: pip install imbalanced-learn
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    HAS_IMBLEARN = False

try:  # optional: pip install shap
    import shap
    HAS_SHAP = True
except Exception:  # pragma: no cover
    HAS_SHAP = False


# ───────────────────────── 4. correlation analysis ─────────────────────────

def correlation_analysis(df: pd.DataFrame, features, threshold: float = 0.7) -> dict:
    """Pearson and Spearman correlation between the feature columns.

    Returns a dict with:
      pearson, spearman : square DataFrames (constant columns are dropped, because
                          a column with no variation has no defined correlation)
      high_pairs        : feature pairs with |r| >= threshold under either method
      dropped_constant  : list of columns left out for having zero variance
    """
    data = df[[c for c in features if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    constant = [c for c in data.columns if data[c].nunique(dropna=True) < 2]
    data = data.drop(columns=constant)
    if data.shape[1] < 2:
        raise ValueError("Need at least two non-constant numeric features for correlation analysis.")

    pearson = data.corr(method="pearson")
    spearman = data.corr(method="spearman")

    rows = []
    cols = list(data.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            p, s = pearson.iloc[i, j], spearman.iloc[i, j]
            if max(abs(p), abs(s)) >= threshold:
                rows.append({"Feature A": cols[i], "Feature B": cols[j],
                             "Pearson": p, "Spearman": s})
    high = pd.DataFrame(rows, columns=["Feature A", "Feature B", "Pearson", "Spearman"])
    if len(high):
        high = high.reindex(high[["Pearson", "Spearman"]].abs().max(axis=1)
                            .sort_values(ascending=False).index).reset_index(drop=True)
    return {"pearson": pearson, "spearman": spearman, "high_pairs": high,
            "dropped_constant": constant, "threshold": threshold}


# ───────────────────────── 3. class imbalance ─────────────────────────

def class_balance(y) -> dict:
    """Cluster sizes and imbalance ratio (largest / smallest)."""
    counts = pd.Series(np.asarray(y)).value_counts().sort_index()
    ratio = float(counts.max() / counts.min())
    return {
        "counts": counts,
        "imbalance_ratio": ratio,
        "is_imbalanced": ratio >= 1.5,   # rule of thumb; below this, balancing rarely matters
        "smallest_class_size": int(counts.min()),
    }


# ───────────────────────── 7. classifiers ─────────────────────────

def get_models(class_weight=None, rf_trees: int = 300) -> dict:
    """The five classifiers from the notes. KNN has no class_weight option."""
    return {
        "SVM": SVC(kernel="rbf", class_weight=class_weight, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(class_weight=class_weight, random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(class_weight=class_weight, max_iter=2000,
                                                  random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=rf_trees, class_weight=class_weight,
                                                random_state=RANDOM_STATE, n_jobs=-1),
    }


_SCORING = {
    "Accuracy": "accuracy",
    "Balanced Accuracy": "balanced_accuracy",
    "Precision": "precision_macro",
    "Recall": "recall_macro",
    "F1": "f1_macro",
}# cross_validate returns "test_<key>", so the dict keys double as display labels


def compare_classifiers(X, y, cv: int = 5, balance: str = "class_weight", repeats: int = 1,
                        rf_trees: int = 300) -> dict:
    """Cross-validate the five classifiers on the cluster labels.

    X       : the scaled feature matrix (prep["X_scaled"])
    y       : cluster labels (df["kmeans_label"])
    cv      : requested folds. Reduced automatically so every class appears in every
              training fold (needed for small data, e.g. the 57-row Mtech sample).
    balance : "class_weight" (default), "smote" or "none".
              - class_weight: re-weights errors by class size; no new rows invented.
              - smote: oversamples the minority class INSIDE each training fold only
                (never on the test fold, so scores are not inflated). Needs
                imbalanced-learn; falls back to class_weight with a warning if missing.

    repeats : how many times the whole cross-validation is repeated with different
              random splits (default 1 = old behaviour). Use 5 to 10 for steadier
              scores: the mean is taken over cv x repeats test folds, and the "(std)"
              columns show how much the score moves between folds.

    Precision / Recall / F1 are macro-averaged, so a small cluster counts as much as
    a big one. Returns {"table": DataFrame, "best_model": str, "balance_used": str,
    "n_splits": int, "notes": [str]}.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    notes = []

    min_class = int(pd.Series(y).value_counts().min())
    n_splits = min(cv, min_class)
    if n_splits < 2:
        raise ValueError(
            f"The smallest cluster has only {min_class} student(s); cross-validation "
            "needs at least 2 per cluster. Use fewer clusters or more data.")
    if n_splits < cv:
        notes.append(f"Folds reduced from {cv} to {n_splits} because the smallest cluster has {min_class} students.")

    if balance not in ("class_weight", "smote", "none"):
        raise ValueError("balance must be 'class_weight', 'smote' or 'none'.")
    balance_used = balance
    if balance == "smote" and not HAS_IMBLEARN:
        balance_used = "class_weight"
        notes.append("SMOTE requested but imbalanced-learn is not installed; used class_weight='balanced' instead.")
        warnings.warn(notes[-1])

    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if repeats == 1:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    else:
        skf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats, random_state=RANDOM_STATE)
    models = get_models("balanced" if balance_used == "class_weight" else None, rf_trees=rf_trees)

    if balance_used == "smote":
        # smallest class in a training fold, so k_neighbors never exceeds available neighbours
        min_train = max(2, int(min_class * (n_splits - 1) / n_splits))
        k = max(1, min(5, min_train - 1))
        models = {n: ImbPipeline([("smote", SMOTE(k_neighbors=k, random_state=RANDOM_STATE)), ("model", m)])
                  for n, m in models.items()}
    if balance_used != "smote":
        notes.append("KNN has no class_weight option, so it is never re-weighted.")

    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=skf, scoring=_SCORING, n_jobs=1)
        row = {"Model": name}
        for label in _SCORING:
            vals = res[f"test_{label}"]
            row[label] = float(np.mean(vals))
            row[f"{label} (std)"] = float(np.std(vals))
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    return {"table": table, "best_model": str(table.loc[0, "Model"]),
            "balance_used": balance_used, "n_splits": n_splits, "repeats": repeats, "notes": notes}


# ───────────────────────── 8. SHAP ─────────────────────────

def explain_model(X, y, feature_names, class_names=None, model=None, max_samples: int = 500,
                  n_estimators: int = 300, perm_repeats: int = 20) -> dict:
    """Which features drive the cluster labels.

    Fits a Random Forest (or uses the fitted `model` you pass) and returns:
      method        : "shap" or "permutation" (fallback when shap is not installed)
      importance    : DataFrame Feature, Mean |impact| (overall), plus one column per class
      shap_values   : array (samples, features, classes) when method == "shap", else None
      X_explained   : the rows the values refer to (for shap.summary_plot)
      model         : the fitted model
    """
    X = np.asarray(X)
    y = np.asarray(y)
    feature_names = list(feature_names)
    classes = np.unique(y)
    class_names = [str(c) for c in (class_names if class_names is not None else classes)]

    if model is None:
        model = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                       random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X, y)

    if len(X) > max_samples:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X), max_samples, replace=False)
        Xs = X[idx]
    else:
        Xs = X

    if HAS_SHAP:
        sv = shap.TreeExplainer(model).shap_values(Xs)
        # shap returns a list of (n, f) arrays in older versions and one (n, f, c) array in newer ones
        sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
        if sv.ndim == 2:                       # binary model exposing one output
            sv = np.stack([-sv, sv], axis=-1)
        per_class = np.abs(sv).mean(axis=0)    # (features, classes)
        imp = pd.DataFrame(per_class, index=feature_names, columns=class_names[: per_class.shape[1]])
        imp.insert(0, "Mean |impact|", per_class.mean(axis=1))
        method, shap_values = "shap", sv
    else:
        r = permutation_importance(model, X, y, n_repeats=perm_repeats, random_state=RANDOM_STATE, n_jobs=1)
        imp = pd.DataFrame({"Mean |impact|": r.importances_mean}, index=feature_names)
        method, shap_values = "permutation", None

    imp = imp.sort_values("Mean |impact|", ascending=False).rename_axis("Feature").reset_index()
    return {"method": method, "importance": imp, "shap_values": shap_values,
            "X_explained": Xs, "model": model, "class_names": class_names}


# ───────────────────────── one-call wrapper ─────────────────────────

def run_classification_suite(prep: dict, df: pd.DataFrame, cv: int = 5,
                             balance: str = "auto", label_col: str = "kmeans_label",
                             repeats: int = 1) -> dict:
    """Balance check -> classifier comparison -> explanation of the best tree model.

    balance="auto" uses class_weight when the clusters are imbalanced (ratio >= 1.5)
    and "none" otherwise, so balancing is only applied when it is needed.
    """
    X, y = prep["X_scaled"], df[label_col].to_numpy()
    bal = class_balance(y)
    mode = ("class_weight" if bal["is_imbalanced"] else "none") if balance == "auto" else balance

    comp = compare_classifiers(X, y, cv=cv, balance=mode, repeats=repeats)
    expl = explain_model(X, y, prep["available_cols"],
                         class_names=[f"cluster {c}" for c in np.unique(y)])
    return {"balance": bal, "comparison": comp, "explanation": expl,
            "correlation": correlation_analysis(df, prep["available_cols"])}


# ───────────────────────── one call for the dashboard pages ─────────────────────────

def run_dashboard_analysis(X_scaled, labels, feature_names, processed_df,
                           cv: int = 5, repeats: int = 3,
                           modes=("none", "class_weight", "smote"), fast: bool = True) -> dict:
    """Everything the three extra dashboard pages need, computed in one call.

    Call it once after the clustering and keep the result (for example in
    st.session_state), because the classifiers and SHAP take a few seconds.

    X_scaled        : prep["X_scaled"]
    labels          : the cluster labels (df["kmeans_label"])
    feature_names   : prep["available_cols"]
    processed_df    : the processed dataframe (for the correlation tables)

    Returns a dict. A section that cannot be computed is left as None and the reason
    is stored in result["errors"][section], so one failure never blocks the other pages.

      correlation : {"pearson", "spearman", "high_pairs", "dropped_constant", "threshold"}
      balance     : {"counts" (Series), "imbalance_ratio", "is_imbalanced", ...}
      classifiers : DataFrame, one row per (Balance, Model); Balance = the mode really used
      best        : {"Model", "Balance", "F1", "Accuracy"} or None
      explanation : {"method" ("shap" or "permutation"), "importance" (DataFrame), "class_names"}
      notes       : list of plain-language notes for the page
      errors      : {section: message}
      seconds     : how long it took
      settings    : cv, repeats, modes
    fast=True uses smaller forests (100 trees in the comparison, 150 for the explanation) so
    the call finishes in a few seconds; fast=False uses the full 300 trees like run_backend.py.
    """
    import time
    t0 = time.perf_counter()
    X = np.asarray(X_scaled)
    y = np.asarray(labels)
    out = {"correlation": None, "balance": None, "classifiers": None, "best": None,
           "explanation": None, "notes": [], "errors": {},
           "settings": {"cv": cv, "repeats": repeats, "modes": list(modes)}}

    try:
        out["correlation"] = correlation_analysis(processed_df, feature_names)
    except Exception as exc:
        out["errors"]["correlation"] = str(exc)

    try:
        out["balance"] = class_balance(y)
    except Exception as exc:
        out["errors"]["balance"] = str(exc)

    try:
        frames, notes = [], []
        rf_trees = 100 if fast else 300
        for mode in modes:
            if mode == "smote" and not HAS_IMBLEARN:
                notes.append("SMOTE skipped because imbalanced-learn is not installed (class_weight results are shown).")
                continue
            res = compare_classifiers(X, y, cv=cv, balance=mode, repeats=repeats, rf_trees=rf_trees)
            t = res["table"].copy()
            t.insert(0, "Balance", res["balance_used"])
            frames.append(t)
            notes += res["notes"]
        table = (pd.concat(frames, ignore_index=True)
                 .drop_duplicates(subset=["Balance", "Model"])      # SMOTE fallback would repeat class_weight rows
                 .sort_values("F1", ascending=False).reset_index(drop=True))
        out["classifiers"] = table
        top = table.iloc[0]
        out["best"] = {"Model": str(top["Model"]), "Balance": str(top["Balance"]),
                       "F1": float(top["F1"]), "Accuracy": float(top["Accuracy"])}
        out["notes"] += list(dict.fromkeys(notes))
    except Exception as exc:
        out["errors"]["classifiers"] = str(exc)

    try:
        expl = explain_model(X, y, feature_names,
                             class_names=[f"cluster {c}" for c in np.unique(y)],
                             n_estimators=150 if fast else 300, perm_repeats=10 if fast else 20)
        out["explanation"] = {"method": expl["method"], "importance": expl["importance"],
                              "class_names": expl["class_names"]}
    except Exception as exc:
        out["errors"]["explanation"] = str(exc)

    out["notes"].append("The cluster labels come from K-Means on the same features, so high classifier scores show "
                        "the clusters are learnable, not an independent prediction.")
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def relabel_importance(importance: pd.DataFrame, labels, tiers) -> pd.DataFrame:
    """Rename the 'cluster 0', 'cluster 1' ... columns of an importance table to tier names.

    labels : the K-Means label of each student (df["kmeans_label"])
    tiers  : the tier name of each student, in the same order (df["cluster"])
    """
    lab = pd.Series(np.asarray(labels))
    tr = pd.Series(np.asarray(tiers))
    mapping = {f"cluster {c}": str(tr[lab == c].iloc[0]) for c in np.unique(lab)}
    return importance.rename(columns=mapping)
