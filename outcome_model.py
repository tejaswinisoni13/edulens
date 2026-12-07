"""
Supervised outcome prediction for the UCI "Predict Students' Dropout and Academic Success" data.

This module PREDICTS THE REAL OUTCOME (Dropout / Enrolled / Graduate) from the Target column.
It is separate from pipeline.py, which does UNSUPERVISED K-Means risk profiling. Nothing here
trains on K-Means cluster labels, and nothing here changes pipeline.py or analysis.py.

Prediction scenarios (decided by WHEN the information exists):

    early            at admission (STRICT, the default): application and background information only.
                     'Debtor' and 'Tuition fees up to date' are left out because they can change after admission.
    first_semester   after semester 1: all admission columns (incl. the two finance columns) + the six 1st-semester columns
    early_extended   OPTIONAL "after registration" version of early: strict admission columns + the two finance columns

Second-semester columns are never used by either scenario (assert_no_leakage enforces it).

How the evaluation is kept honest
---------------------------------
1. One stratified HOLD-OUT split (default 20 %) is set aside first and is never used to choose a model.
2. On the remaining 80 %, four classifiers (+ a majority-class baseline) are compared with
   stratified K-fold cross-validation. Imputation, scaling, one-hot encoding and class weighting
   all live INSIDE each model's Pipeline, so they are fitted on the training part of every fold only.
3. CROSS-VALIDATION RESULTS (model selection) and HOLD-OUT RESULTS (one final check of the chosen
   model on students it never saw) are stored and reported separately. The model that is finally
   fitted on all students (`final_model`) is used for scoring new data; it is never scored on itself.
4. A soft-voting ensemble is only adopted if it beats the best single model by a clear margin
   in cross-validation (see ENSEMBLE_MARGIN); otherwise it is reported as "not adopted".

Run from the command line:   python outcome_model.py data/student_outcomes.csv
"""

import argparse
import hashlib
import io
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42
TARGET = "Target"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
TEST_SIZE = 0.20
ENSEMBLE_NAME = "Ensemble (soft voting)"
BASELINE_NAME = "Baseline (always the most common outcome)"
ENSEMBLE_MARGIN = 0.01          # macro-F1 gain over the best single model needed to adopt the ensemble
ENSEMBLE_MIN_FOLD_WINS = 0.6    # ... and the ensemble must win at least this share of folds
MODEL_NAMES = ["Logistic Regression", "Random Forest", "SVM", "Gradient Boosting"]

# ---------------------------------------------------------------------------
# Column groups (explicit, so nothing is dropped or added by accident)
# ---------------------------------------------------------------------------
ADMISSION_COLS = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance", "Previous qualification", "Previous qualification (grade)",
    "Nacionality", "Mother's qualification", "Father's qualification", "Mother's occupation",
    "Father's occupation", "Admission grade", "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder", "Age at enrollment", "International",
    "Unemployment rate", "Inflation rate", "GDP",
]
_SEM = ["credited", "enrolled", "evaluations", "approved", "grade", "without evaluations"]
SEM1_COLS = [f"Curricular units 1st sem ({s})" for s in _SEM]
SEM2_COLS = [f"Curricular units 2nd sem ({s})" for s in _SEM]
ALL_FEATURE_COLS = ADMISSION_COLS + SEM1_COLS + SEM2_COLS
MACRO_COLS = ["Unemployment rate", "Inflation rate", "GDP"]
# Recorded on the student's enrolment record but can change during the year (see CAVEATS)
TIME_VARYING_FINANCE_COLS = ["Debtor", "Tuition fees up to date"]
CATEGORICAL_COLS = [
    "Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
    "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
]
DETECTION_MARKERS = [
    "Admission grade", "Application mode", "Previous qualification (grade)", "Age at enrollment",
    "Curricular units 1st sem (approved)", "Curricular units 2nd sem (approved)",
]

SCENARIOS = {
    "early": {
        "title": "Early prediction (at admission)",
        "when": "Can be made at enrolment, before any classes: uses application and background information only.",
        "uses": "Strict admission columns (application, background, family, economy at enrolment).",
        "excludes": "Debtor, Tuition fees up to date, and all 1st- and 2nd-semester columns.",
    },
    "first_semester": {
        "title": "First-semester prediction",
        "when": "Can be made once semester 1 results are in: admission information plus 1st-semester results.",
        "uses": "All admission columns (including Debtor and Tuition fees up to date) + the six 1st-semester columns.",
        "excludes": "All 2nd-semester columns.",
    },
    "early_extended": {
        "title": "Extended early prediction (after registration)",
        "when": "Optional. Can be made once the finance status (debtor, fees) is on the student's record.",
        "uses": "Strict admission columns + Debtor + Tuition fees up to date.",
        "excludes": "All 1st- and 2nd-semester columns.",
    },
}
DEFAULT_SCENARIOS = ("early", "first_semester")      # what the app and the command line run by default

CAVEATS = [
    "Data come from one Portuguese higher-education institution; results may not transfer to other colleges or countries.",
    "'Enrolled' means still studying at the end of the normal course duration. It is not a final outcome, "
    "and it is the hardest class to predict.",
    "Default model settings are used (no hyper-parameter tuning), so scores are a fair baseline, not a ceiling.",
    "'Debtor' and 'Tuition fees up to date' sit on the enrolment record but may change during the year; the strict "
    "early scenario therefore leaves them out (the optional extended scenario and the first-semester scenario use them).",
    "The economic columns (unemployment, inflation, GDP) describe the enrolment period and can act as a proxy for cohort year.",
    "Predicted probabilities support faculty judgement; they are not certainties and must not be used as the sole "
    "basis for decisions about a student.",
    "Permutation importance describes what the model uses, not what causes dropout.",
]


# ---------------------------------------------------------------------------
# Reading and validating a UCI file
# ---------------------------------------------------------------------------
def _decode(source):
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:                                   # file-like object (e.g. a Streamlit upload)
        data = source.read()
        if isinstance(data, str):
            return data
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("The file could not be decoded as text.")


def sniff_delimiter(first_line: str) -> str:
    """Pick the delimiter that appears most often in the header line (default ';' as in the UCI file)."""
    counts = {d: first_line.count(d) for d in (";", ",", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ";"


def read_table(source):
    """Read a CSV with an automatically detected delimiter. Returns (DataFrame, delimiter)."""
    text = _decode(source)
    if not text.strip():
        raise ValueError("The file is empty.")
    delim = sniff_delimiter(text.splitlines()[0])
    return pd.read_csv(io.StringIO(text), sep=delim), delim


def clean_uci_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip stray whitespace/tabs/BOM from column names ('Daytime/evening attendance\\t' in the original file).

    Names are otherwise left exactly as in the file (including the original 'Nacionality' spelling).
    """
    out = df.copy()
    out.columns = [str(c).replace("\ufeff", "").strip() for c in out.columns]
    if TARGET in out.columns:
        out[TARGET] = out[TARGET].astype(str).str.strip()
    return out


def read_uci_csv(source):
    """Read + clean a UCI file. Returns (DataFrame, delimiter)."""
    raw, delim = read_table(source)
    return clean_uci_columns(raw), delim


def detect_uci(df: pd.DataFrame) -> bool:
    """True if the columns look like the UCI dropout dataset (at least 5 of 6 marker columns)."""
    cols = {str(c).replace("\ufeff", "").strip() for c in df.columns}
    return sum(m in cols for m in DETECTION_MARKERS) >= 5


def available_scenarios(df: pd.DataFrame, include_macro: bool = True) -> list:
    """Scenarios whose required columns are all present in df."""
    cols = set(clean_uci_columns(df).columns)
    out = []
    for name in SCENARIOS:
        need = feature_sets(include_macro=include_macro)[name]
        if all(c in cols for c in need):
            out.append(name)
    return out


def validate_uci(df: pd.DataFrame, require_target: bool = True) -> dict:
    """Checks for the UCI schema. Nothing is dropped silently: every extra column is listed."""
    df = clean_uci_columns(df)
    cols = list(df.columns)
    v = {"errors": [], "warnings": [], "n_rows": len(df), "n_cols": len(cols), "missing_columns": [],
         "unused_extra_columns": [], "target_counts": {}, "nulls": {}, "n_duplicate_rows": int(df.duplicated().sum()),
         "imbalance_ratio": None, "scenarios_available": []}
    if len(df) == 0:
        v["errors"].append("The file has no data rows.")
        return v
    missing_admission = [c for c in ADMISSION_COLS if c not in cols]
    missing_sem1 = [c for c in SEM1_COLS if c not in cols]
    v["missing_columns"] = missing_admission + missing_sem1 + [c for c in SEM2_COLS if c not in cols]
    if missing_admission:
        v["errors"].append("Missing admission columns: " + ", ".join(missing_admission) + ".")
    if missing_sem1 and not missing_admission:
        v["warnings"].append("1st-semester columns are missing, so only the early (admission) prediction is available: "
                             + ", ".join(missing_sem1) + ".")
    v["unused_extra_columns"] = [c for c in cols if c not in ALL_FEATURE_COLS and c != TARGET]
    if v["unused_extra_columns"]:
        v["warnings"].append("Columns not used by the prediction (kept in the file, not dropped): "
                             + ", ".join(v["unused_extra_columns"]) + ".")
    present = [c for c in ALL_FEATURE_COLS if c in cols]
    for c in present:
        n = int(pd.to_numeric(df[c], errors="coerce").isna().sum())
        if n:
            v["nulls"][c] = n
    if v["nulls"]:
        v["warnings"].append(f"{sum(v['nulls'].values())} missing or non-numeric cell(s) in {len(v['nulls'])} column(s); "
                             "they are filled inside each cross-validation fold (median / most frequent).")
    if v["n_duplicate_rows"]:
        v["warnings"].append(f"{v['n_duplicate_rows']} fully duplicated row(s); kept as separate students.")
    if TARGET not in cols:
        (v["errors"] if require_target else v["warnings"]).append(
            "No 'Target' column: outcomes cannot be trained or evaluated." if require_target else
            "No 'Target' column: the file can be scored with an existing model but not evaluated.")
    else:
        counts = df[TARGET].value_counts()
        v["target_counts"] = {str(k): int(n) for k, n in counts.items()}
        unknown = [k for k in v["target_counts"] if k not in CLASSES]
        if unknown:
            v["errors"].append("Unknown Target value(s): " + ", ".join(unknown) + ". Expected Dropout, Enrolled, Graduate.")
        elif counts.min() < 10:
            v["errors"].append(f"The smallest outcome class has only {int(counts.min())} student(s); at least 10 are needed.")
        if len(counts) >= 2:
            v["imbalance_ratio"] = float(counts.max() / counts.min())
            if v["imbalance_ratio"] >= 1.5:
                v["warnings"].append(f"Outcome classes are imbalanced (largest/smallest = {v['imbalance_ratio']:.1f}). "
                                     "Class weighting is applied inside each fold and macro scores are reported.")
    if not v["errors"]:
        v["scenarios_available"] = available_scenarios(df)
    return v


# ---------------------------------------------------------------------------
# Scenarios and the leakage guard
# ---------------------------------------------------------------------------
def feature_sets(include_macro: bool = True) -> dict:
    """Exact input columns of each scenario.

    early           strict admission columns (no Debtor, no Tuition fees up to date)   <- default
    early_extended  early + Debtor + Tuition fees up to date (optional "after registration" version)
    first_semester  all admission columns + the six 1st-semester columns

    include_macro : keep unemployment / inflation / GDP in the admission set
    """
    admission = [c for c in ADMISSION_COLS if include_macro or c not in MACRO_COLS]
    strict = [c for c in admission if c not in TIME_VARYING_FINANCE_COLS]
    return {"early": strict, "first_semester": admission + SEM1_COLS, "early_extended": admission}


def assert_no_leakage(columns, scenario: str) -> None:
    """Raise ValueError if a column could not be known at the time of the scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'.")
    cols = list(columns)
    bad = [c for c in cols if c == TARGET or "2nd sem" in c or c in SEM2_COLS]
    if scenario in ("early", "early_extended"):
        bad += [c for c in cols if "1st sem" in c or c in SEM1_COLS]
    if scenario == "early":
        bad += [c for c in cols if c in TIME_VARYING_FINANCE_COLS]
    if bad:
        raise ValueError(f"Leakage guard: {sorted(set(bad))} cannot be used in the '{scenario}' scenario.")


# ---------------------------------------------------------------------------
# Models (preprocessing lives inside the Pipeline, so it is fitted per training fold)
# ---------------------------------------------------------------------------
class BalancedGradientBoosting(GradientBoostingClassifier):
    """GradientBoostingClassifier has no class_weight option; weights are computed from the
    training labels it is given (so, inside CV, from the training fold only)."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


def _preprocessor(columns) -> ColumnTransformer:
    cat = [c for c in columns if c in CATEGORICAL_COLS]
    num = [c for c in columns if c not in CATEGORICAL_COLS]
    return ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
         ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False))]), cat)],
        remainder="drop", verbose_feature_names_out=True)


def _base_model(name: str, balance: str, n_estimators: int, seed: int):
    cw = "balanced" if balance == "class_weight" else None
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=3000, class_weight=cw, random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2, n_jobs=1, random_state=seed,
                                      class_weight="balanced_subsample" if cw else None)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, class_weight=cw, random_state=seed)
    if name == "Gradient Boosting":
        return BalancedGradientBoosting(random_state=seed) if cw else GradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Unknown model '{name}'.")


def build_estimator(name: str, columns, balance: str = "class_weight", n_estimators: int = 300,
                    seed: int = RANDOM_STATE) -> Pipeline:
    """A complete, unfitted pipeline: preprocessing + classifier (or the soft-voting ensemble)."""
    if balance not in ("class_weight", "none"):
        raise ValueError("balance must be 'class_weight' or 'none'.")
    if name == ENSEMBLE_NAME:
        members = [(n, _base_model(n, balance, n_estimators, seed)) for n in MODEL_NAMES]
        model = VotingClassifier(members, voting="soft")
    elif name == BASELINE_NAME:
        model = DummyClassifier(strategy="prior")
    else:
        model = _base_model(name, balance, n_estimators, seed)
    return Pipeline([("prep", _preprocessor(columns)), ("model", model)])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _auc(y_true, proba, classes) -> float:
    try:
        if len(classes) == 2:
            return float(roc_auc_score(y_true == classes[1], proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=list(classes)))
    except ValueError:
        return float("nan")


def metrics_from_proba(y_true, proba, classes) -> dict:
    """Macro metrics from predicted probabilities (prediction = most probable class)."""
    classes = np.asarray(classes)
    pred = classes[np.argmax(proba, axis=1)]
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=classes, average="macro", zero_division=0)
    return {"Macro F1": float(f), "Macro precision": float(p), "Macro recall": float(r),
            "Balanced accuracy": float(balanced_accuracy_score(y_true, pred)),
            "Accuracy": float(accuracy_score(y_true, pred)), "ROC-AUC (OvR macro)": _auc(np.asarray(y_true), proba, classes)}


def per_class_report(y_true, pred, classes) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=list(classes), zero_division=0)
    return pd.DataFrame({"Outcome": list(classes), "Precision": p, "Recall": r, "F1": f, "Students": s})


def confusion_df(y_true, pred, classes) -> pd.DataFrame:
    cm = confusion_matrix(y_true, pred, labels=list(classes))
    return pd.DataFrame(cm, index=[f"True {c}" for c in classes], columns=[f"Predicted {c}" for c in classes])


def bootstrap_ci(y_true, pred, n_boot: int = 1000, seed: int = RANDOM_STATE, alpha: float = 0.05):
    """Percentile bootstrap interval for macro-F1 on a fixed test set."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals[i] = f1_score(y_true[idx], pred[idx], average="macro", zero_division=0)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ---------------------------------------------------------------------------
# Cross-validation (model selection) on the training part only
# ---------------------------------------------------------------------------
def _fold_proba(estimator, X, y, train_idx, test_idx):
    est = clone(estimator)
    est.fit(X.iloc[train_idx], y.iloc[train_idx])
    return est.predict_proba(X.iloc[test_idx]), list(est.classes_)


def _cross_validate(models: dict, X, y, splits, classes, n_jobs, progress=None, label=""):
    """models: {name: unfitted Pipeline}. Returns {name: [proba per split]}."""
    tasks = [(name, i) for name in models for i in range(len(splits))]
    done = {"n": 0}

    def run(name, i):
        tr, te = splits[i]
        proba, cls = _fold_proba(models[name], X, y, tr, te)
        if cls != list(classes):
            raise RuntimeError("A training fold is missing an outcome class.")
        return proba

    results = Parallel(n_jobs=n_jobs)(delayed(run)(n, i) for n, i in tasks)
    out = {name: [None] * len(splits) for name in models}
    for (name, i), proba in zip(tasks, results):
        out[name][i] = proba
    if progress:
        progress(1.0, f"{label}cross-validation finished")
    return out


def _cv_tables(fold_proba: dict, y, splits, classes, n_splits: int):
    """Per-fold metrics, summary table, pooled out-of-fold probabilities."""
    rows = []
    oof = {}
    for name, plist in fold_proba.items():
        acc = np.zeros((len(y), len(classes)))
        cnt = np.zeros(len(y))
        for i, ((tr, te), proba) in enumerate(zip(splits, plist)):
            m = metrics_from_proba(y.iloc[te].to_numpy(), proba, classes)
            rows.append({"Model": name, "Fold": i + 1, **m})
            acc[te] += proba
            cnt[te] += 1
        seen = cnt > 0
        acc[seen] /= cnt[seen][:, None]
        oof[name] = acc
    per_fold = pd.DataFrame(rows)
    metric_cols = [c for c in per_fold.columns if c not in ("Model", "Fold")]
    g = per_fold.groupby("Model", sort=False)[metric_cols]
    summary = g.mean().add_suffix(" (mean)").join(g.std(ddof=0).add_suffix(" (std)")).reset_index()
    summary.insert(1, "Folds", len(per_fold) // per_fold["Model"].nunique())
    return per_fold, summary, oof


def _decide_ensemble(per_fold: pd.DataFrame, best_single: str) -> dict:
    ens = per_fold[per_fold["Model"] == ENSEMBLE_NAME].sort_values("Fold")["Macro F1"].to_numpy()
    best = per_fold[per_fold["Model"] == best_single].sort_values("Fold")["Macro F1"].to_numpy()
    gain = float(ens.mean() - best.mean())
    wins = float(np.mean(ens > best))
    adopted = gain >= ENSEMBLE_MARGIN and wins >= ENSEMBLE_MIN_FOLD_WINS
    reason = (f"Ensemble macro-F1 {ens.mean():.3f} vs best single model ({best_single}) {best.mean():.3f}: "
              f"gain {gain:+.3f}, better in {wins:.0%} of folds. ")
    reason += ("Adopted: gain >= %.2f and wins >= %.0f%% of folds." % (ENSEMBLE_MARGIN, ENSEMBLE_MIN_FOLD_WINS * 100)
               if adopted else "NOT adopted: it did not improve validated performance by the required margin "
               "(>= %.2f macro-F1 and better in >= %.0f%% of folds)." % (ENSEMBLE_MARGIN, ENSEMBLE_MIN_FOLD_WINS * 100))
    return {"adopted": adopted, "gain": gain, "fold_win_share": wins, "reason": reason,
            "ensemble_cv_f1": float(ens.mean()), "best_single_cv_f1": float(best.mean())}


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def permutation_table(fitted, X_test, y_test, columns, n_repeats, seed, n_jobs) -> pd.DataFrame:
    """Drop in macro-F1 when one ORIGINAL column is shuffled, measured on the hold-out students."""
    res = permutation_importance(fitted, X_test[columns], y_test, scoring="f1_macro", n_repeats=n_repeats,
                                 random_state=seed, n_jobs=n_jobs)
    group = ["1st semester" if c in SEM1_COLS else "Admission" for c in columns]
    t = pd.DataFrame({"Feature": columns, "Importance (macro-F1 drop)": res.importances_mean,
                      "Std": res.importances_std, "Group": group})
    return t.sort_values("Importance (macro-F1 drop)", ascending=False).reset_index(drop=True)


def _origin_column(transformed_name: str, columns) -> str:
    """Map 'num__Admission grade' / 'cat__Course_9500' back to the original column."""
    body = transformed_name.split("__", 1)[1]
    matches = [c for c in columns if body == c or body.startswith(c + "_")]
    return max(matches, key=len) if matches else body


# ---------------------------------------------------------------------------
# The main entry point
# ---------------------------------------------------------------------------
def fingerprint(df: pd.DataFrame, config: dict) -> str:
    """Hash of the data and settings; used to know whether saved results are still current."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(clean_uci_columns(df), index=False).values.tobytes())
    h.update(json.dumps(config, sort_keys=True, default=str).encode())
    return h.hexdigest()


def run_outcome_analysis(df: pd.DataFrame, scenarios=DEFAULT_SCENARIOS, cv: int = 5, repeats: int = 1,
                         test_size: float = TEST_SIZE, balance: str = "class_weight", include_macro: bool = True,
                         n_jobs: int = -1, fast: bool = False, random_state: int = RANDOM_STATE, progress=None) -> dict:
    """Train, cross-validate and hold-out-test the outcome models for the requested scenarios.

    fast=True uses smaller forests / fewer repeats (for tests and quick looks); results are still leak-free.
    Returns a dict (see the keys used below). `cv` results and `holdout` results are kept apart.
    """
    step = progress or (lambda f, t: None)
    df = clean_uci_columns(df).reset_index(drop=True)
    v = validate_uci(df, require_target=True)
    if v["errors"]:
        raise ValueError(" ".join(v["errors"]))
    y = df[TARGET].astype(str).str.strip()
    classes = sorted(y.unique())
    if cv < 2 or repeats < 1:
        raise ValueError("cv must be at least 2 and repeats at least 1.")
    if y.value_counts().min() < cv + 1:
        raise ValueError("Too few students in the smallest outcome class for this many folds.")
    n_est = 100 if fast else 300
    perm_repeats = 2 if fast else 5
    fsets = feature_sets(include_macro=include_macro)
    for sc in scenarios:
        if sc not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{sc}'.")
        assert_no_leakage(fsets[sc], sc)
        missing = [c for c in fsets[sc] if c not in df.columns]
        if missing:
            raise ValueError(f"Scenario '{sc}' needs missing column(s): {missing}")

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=y, random_state=random_state)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    splitter = RepeatedStratifiedKFold(n_splits=cv, n_repeats=repeats, random_state=random_state)

    results = {
        "meta": {"n_rows": len(df), "n_train": len(train_idx), "n_holdout": len(test_idx), "classes": classes,
                 "class_counts": {k: int(n) for k, n in y.value_counts().items()}, "cv_folds": cv, "cv_repeats": repeats,
                 "test_size": test_size, "balance": balance, "include_macro": include_macro, "fast": fast,
                 "random_state": random_state, "models": MODEL_NAMES + [ENSEMBLE_NAME, BASELINE_NAME],
                 "ensemble_rule": f"adopt only if CV macro-F1 gain >= {ENSEMBLE_MARGIN} and better in >= "
                                  f"{ENSEMBLE_MIN_FOLD_WINS:.0%} of folds",
                 "validation": v, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        "split": {"train_index": train_idx, "holdout_index": test_idx},
        "scenarios": {}, "caveats": CAVEATS,
    }

    for k, sc in enumerate(scenarios):
        base = k / len(scenarios)
        span = 1 / len(scenarios)
        cols = fsets[sc]
        Xtr, Xte = df.loc[train_idx, cols].reset_index(drop=True), df.loc[test_idx, cols].reset_index(drop=True)
        splits = list(splitter.split(Xtr, y_train))
        step(base, f"{SCENARIOS[sc]['title']}: cross-validating {len(MODEL_NAMES)} models...")

        models = {n: build_estimator(n, cols, balance, n_est, random_state) for n in MODEL_NAMES + [BASELINE_NAME]}
        fold_proba = _cross_validate(models, Xtr, y_train, splits, classes, n_jobs,
                                     progress=lambda f, t: step(base + span * 0.55, t), label=f"{sc}: ")
        # soft-voting ensemble = mean of the four members' probabilities (identical to VotingClassifier, no refit)
        fold_proba[ENSEMBLE_NAME] = [np.mean([fold_proba[n][i] for n in MODEL_NAMES], axis=0) for i in range(len(splits))]
        per_fold, summary, oof = _cv_tables(fold_proba, y_train, splits, classes, cv)

        singles = summary[summary["Model"].isin(MODEL_NAMES)].sort_values("Macro F1 (mean)", ascending=False)
        best_single = str(singles.iloc[0]["Model"])
        ens = _decide_ensemble(per_fold, best_single)
        selected = ENSEMBLE_NAME if ens["adopted"] else best_single
        summary = summary.copy()
        summary["Role"] = np.where(summary["Model"] == selected, "SELECTED",
                                   np.where(summary["Model"] == BASELINE_NAME, "reference",
                                            np.where(summary["Model"] == ENSEMBLE_NAME, "candidate (not adopted)", "candidate")))
        order = {n: i for i, n in enumerate(summary.sort_values("Macro F1 (mean)", ascending=False)["Model"])}
        summary = summary.sort_values("Model", key=lambda s: s.map(order)).reset_index(drop=True)

        pooled = {}
        per_class_cv = []
        for n, p in oof.items():
            pred = np.asarray(classes)[np.argmax(p, axis=1)]
            pooled[n] = confusion_df(y_train, pred, classes)
            rep = per_class_report(y_train, pred, classes)
            rep.insert(0, "Model", n)
            per_class_cv.append(rep)
        per_class_cv = pd.concat(per_class_cv, ignore_index=True)

        # ---- hold-out: the selected model is fitted on the training part and scored ONCE on unseen students
        step(base + span * 0.6, f"{SCENARIOS[sc]['title']}: hold-out test of '{selected}'...")
        fit_train = build_estimator(selected, cols, balance, n_est, random_state).fit(Xtr, y_train)
        ho_proba = fit_train.predict_proba(Xte)
        ho_pred = np.asarray(classes)[np.argmax(ho_proba, axis=1)]
        ho_metrics = metrics_from_proba(y_test.to_numpy(), ho_proba, classes)
        lo, hi = bootstrap_ci(y_test, ho_pred, seed=random_state)
        base_fit = build_estimator(BASELINE_NAME, cols, balance, n_est, random_state).fit(Xtr, y_train)
        base_metrics = metrics_from_proba(y_test.to_numpy(), base_fit.predict_proba(Xte), classes)
        holdout = {"model": selected, "n_students": len(test_idx), "metrics": ho_metrics, "macro_f1_ci95": [lo, hi],
                   "baseline_metrics": base_metrics, "confusion": confusion_df(y_test, ho_pred, classes),
                   "per_class": per_class_report(y_test, ho_pred, classes)}

        # ---- importance (on the hold-out students, using the model fitted on the training part)
        step(base + span * 0.75, f"{SCENARIOS[sc]['title']}: feature importance...")
        importance = permutation_table(fit_train, Xte, y_test, cols, perm_repeats, random_state, n_jobs)

        # ---- extended scenario only: how much do the finance columns add compared with the strict early set?
        sensitivity = None
        if sc == "early_extended":
            sens_cols = fsets["early"]
            sm = build_estimator(best_single, sens_cols, balance, n_est, random_state)
            sp = _cross_validate({best_single: sm}, df.loc[train_idx, sens_cols].reset_index(drop=True), y_train,
                                 splits, classes, n_jobs)[best_single]
            f1s = [metrics_from_proba(y_train.iloc[te].to_numpy(), p, classes)["Macro F1"] for (_, te), p in zip(splits, sp)]
            ref = float(per_fold[per_fold["Model"] == best_single]["Macro F1"].mean())
            sensitivity = {"model": best_single, "removed": TIME_VARYING_FINANCE_COLS, "cv_macro_f1_mean": float(np.mean(f1s)),
                           "cv_macro_f1_std": float(np.std(f1s)), "reference_cv_macro_f1": ref,
                           "delta": float(np.mean(f1s) - ref)}

        # ---- final model on ALL students (for scoring new files); never evaluated on itself
        step(base + span * 0.9, f"{SCENARIOS[sc]['title']}: fitting the final model on all students...")
        Xall = df[cols]
        final_model = build_estimator(selected, cols, balance, n_est, random_state).fit(Xall, y)

        # ---- one prediction per student, always from a model that did not train on that student
        probs = np.zeros((len(df), len(classes)))
        source = np.empty(len(df), dtype=object)
        probs[train_idx] = oof[selected]
        source[train_idx] = "cross-validated (model did not train on this student)"
        probs[test_idx] = ho_proba
        source[test_idx] = "held-out (model did not train on this student)"
        sp_df = pd.DataFrame(probs, columns=[f"P({c})" for c in classes])
        sp_df["Predicted outcome"] = np.asarray(classes)[np.argmax(probs, axis=1)]
        sp_df["Prediction source"] = source

        results["scenarios"][sc] = {
            "info": {**SCENARIOS[sc], "columns_used": cols, "n_features": len(cols),
                     "second_semester_columns_used": [c for c in cols if "2nd sem" in c]},
            "cv": {"summary": summary, "per_fold": per_fold, "confusion_pooled": pooled, "per_class": per_class_cv,
                   "n_students": len(train_idx), "folds": len(splits), "what_it_is":
                   "Cross-validation on the training students only. Used to compare and choose models."},
            "ensemble": ens, "selected_model": selected, "best_single_model": best_single,
            "holdout": holdout, "holdout_what_it_is":
                "One-time test of the selected model on students that were never used for training or model choice.",
            "importance": importance, "sensitivity": sensitivity,
            "student_predictions": sp_df, "final_model": final_model,
        }
        step(base + span, f"{SCENARIOS[sc]['title']}: done")
    step(1.0, "Outcome analysis complete")
    return results


# ---------------------------------------------------------------------------
# Scoring new data, saving and loading
# ---------------------------------------------------------------------------
def predict_outcomes(final_model, df: pd.DataFrame, columns) -> pd.DataFrame:
    """Probabilities for each student in df from a fitted pipeline. Extra columns (e.g. 2nd-semester) are ignored."""
    df = clean_uci_columns(df)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot score: missing column(s) {missing}")
    proba = final_model.predict_proba(df[list(columns)])
    classes = list(final_model.classes_)
    out = pd.DataFrame(proba, columns=[f"P({c})" for c in classes], index=df.index)
    out["Predicted outcome"] = np.asarray(classes)[np.argmax(proba, axis=1)]
    return out


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict("records")
    return str(o)


def save_results(results: dict, out_dir, config_hash: str = "") -> Path:
    """Write tables (CSV), a summary (JSON) and the fitted final models (joblib) to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"meta": {k: v for k, v in results["meta"].items() if k != "validation"}, "config_hash": config_hash,
               "caveats": results["caveats"], "scenarios": {}}
    for sc, r in results["scenarios"].items():
        d = out / sc
        d.mkdir(exist_ok=True)
        r["cv"]["summary"].to_csv(d / "cv_summary.csv", index=False)
        r["cv"]["per_fold"].to_csv(d / "cv_per_fold.csv", index=False)
        r["cv"]["per_class"].to_csv(d / "cv_per_class_pooled.csv", index=False)
        for m, cm in r["cv"]["confusion_pooled"].items():
            cm.to_csv(d / f"cv_confusion_{m.split(' (')[0].replace(' ', '_')}.csv")
        r["holdout"]["confusion"].to_csv(d / "holdout_confusion.csv")
        r["holdout"]["per_class"].to_csv(d / "holdout_per_class.csv", index=False)
        r["importance"].to_csv(d / "permutation_importance.csv", index=False)
        r["student_predictions"].to_csv(d / "student_predictions.csv", index_label="row")
        joblib.dump(r["final_model"], d / "final_model.joblib")
        summary["scenarios"][sc] = {
            "info": r["info"], "selected_model": r["selected_model"], "best_single_model": r["best_single_model"],
            "ensemble": r["ensemble"], "holdout": {k: r["holdout"][k] for k in ("model", "n_students", "metrics",
                                                                                  "macro_f1_ci95", "baseline_metrics")},
            "sensitivity": r["sensitivity"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")
    np.save(out / "split_train_index.npy", results["split"]["train_index"])
    np.save(out / "split_holdout_index.npy", results["split"]["holdout_index"])
    return out


def load_summary(out_dir) -> dict:
    return json.loads((Path(out_dir) / "summary.json").read_text(encoding="utf-8"))


def load_final_model(out_dir, scenario: str):
    return joblib.load(Path(out_dir) / scenario / "final_model.joblib")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def format_report(results: dict) -> str:
    lines = []
    m = results["meta"]
    lines.append(f"Students: {m['n_rows']}  |  classes: {m['class_counts']}  |  CV: {m['cv_folds']}-fold x {m['cv_repeats']}"
                 f"  |  hold-out: {m['n_holdout']} students  |  balance: {m['balance']}")
    for sc, r in results["scenarios"].items():
        lines.append("")
        lines.append(f"=== {r['info']['title']} ({r['info']['n_features']} input columns) ===")
        lines.append("A) CROSS-VALIDATION on the %d training students (used to choose the model):" % r["cv"]["n_students"])
        t = r["cv"]["summary"][["Model", "Macro F1 (mean)", "Macro F1 (std)", "Macro precision (mean)",
                                "Macro recall (mean)", "ROC-AUC (OvR macro) (mean)", "Role"]]
        lines.append(t.round(3).to_string(index=False))
        lines.append("   " + r["ensemble"]["reason"])
        h = r["holdout"]
        lines.append(f"B) HOLD-OUT test of '{h['model']}' on {h['n_students']} unseen students (one-time check):")
        mm = h["metrics"]
        lines.append("   macro-F1 %.3f (95%% CI %.3f-%.3f) | macro precision %.3f | macro recall %.3f | ROC-AUC %.3f | "
                     "accuracy %.3f | baseline macro-F1 %.3f" % (mm["Macro F1"], *h["macro_f1_ci95"], mm["Macro precision"],
                                                                 mm["Macro recall"], mm["ROC-AUC (OvR macro)"], mm["Accuracy"],
                                                                 h["baseline_metrics"]["Macro F1"]))
        lines.append(h["per_class"].round(3).to_string(index=False))
        lines.append(h["confusion"].to_string())
        if r["sensitivity"]:
            s = r["sensitivity"]
            lines.append(f"   Without {', '.join(s['removed'])} (= the strict early set), {s['model']} CV macro-F1 = "
                         f"{s['cv_macro_f1_mean']:.3f} ({s['delta']:+.3f} vs with them).")
        lines.append("   Top features: " + ", ".join(r["importance"]["Feature"].head(5)))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train and evaluate Dropout/Enrolled/Graduate prediction models.")
    ap.add_argument("csv", nargs="?", default="data/student_outcomes.csv")
    ap.add_argument("--out", default="outputs/outcome_model")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--extended", action="store_true", help="also run the optional extended (after-registration) scenario")
    ap.add_argument("--fast", action="store_true", help="smaller forests; for a quick look")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    df, delim = read_uci_csv(a.csv)
    print(f"Read {a.csv}: {df.shape[0]} rows x {df.shape[1]} columns (delimiter '{delim}')")
    if not detect_uci(df):
        print("This file does not look like the UCI dropout dataset.")
        return 2
    scen = DEFAULT_SCENARIOS + (("early_extended",) if a.extended else ())
    res = run_outcome_analysis(df, scenarios=scen, cv=a.folds, repeats=a.repeats, fast=a.fast, n_jobs=a.n_jobs,
                               progress=lambda f, t: print(f"[{f:4.0%}] {t}", flush=True))
    print("\n" + format_report(res))
    cfg = {"cv": a.folds, "repeats": a.repeats, "fast": a.fast, "scenarios": list(scen)}
    out = save_results(res, a.out, fingerprint(df, cfg))
    print(f"\nSaved tables, summary.json and models to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
