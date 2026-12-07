"""
oulad_prep.py - one-time preprocessing of the Open University Learning Analytics Dataset (OULAD).

WHY THIS FILE EXISTS
    studentVle.csv is about 433 MB (roughly 10.6 million click records). Reading it every time
    the dashboard starts is slow. This script reads the raw OULAD files ONCE, in chunks, builds
    one small table (one row per student x module x presentation) and saves it as Parquet.
    The dashboard then loads that small file and never touches the raw files again.

USAGE (run from the project folder, with the raw OULAD CSV files in data/oulad/)
    python oulad_prep.py                       # process only if the raw files changed
    python oulad_prep.py --force               # reprocess even if nothing changed
    python oulad_prep.py --csv                 # also write a compressed CSV copy (oulad_student_level.csv.gz)
    python oulad_prep.py --raw-dir D:\\oulad    # raw files somewhere else
    python oulad_prep.py --check               # only say whether the processed file is up to date

OUTPUT (data/oulad_processed/)
    oulad_student_level.parquet     the compact student-level dataset (this is what the app loads)
    oulad_student_level.meta.json   source, method, row count, columns, outcome counts, file signatures

RAW FILES NEEDED (standard OULAD names, https://analyse.kmi.open.ac.uk/open_dataset)
    studentInfo.csv, studentRegistration.csv, studentAssessment.csv, assessments.csv,
    studentVle.csv, vle.csv

HONESTY RULES FOLLOWED
    * Nothing is invented. OULAD has no attendance column, so none is created.
    * Clicks / active days are 0 only when the student has NO click record at all. This is marked
      with has_vle_record = False so it can always be told apart.
    * Assessment scores stay empty (NaN) when a student submitted nothing. They are never set to 0.
    * final_result (Pass / Distinction / Fail / Withdrawn) is the real outcome from the source.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_VERSION = "1.2"
DEFAULT_RAW_DIR = Path("data") / "oulad"
DEFAULT_OUT_DIR = Path("data") / "oulad_processed"
OUT_NAME = "oulad_student_level"
PARQUET_NAME = f"{OUT_NAME}.parquet"
CSV_NAME = f"{OUT_NAME}.csv.gz"
META_NAME = f"{OUT_NAME}.meta.json"
WEEKLY_NAME = "oulad_weekly_clicks.parquet"          # student x week clicks (for engagement trends)
ASSESS_NAME = "oulad_assessment_detail.parquet"      # one row per submitted assessment (for score trends)
WEEK_MIN, WEEK_MAX = -4, 45                          # weeks outside this range are pooled into the end weeks

KEYS = ["code_module", "code_presentation", "id_student"]
TOP_ACTIVITY_TYPES = 8          # separate click columns for the 8 busiest activity types, rest grouped
EARLY_WINDOW_DAYS = 28          # "first 4 weeks" of the presentation (day 0 .. 27)
LOW_SCORE_CUTOFF = 40           # OULAD pass mark for an assessment

SOURCE_INFO = {
    "name": "Open University Learning Analytics Dataset (OULAD)",
    "citation": "Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017). Open University Learning Analytics "
                "dataset. Scientific Data 4, 170171.",
    "url": "https://analyse.kmi.open.ac.uk/open_dataset",
    "licence": "CC BY 4.0",
}

REQUIRED_COLUMNS = {
    "studentInfo.csv": ["code_module", "code_presentation", "id_student", "gender", "region",
                        "highest_education", "imd_band", "age_band", "num_of_prev_attempts",
                        "studied_credits", "disability", "final_result"],
    "studentRegistration.csv": ["code_module", "code_presentation", "id_student",
                                "date_registration", "date_unregistration"],
    "studentAssessment.csv": ["id_assessment", "id_student", "date_submitted", "is_banked", "score"],
    "assessments.csv": ["code_module", "code_presentation", "id_assessment", "assessment_type",
                        "date", "weight"],
    "studentVle.csv": ["code_module", "code_presentation", "id_student", "id_site", "date",
                       "sum_click"],
    "vle.csv": ["id_site", "activity_type"],
}

CATEGORICAL_COLUMNS = ["code_module", "code_presentation", "gender", "region", "highest_education",
                       "imd_band", "age_band", "disability", "final_result"]

# Which columns are close to the final outcome and should NOT be used as clustering inputs if you
# want groups that are independent of the outcome.
OUTCOME_RELATED_COLUMNS = ["final_result", "unregistered", "date_unregistration", "exam_score",
                           "n_assessments_submitted", "submission_rate"]


def _log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------------------------
# Source checks and change detection
# ----------------------------------------------------------------------------------------------
def source_signature(raw_dir: Path) -> dict:
    """Size + modified time of each raw file. Cheap to compute (no 433 MB read)."""
    sig = {}
    for name in REQUIRED_COLUMNS:
        p = Path(raw_dir) / name
        if p.exists():
            st = p.stat()
            sig[name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return sig


def check_sources(raw_dir: Path) -> None:
    """Stop early with a clear message if a file or a column is missing."""
    raw_dir = Path(raw_dir)
    missing = [n for n in REQUIRED_COLUMNS if not (raw_dir / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing OULAD file(s) in '{raw_dir}': {', '.join(missing)}.\n"
            f"Download the dataset from {SOURCE_INFO['url']} and unzip all CSV files into that folder, "
            f"or pass --raw-dir.")
    for name, needed in REQUIRED_COLUMNS.items():
        header = pd.read_csv(raw_dir / name, nrows=0).columns.tolist()
        absent = [c for c in needed if c not in header]
        if absent:
            raise ValueError(f"{name} is missing expected column(s): {', '.join(absent)}. "
                             f"Found columns: {', '.join(header)}.")


def is_up_to_date(raw_dir: Path = DEFAULT_RAW_DIR, out_dir: Path = DEFAULT_OUT_DIR):
    """Return (True/False, reason). True means the processed file matches the raw files."""
    out_dir = Path(out_dir)
    pq, meta_path = out_dir / PARQUET_NAME, out_dir / META_NAME
    if not (pq.exists() or (out_dir / CSV_NAME).exists()) or not meta_path.exists():
        return False, "processed file not found"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "metadata file unreadable"
    if meta.get("script_version") != SCRIPT_VERSION:
        return False, "preprocessing script version changed"
    for e in (meta.get("extra_files") or {}).values():
        if not (out_dir / e["file"]).exists():
            return False, f"{e['file']} is missing"
    if not Path(raw_dir).exists():
        return True, "raw files not present (using the existing processed file)"
    if meta.get("source_signature") != source_signature(raw_dir):
        return False, "raw OULAD files changed"
    return True, "processed file matches the raw files"


# ----------------------------------------------------------------------------------------------
# studentVle.csv  (the big one) - chunked aggregation
# ----------------------------------------------------------------------------------------------
def _consolidate(parts: list, group_cols: list) -> list:
    df = pd.concat(parts, ignore_index=True)
    return [df.groupby(group_cols, sort=False, observed=True)["clicks"].sum().reset_index()]


def aggregate_vle(raw_dir: Path, mod_codes: list, pres_codes: list, chunksize: int):
    """Read studentVle.csv in chunks and return per (module, presentation, student) engagement."""
    raw_dir = Path(raw_dir)
    vle = pd.read_csv(raw_dir / "vle.csv", usecols=["id_site", "activity_type"])
    act_names = sorted(vle["activity_type"].dropna().unique().tolist())
    act_code = {a: i for i, a in enumerate(act_names)}
    unknown_code = len(act_names)
    act_names.append("unknown")
    site_to_act = vle.drop_duplicates("id_site").set_index("id_site")["activity_type"].map(act_code)
    mod_map = {m: i for i, m in enumerate(mod_codes)}
    pres_map = {p: i for i, p in enumerate(pres_codes)}

    daily_parts, act_parts = [], []
    pending_rows = 0
    rows_read = rows_dropped = 0
    click_sum_kept = 0
    t0 = time.time()

    reader = pd.read_csv(
        raw_dir / "studentVle.csv",
        usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
        dtype={"code_module": "string", "code_presentation": "string", "id_student": "int64",
               "id_site": "int64", "date": "int32", "sum_click": "int64"},
        chunksize=chunksize,
    )
    for i, chunk in enumerate(reader, start=1):
        rows_read += len(chunk)
        m = chunk["code_module"].map(mod_map)
        p = chunk["code_presentation"].map(pres_map)
        ok = (m.notna() & p.notna()).to_numpy()
        if not ok.all():
            rows_dropped += int((~ok).sum())
            chunk, m, p = chunk[ok], m[ok], p[ok]
        if chunk.empty:
            continue
        base = pd.DataFrame({
            "m": m.to_numpy(np.int8), "p": p.to_numpy(np.int8),
            "s": chunk["id_student"].to_numpy(np.int64),
        })
        clicks = chunk["sum_click"].to_numpy(np.int64)
        click_sum_kept += int(clicks.sum())

        d = base.copy()
        d["date"] = chunk["date"].to_numpy(np.int32)
        d["clicks"] = clicks
        daily = d.groupby(["m", "p", "s", "date"], sort=False)["clicks"].sum().reset_index()

        a = base.copy()
        a["a"] = chunk["id_site"].map(site_to_act).fillna(unknown_code).to_numpy(np.int16)
        a["clicks"] = clicks
        act = a.groupby(["m", "p", "s", "a"], sort=False)["clicks"].sum().reset_index()

        daily_parts.append(daily)
        act_parts.append(act)
        pending_rows += len(daily)
        if pending_rows > 6_000_000:       # keep memory bounded
            daily_parts = _consolidate(daily_parts, ["m", "p", "s", "date"])
            act_parts = _consolidate(act_parts, ["m", "p", "s", "a"])
            pending_rows = len(daily_parts[0])
        if i % 5 == 0:
            _log(f"    studentVle: {rows_read:,} rows read ({time.time() - t0:.0f}s)")

    if not daily_parts:
        raise ValueError("studentVle.csv has no usable rows (module/presentation codes not found "
                         "in studentInfo.csv).")
    daily = _consolidate(daily_parts, ["m", "p", "s", "date"])[0]
    act = _consolidate(act_parts, ["m", "p", "s", "a"])[0]
    _log(f"    studentVle: finished, {rows_read:,} rows read in {time.time() - t0:.0f}s"
         + (f" ({rows_dropped:,} rows skipped: module/presentation not in studentInfo)" if rows_dropped else ""))

    gk = ["m", "p", "s"]
    wk = daily[["m", "p", "s", "clicks"]].copy()
    wk["week"] = (daily["date"] // 7).clip(WEEK_MIN, WEEK_MAX).astype(np.int16)
    weekly = wk.groupby(gk + ["week"], sort=False)["clicks"].sum().reset_index()
    weekly["student_key"] = (weekly["s"].astype(str) + "-"
                             + np.array(mod_codes, dtype=object)[weekly["m"].to_numpy()].astype(str) + "-"
                             + np.array(pres_codes, dtype=object)[weekly["p"].to_numpy()].astype(str))
    weekly = weekly[["student_key", "week", "clicks"]]
    weekly["clicks"] = pd.to_numeric(weekly["clicks"], downcast="integer")
    g = daily.groupby(gk, sort=False)
    feat = g.agg(total_clicks=("clicks", "sum"), active_days=("date", "size"),
                 first_activity_day=("date", "min"), last_activity_day=("date", "max"))
    daily["week"] = daily["date"] // 7
    feat["active_weeks"] = daily.groupby(gk, sort=False)["week"].nunique()
    early = daily[(daily["date"] >= 0) & (daily["date"] < EARLY_WINDOW_DAYS)]
    feat["clicks_first_4_weeks"] = early.groupby(gk, sort=False)["clicks"].sum()
    before = daily[daily["date"] < 0]
    feat["clicks_before_start"] = before.groupby(gk, sort=False)["clicks"].sum()
    feat[["clicks_first_4_weeks", "clicks_before_start"]] = (
        feat[["clicks_first_4_weeks", "clicks_before_start"]].fillna(0))
    feat["clicks_per_active_day"] = feat["total_clicks"] / feat["active_days"]

    # clicks by activity type: the busiest types get their own column, the rest are grouped
    piv = act.set_index(gk + ["a"])["clicks"].unstack("a", fill_value=0)
    feat["n_activity_types"] = (piv > 0).sum(axis=1)
    totals = piv.sum().drop(labels=[unknown_code], errors="ignore").sort_values(ascending=False)
    top_codes = totals.head(TOP_ACTIVITY_TYPES).index.tolist()
    used = []
    for c in top_codes:
        name = "clicks_" + re.sub(r"\W+", "_", act_names[c].lower()).strip("_")
        feat[name] = piv[c]
        used.append(name)
    other_cols = [c for c in piv.columns if c not in top_codes]
    feat["clicks_other_activities"] = piv[other_cols].sum(axis=1) if other_cols else 0
    used.append("clicks_other_activities")

    feat = feat.reset_index()
    feat["code_module"] = np.array(mod_codes, dtype=object)[feat["m"].to_numpy()]
    feat["code_presentation"] = np.array(pres_codes, dtype=object)[feat["p"].to_numpy()]
    feat = feat.rename(columns={"s": "id_student"}).drop(columns=["m", "p"])

    check = int(feat["total_clicks"].sum())
    if check != click_sum_kept:
        raise RuntimeError(f"Click totals do not match after aggregation ({check} vs {click_sum_kept}).")
    if int(weekly["clicks"].sum()) != click_sum_kept:
        raise RuntimeError("Weekly click totals do not match the raw click total.")
    info = {"vle_rows_read": rows_read, "vle_rows_skipped": rows_dropped,
            "total_clicks": check, "activity_columns": used, "weekly": weekly}
    return feat, info


# ----------------------------------------------------------------------------------------------
# Assessments
# ----------------------------------------------------------------------------------------------
def aggregate_assessments(raw_dir: Path):
    """Per student x module x presentation. Coursework (TMA/CMA) and Exam are kept separate.

    Returns (student_features, available, detail) where `available` is the number of coursework
    assessments each module presentation has. It is joined to ALL students later (including
    students who submitted nothing), so submission_rate is a real 0 for them.
    """
    raw_dir = Path(raw_dir)
    sa = pd.read_csv(raw_dir / "studentAssessment.csv",
                     usecols=["id_assessment", "id_student", "date_submitted", "score"])
    asm = pd.read_csv(raw_dir / "assessments.csv",
                      usecols=["code_module", "code_presentation", "id_assessment",
                               "assessment_type", "date", "weight"])
    for c in ["score", "date_submitted"]:
        sa[c] = pd.to_numeric(sa[c], errors="coerce")
    for c in ["date", "weight"]:
        asm[c] = pd.to_numeric(asm[c], errors="coerce")

    m = sa.merge(asm, on="id_assessment", how="inner")
    is_exam = m["assessment_type"].eq("Exam")

    # how many coursework assessments exist for each module presentation (denominator)
    cw_asm = asm[~asm["assessment_type"].eq("Exam")]
    available = (cw_asm.groupby(["code_module", "code_presentation"]).size()
                 .rename("n_assessments_available").reset_index())

    cw = m[~is_exam].copy()
    cw["sw"] = cw["score"] * cw["weight"]
    cw["w_scored"] = cw["weight"].where(cw["score"].notna())
    cw["late"] = (cw["date_submitted"] > cw["date"]).fillna(False)
    cw["low"] = cw["score"] < LOW_SCORE_CUTOFF
    out = cw.groupby(KEYS, sort=False).agg(
        n_assessments_submitted=("id_assessment", "count"),
        avg_score=("score", "mean"),
        _sw=("sw", "sum"), _w=("w_scored", "sum"),
        n_late_submissions=("late", "sum"),
        n_low_scores=("low", "sum"),
    ).reset_index()
    out["weighted_score"] = np.where(out["_w"] > 0, out["_sw"] / out["_w"].where(out["_w"] > 0), np.nan)
    out = out.drop(columns=["_sw", "_w"])

    exam = (m[is_exam].groupby(KEYS, sort=False)["score"].mean().rename("exam_score").reset_index())
    out = out.merge(exam, on=KEYS, how="outer")
    out["id_student"] = out["id_student"].astype("int64")

    detail = m[["code_module", "code_presentation", "id_student", "assessment_type", "date",
                "date_submitted", "weight", "score"]].copy()
    detail["student_key"] = (detail["id_student"].astype(str) + "-" + detail["code_module"].astype(str)
                             + "-" + detail["code_presentation"].astype(str))
    detail["late"] = (detail["date_submitted"] > detail["date"]).fillna(False)
    detail = detail.rename(columns={"date": "due_day", "date_submitted": "submitted_day"})
    detail = detail[["student_key", "assessment_type", "due_day", "submitted_day", "weight", "score", "late"]]
    for c in ["due_day", "submitted_day", "weight", "score"]:
        detail[c] = detail[c].astype("float32")
    detail["assessment_type"] = detail["assessment_type"].astype("category")
    return out, available, detail


# ----------------------------------------------------------------------------------------------
# Build, compact and save
# ----------------------------------------------------------------------------------------------
def _compact(df: pd.DataFrame) -> pd.DataFrame:
    """Efficient data types (smaller file, less memory)."""
    for c in df.columns:
        s = df[c]
        if c in CATEGORICAL_COLUMNS:
            df[c] = s.astype("category")
        elif pd.api.types.is_bool_dtype(s):
            continue
        elif pd.api.types.is_integer_dtype(s):
            df[c] = pd.to_numeric(s, downcast="integer")
        elif pd.api.types.is_float_dtype(s):
            df[c] = s.astype("float32")
    return df


def build_student_table(raw_dir: Path, chunksize: int = 500_000):
    raw_dir = Path(raw_dir)
    _log("[1/4] Reading studentInfo and studentRegistration...")
    info = pd.read_csv(raw_dir / "studentInfo.csv", usecols=REQUIRED_COLUMNS["studentInfo.csv"])
    info = info.drop_duplicates(KEYS)
    reg = pd.read_csv(raw_dir / "studentRegistration.csv",
                      usecols=REQUIRED_COLUMNS["studentRegistration.csv"]).drop_duplicates(KEYS)
    for c in ["date_registration", "date_unregistration"]:
        reg[c] = pd.to_numeric(reg[c], errors="coerce")
    reg["unregistered"] = reg["date_unregistration"].notna()

    mod_codes = sorted(info["code_module"].unique().tolist())
    pres_codes = sorted(info["code_presentation"].unique().tolist())

    _log("[2/4] Aggregating studentVle.csv in chunks (this is the slow, one-time step)...")
    vle_feat, vle_info = aggregate_vle(raw_dir, mod_codes, pres_codes, chunksize)

    _log("[3/4] Aggregating assessments...")
    asm_feat, available, asm_detail = aggregate_assessments(raw_dir)

    _log("[4/4] Joining tables and compacting data types...")
    df = (info.merge(reg, on=KEYS, how="left")
              .merge(vle_feat, on=KEYS, how="left")
              .merge(asm_feat, on=KEYS, how="left")
              .merge(available, on=["code_module", "code_presentation"], how="left"))

    df["has_vle_record"] = df["total_clicks"].notna()
    zero_if_none = ["total_clicks", "active_days", "active_weeks", "n_activity_types",
                    "clicks_first_4_weeks", "clicks_before_start"] + vle_info["activity_columns"]
    df[zero_if_none] = df[zero_if_none].fillna(0)
    df["n_assessments_submitted"] = df["n_assessments_submitted"].fillna(0)
    df["n_late_submissions"] = df["n_late_submissions"].fillna(0)
    df["n_low_scores"] = df["n_low_scores"].fillna(0)
    count_cols = zero_if_none + ["n_assessments_submitted", "n_late_submissions", "n_low_scores"]
    df[count_cols] = df[count_cols].astype("int64")      # counts stay whole numbers
    # submission_rate for students with no submissions is a real 0, not an invention
    df["submission_rate"] = np.where(df["n_assessments_available"] > 0,
                                     df["n_assessments_submitted"] / df["n_assessments_available"],
                                     np.nan)
    df.insert(0, "student_key", (df["id_student"].astype(str) + "-" + df["code_module"].astype(str)
                                 + "-" + df["code_presentation"].astype(str)))
    if df["student_key"].duplicated().any():
        raise RuntimeError("Duplicate student_key found: expected one row per student/module/presentation.")

    first = ["student_key", "code_module", "code_presentation", "id_student"]
    outcome = ["final_result"]
    rest = [c for c in df.columns if c not in first + outcome]
    df = _compact(df[first + rest + outcome].reset_index(drop=True))
    keys = set(df["student_key"])
    weekly = vle_info.pop("weekly")
    extras = {"weekly": weekly[weekly["student_key"].isin(keys)].reset_index(drop=True),
              "assessments": asm_detail[asm_detail["student_key"].isin(keys)].reset_index(drop=True)}
    return df, vle_info, extras


def save_outputs(df: pd.DataFrame, vle_info: dict, raw_dir: Path, out_dir: Path, write_csv: bool,
                 extras: dict | None = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / PARQUET_NAME
    csv_path = out_dir / CSV_NAME
    parquet_ok = True
    try:
        try:
            df.to_parquet(pq_path, index=False, compression="zstd")
        except ImportError:
            raise
        except Exception:
            df.to_parquet(pq_path, index=False, compression="snappy")
    except ImportError:
        parquet_ok = False
        write_csv = True
        _log("  pyarrow is not installed, so a compressed CSV is saved instead "
             "(run: pip install pyarrow  for the smaller, faster Parquet file).")
    if write_csv:
        df.to_csv(csv_path, index=False, compression="gzip")
    main_path = pq_path if parquet_ok else csv_path

    extra_meta = {}
    for tag, frame, fname in [("weekly_clicks", (extras or {}).get("weekly"), WEEKLY_NAME),
                              ("assessment_detail", (extras or {}).get("assessments"), ASSESS_NAME)]:
        if frame is None:
            continue
        path = out_dir / fname
        if parquet_ok:
            frame.to_parquet(path, index=False)
        else:
            path = out_dir / (fname.replace(".parquet", ".csv.gz"))
            frame.to_csv(path, index=False, compression="gzip")
        extra_meta[tag] = {"file": path.name, "rows": int(len(frame)), "bytes": path.stat().st_size}

    groups = {
        "identifiers": ["student_key", "code_module", "code_presentation", "id_student"],
        "demographics": ["gender", "region", "highest_education", "imd_band", "age_band",
                         "disability", "num_of_prev_attempts", "studied_credits"],
        "registration": ["date_registration", "date_unregistration", "unregistered"],
        "engagement": ["has_vle_record", "total_clicks", "active_days", "active_weeks",
                       "first_activity_day", "last_activity_day", "clicks_per_active_day",
                       "clicks_first_4_weeks", "clicks_before_start", "n_activity_types"]
                      + vle_info["activity_columns"],
        "assessment": ["n_assessments_available", "n_assessments_submitted", "submission_rate",
                       "avg_score", "weighted_score", "n_late_submissions", "n_low_scores",
                       "exam_score"],
        "outcome": ["final_result"],
    }
    meta = {
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "source": SOURCE_INFO,
        "source_files": list(REQUIRED_COLUMNS),
        "source_signature": source_signature(raw_dir),
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_students_unique": int(df["id_student"].nunique()),
        "grain": "one row per student x module x presentation",
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "feature_groups": {k: [c for c in v if c in df.columns] for k, v in groups.items()},
        "outcome_related_columns": [c for c in OUTCOME_RELATED_COLUMNS if c in df.columns],
        "outcome_counts": {str(k): int(v) for k, v in df["final_result"].value_counts().items()},
        "students_without_vle_record": int((~df["has_vle_record"]).sum()),
        "students_without_any_score": int(df["avg_score"].isna().sum()),
        "vle_rows_read": vle_info["vle_rows_read"],
        "vle_rows_skipped": vle_info["vle_rows_skipped"],
        "total_clicks": vle_info["total_clicks"],
        "extra_files": extra_meta,
        "data_file": main_path.name,
        "data_file_bytes": main_path.stat().st_size,
        "method": [
            "studentVle.csv read in chunks; clicks summed per student x module x presentation.",
            "active_days = number of distinct days with at least one click; active_weeks = distinct weeks.",
            "clicks_first_4_weeks = clicks on day 0..27; clicks_before_start = clicks on negative days.",
            "Activity-type clicks come from vle.csv; the 8 busiest types have their own column, "
            "the rest are summed in clicks_other_activities.",
            "Coursework (TMA/CMA) score columns exclude the Exam; exam_score is kept separately.",
            "weighted_score = sum(score x weight) / sum(weight) over scored coursework only.",
            "Students with no click record have clicks = 0 and has_vle_record = False; "
            "students with no scored work have empty (NaN) scores, never 0.",
            "No attendance is created: OULAD does not contain attendance.",
        ],
        "note_on_outcome_related_columns": (
            "final_result is the real dataset outcome. unregistered, exam_score, "
            "n_assessments_submitted and submission_rate are close to the outcome (a withdrawn student "
            "stops submitting), so avoid them as clustering inputs if the groups should be independent "
            "of the outcome."),
    }
    (out_dir / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run(raw_dir=DEFAULT_RAW_DIR, out_dir=DEFAULT_OUT_DIR, force=False, write_csv=False,
        chunksize=500_000):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    if not force:
        ok, reason = is_up_to_date(raw_dir, out_dir)
        if ok and (not write_csv or (out_dir / CSV_NAME).exists()):
            _log(f"Nothing to do: {reason}. Use --force to rebuild.")
            return json.loads((out_dir / META_NAME).read_text(encoding="utf-8"))
        _log(f"Processing needed: {reason}.")
    check_sources(raw_dir)
    t0 = time.time()
    df, vle_info, extras = build_student_table(raw_dir, chunksize)
    meta = save_outputs(df, vle_info, raw_dir, out_dir, write_csv, extras)
    _log("\nDone in {:.0f}s".format(time.time() - t0))
    _log(f"  Rows: {meta['n_rows']:,}   Columns: {meta['n_columns']}   Unique students: {meta['n_students_unique']:,}")
    _log(f"  File: {out_dir / meta['data_file']}  ({meta['data_file_bytes'] / 1e6:.1f} MB)")
    for tag, e in meta.get("extra_files", {}).items():
        _log(f"  {tag}: {e['rows']:,} rows ({e['bytes'] / 1e6:.1f} MB) -> {e['file']}")
    _log(f"  Real outcomes (final_result): {meta['outcome_counts']}")
    _log(f"  Students with no click record: {meta['students_without_vle_record']:,}; "
         f"with no scored coursework: {meta['students_without_any_score']:,}")
    return meta


# ----------------------------------------------------------------------------------------------
# Used by the dashboard: load the small processed file (never the raw files)
# ----------------------------------------------------------------------------------------------
def load_processed(out_dir=DEFAULT_OUT_DIR) -> pd.DataFrame:
    out_dir = Path(out_dir)
    pq = out_dir / PARQUET_NAME
    if pq.exists():
        return pd.read_parquet(pq)
    gz = out_dir / CSV_NAME
    if gz.exists():
        return pd.read_csv(gz, dtype={c: "category" for c in CATEGORICAL_COLUMNS})
    raise FileNotFoundError(
        f"Processed OULAD file not found in '{out_dir}'. Run once:  python oulad_prep.py")


def processed_dir() -> Path:
    """Folder holding the processed files. EDULENS_OULAD_DIR overrides the default (used by the tests)."""
    return Path(os.environ.get("EDULENS_OULAD_DIR", str(DEFAULT_OUT_DIR)))


def _load_optional(out_dir, name):
    out_dir = Path(out_dir)
    p = out_dir / name
    if p.exists():
        return pd.read_parquet(p)
    gz = out_dir / name.replace(".parquet", ".csv.gz")
    return pd.read_csv(gz) if gz.exists() else None


def load_weekly(out_dir=None):
    """Student x week click table, or None if the processed folder was built by an older version."""
    return _load_optional(out_dir or processed_dir(), WEEKLY_NAME)


def load_assessment_detail(out_dir=None):
    """One row per submitted assessment, or None if not present."""
    return _load_optional(out_dir or processed_dir(), ASSESS_NAME)


def load_metadata(out_dir=DEFAULT_OUT_DIR) -> dict:
    p = Path(out_dir) / META_NAME
    if not p.exists():
        raise FileNotFoundError(f"Metadata file not found: {p}. Run once:  python oulad_prep.py")
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preprocess raw OULAD files into one compact student-level file.")
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="folder with the raw OULAD CSV files")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="folder for the processed file")
    ap.add_argument("--force", action="store_true", help="reprocess even if the raw files are unchanged")
    ap.add_argument("--csv", action="store_true", help="also write a compressed CSV copy")
    ap.add_argument("--chunksize", type=int, default=500_000, help="rows per chunk of studentVle.csv")
    ap.add_argument("--check", action="store_true", help="only report whether the processed file is up to date")
    a = ap.parse_args(argv)
    if a.check:
        ok, reason = is_up_to_date(Path(a.raw_dir), Path(a.out_dir))
        _log(("UP TO DATE: " if ok else "NEEDS PROCESSING: ") + reason)
        return 0 if ok else 1
    try:
        run(a.raw_dir, a.out_dir, a.force, a.csv, a.chunksize)
    except (FileNotFoundError, ValueError) as e:
        _log(f"\nERROR: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
