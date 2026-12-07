import sys, time, traceback, io
import pandas as pd
from streamlit.testing.v1 import AppTest
import app as E
import make_user

PW = "correct-horse-battery"
HASH = make_user.make_hash(PW)
SECRETS = {"edulens": {"users": {
    "prof_test": {"name": "Prof. Test", "roles": ["Faculty Member", "Course Coordinator"], "password_hash": HASH},
    "coord_only": {"name": "Coord Only", "roles": ["Course Coordinator"], "password_hash": HASH}}}}
results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))

def new_app():
    at = AppTest.from_file("app.py", default_timeout=90)
    at.secrets["edulens"] = SECRETS["edulens"]
    return at

def errs(at): return [e.value for e in at.error]
def exc(at): return [str(e.value) for e in at.exception]

# ---------- 2. backend integration with both samples ----------
frames = {}
for key, f in {"mtech": "Mtechlabeldataset_sample.csv", "xapi": "xAPI-Edu-Data_sample.csv"}.items():
    raw, err = E.read_csv_bytes(open(f, "rb").read()); v = E.validate_upload(raw)
    check(f"{key}: read + validate OK", err is None and not v["errors"] and v["kind"] == key, v["errors"])
    steps = []
    A = E.build_analysis(f, raw, progress=lambda p, t: steps.append(p))
    check(f"{key}: progress callback ran in order", steps == sorted(steps) and steps[-1] == 100, steps)
    frames[key] = A
    df = A["df"]
    exp = ((df.cluster == "At-Risk") | (df.Grade == "F")).sum()
    check(f"{key}: intervention list = At-Risk OR Grade F ({exp})", int(df["In intervention list"].sum()) == exp)
    f_all = df[df.Grade == "F"]
    check(f"{key}: every Grade F student is in the intervention list ({len(f_all)})", bool(f_all["In intervention list"].all()))
    check(f"{key}: only two tiers (K=2)", set(df.cluster.unique()) <= {"High-Performing", "At-Risk"}, df.cluster.unique().tolist())
    fl = E.results_table(A, "processed", only_flagged=True)
    check(f"{key}: flagged export row count matches", len(fl) == exp)
    ro, rp = E.results_table(A, "original"), E.results_table(A, "processed")
    check(f"{key}: Value_Basis labels distinguish original/processed", ro["Value_Basis"].iloc[0].startswith("Original") and rp["Value_Basis"].iloc[0].startswith("Processed"))
    feats = A["features"]
    same_orig = all((ro[c].astype(str).values == A["orig"][c].astype(str).values).all() for c in feats)
    check(f"{key}: original export equals uploaded values", same_orig)
    check(f"{key}: summary csv builds", len(E.to_csv_bytes(E.class_summary(A))) > 100)
    csv = E.to_csv_bytes(ro); back = pd.read_csv(io.BytesIO(csv), encoding="utf-8-sig"); check(f"{key}: exported CSV round-trips", len(back) == A["n"])
print("sizes", {k: (v["n"], int(v["df"]["In intervention list"].sum()), v["df"].Grade.value_counts().to_dict(), v["df"].cluster.value_counts().to_dict()) for k, v in frames.items()})

# ---- extra checks for the new backend code ----
import pipeline as P, analysis as A
for key, f in {"mtech": "Mtechlabeldataset_sample.csv", "xapi": "xAPI-Edu-Data_sample.csv"}.items():
    raw0 = pd.read_csv(f)
    prep = P.preprocess(raw0)
    df0, _, m0 = P.run_kmeans(prep)
    check(f"{key}: default preprocess still works, metrics has CH", "calinski_harabasz" in m0)
    check(f"{key}: evaluate_k_values has Calinski-Harabasz", "Calinski-Harabasz" in P.evaluate_k_values(prep["X_scaled"]).columns)
    check(f"{key}: minmax scaling runs", len(P.preprocess(raw0, scaling="minmax")["df"]) == len(raw0))
    check(f"{key}: drop_duplicates runs", P.preprocess(raw0, drop_duplicates=True)["n_duplicates_removed"] >= 0)
    r = A.run_classification_suite(prep, df0)
    check(f"{key}: classifier table has 5 models", len(r["comparison"]["table"]) == 5)
    check(f"{key}: explanation produced ({r['explanation']['method']})", len(r["explanation"]["importance"]) > 0)
    check(f"{key}: SMOTE path runs", A.compare_classifiers(prep["X_scaled"], df0.kmeans_label, balance="smote")["balance_used"] in ("smote", "class_weight"))
    print(key, "shap installed:", A.HAS_SHAP, "| imblearn installed:", A.HAS_IMBLEARN, "| SMOTE used:", A.compare_classifiers(prep["X_scaled"], df0.kmeans_label, balance="smote")["balance_used"])
    print(r["explanation"]["importance"].head(3).round(3).to_string(index=False))


# ---- dashboard analysis (one call for the correlation / classifier / SHAP pages) ----
for key, f in {"mtech": "Mtechlabeldataset_sample.csv", "xapi": "xAPI-Edu-Data_sample.csv"}.items():
    prep = P.preprocess(pd.read_csv(f)); dfk, _, _ = P.run_kmeans(prep)
    dash = A.run_dashboard_analysis(prep["X_scaled"], dfk["kmeans_label"], prep["available_cols"], dfk)
    check(f"{key}: dashboard analysis has no errors", not dash["errors"], dash["errors"])
    check(f"{key}: dashboard analysis has correlation, classifiers and explanation",
          dash["correlation"] is not None and dash["classifiers"] is not None and dash["explanation"] is not None)
    check(f"{key}: dashboard analysis best model reported", dash["best"] is not None and dash["best"]["F1"] > 0.5)
    print(key, "dashboard analysis took", dash["seconds"], "s | explanation:", dash["explanation"]["method"])

# ---- tier naming: a feature where higher is worse must lower a cluster's score ----
_toy = pd.DataFrame({"kmeans_label": [0, 0, 1, 1], "raisedhands": [50, 50, 50, 50], "StudentAbsenceDays": [0, 0, 1, 1]})
_sc = P._cluster_performance_scores(_toy, "kmeans_label", ["raisedhands", "StudentAbsenceDays"])
check("more absence days gives a LOWER cluster score (higher-is-worse feature inverted)", _sc[0] > _sc[1], _sc)

fails = [r for r in results if not r[1]]
print(f"\n{len(results)-len(fails)}/{len(results)} passed"); sys.exit(1 if fails else 0)
