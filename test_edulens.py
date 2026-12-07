"""
EduLens test (Streamlit AppTest, no browser needed).

    python test_edulens.py          (expect: all checks PASS, exit code 0; takes about 2-4 minutes)

It builds a SMALL FAKE OULAD-shaped dataset in a temporary folder (so it never touches your real data),
runs oulad_prep.py on it and then checks:
  1. Config      : roles, pages, routes, no open sign-up.
  2. Preprocess  : processed files exist, a second run does nothing, weekly clicks add up to total clicks.
  3. Engine      : outcome columns are never clustering inputs; three algorithms and four metrics are calculated.
  4. Login       : wrong password, correct login, student ID carried into the session.
  5. Faculty     : Load OULAD, every OULAD page opens, cluster analysis runs and shows real tables.
  6. STUDENT     : only "My Profile"; sees only their own ID; cannot reach faculty pages; unlinked account is refused.
  7. Existing    : the MTech and xAPI sample files still run through every original page.
  8. Accounts    : make_user writes a student_id only for Student accounts.

Note: AppTest cannot drive st.file_uploader or click rows in a table, so those two things still need one manual
look in the browser.
"""
import logging
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
for _name in ("streamlit", "streamlit.runtime", "streamlit.runtime.scriptrunner_utils.script_run_context",
              "streamlit.runtime.state.session_state_proxy"):
    logging.getLogger(_name).setLevel(logging.ERROR)

TMP = Path(tempfile.mkdtemp(prefix="edulens_test_"))
RAW, OUT = TMP / "raw", TMP / "processed"
os.environ["EDULENS_OULAD_DIR"] = str(OUT)

from streamlit.testing.v1 import AppTest  # noqa: E402

import app as E  # noqa: E402
import cluster_engine as CE  # noqa: E402
import make_user  # noqa: E402
import oulad_dashboard as O  # noqa: E402
import oulad_prep as OP  # noqa: E402

PW = "correct-horse-battery"
HASH = make_user.make_hash(PW)
STUDENT_ID = 500007
SECRETS = {"users": {
    "prof_test": {"name": "Prof. Test", "roles": ["Faculty"], "password_hash": HASH},
    "stud_test": {"name": "Stud Test", "roles": ["Student"], "password_hash": HASH, "student_id": STUDENT_ID},
    "stud_unlinked": {"name": "Stud Unlinked", "roles": ["Student"], "password_hash": HASH}}}
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


def make_fixture(raw: Path, per_course=220):
    """A tiny fake dataset with the real OULAD file layout (column names identical)."""
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    mods, pres = ["AAA", "BBB"], ["2013J", "2014B"]
    rows, sid = [], 500000
    for m in mods:
        for p in pres:
            for _ in range(per_course):
                sid += 1
                rows.append((m, p, sid, rng.choice(["M", "F"]), "East Anglian Region", "A Level or Equivalent",
                             "20-30%", "0-35", 0, 60, "N", rng.choice(["Pass", "Fail", "Withdrawn", "Distinction"])))
    info = pd.DataFrame(rows, columns=["code_module", "code_presentation", "id_student", "gender", "region",
                                       "highest_education", "imd_band", "age_band", "num_of_prev_attempts",
                                       "studied_credits", "disability", "final_result"])
    info.to_csv(raw / "studentInfo.csv", index=False)
    reg = info[["code_module", "code_presentation", "id_student"]].copy()
    reg["date_registration"] = rng.integers(-60, 5, len(reg))
    reg["date_unregistration"] = np.where(info.final_result == "Withdrawn", rng.integers(10, 100, len(reg)), np.nan)
    reg.to_csv(raw / "studentRegistration.csv", index=False)
    vle = pd.DataFrame({"id_site": range(1, 21), "code_module": "AAA", "code_presentation": "2013J",
                        "activity_type": rng.choice(["forumng", "oucontent", "quiz", "resource", "url", "homepage"], 20),
                        "week_from": np.nan, "week_to": np.nan})
    vle.to_csv(raw / "vle.csv", index=False)
    v = []
    for r in info.itertuples():
        if r.id_student % 11 == 0:
            continue
        base = rng.integers(2, 25) * (2 if r.final_result in ("Pass", "Distinction") else 1)
        for _ in range(int(base)):
            v.append((r.code_module, r.code_presentation, r.id_student, int(rng.integers(1, 21)),
                      int(rng.integers(-10, 200)), int(rng.integers(1, 15))))
    pd.DataFrame(v, columns=["code_module", "code_presentation", "id_student", "id_site", "date",
                             "sum_click"]).to_csv(raw / "studentVle.csv", index=False)
    a, i = [], 1
    for m in mods:
        for p in pres:
            for t, dt, w in [("TMA", 30, 20), ("TMA", 60, 30), ("CMA", 90, 10), ("Exam", 240, 100)]:
                a.append((m, p, i, t, dt, w))
                i += 1
    asm = pd.DataFrame(a, columns=["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"])
    asm.to_csv(raw / "assessments.csv", index=False)
    sa = []
    for r in info.itertuples():
        if r.id_student % 7 == 0:
            continue
        good = r.final_result in ("Pass", "Distinction")
        for x in asm[(asm.code_module == r.code_module) & (asm.code_presentation == r.code_presentation)].itertuples():
            if rng.random() < 0.85:
                sa.append((x.id_assessment, r.id_student, x.date + int(rng.integers(-5, 8)), 0,
                           float(np.clip(rng.normal(72 if good else 48, 15), 0, 100))))
    pd.DataFrame(sa, columns=["id_assessment", "id_student", "date_submitted", "is_banked", "score"]).to_csv(
        raw / "studentAssessment.csv", index=False)
    return info


def new_at():
    at = AppTest.from_file("app.py", default_timeout=240)
    at.secrets["edulens"] = SECRETS
    return at


def signed_in(user="prof_test", role="Faculty", sid=None):
    at = new_at()
    at.session_state["authenticated"] = True
    at.session_state["username"] = user
    at.session_state["user"] = user
    at.session_state["role"] = role
    at.session_state["student_id"] = sid
    at.session_state["page"] = "Class Overview"
    return at.run()


def set_state(at, **kw):
    for k, v in kw.items():
        at.session_state[k] = v


def exc(at):
    return [str(e.value) for e in at.exception]


def errs(at):
    return [str(e.value) for e in at.error]


def text(at):
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    parts += [str(e.value) for e in at.error] + [str(i.value) for i in at.info]
    for df in at.dataframe:
        parts.append(df.value.to_csv(index=False))
    for t in at.table:
        parts.append(t.value.to_csv(index=False))
    return " ".join(parts)


def goto(at, page):
    btns = [b for b in at.sidebar.button if b.label == page]
    assert btns, f"no sidebar button for {page}: {[b.label for b in at.sidebar.button]}"
    btns[0].click()
    return at.run()


# ---------------------------------------------------------------- 1. config
check("OULAD pages defined (7)", len(O.OULAD_PAGES) == 7, O.OULAD_PAGES)
check("every OULAD page has a route", set(O.ROUTES) == set(O.OULAD_PAGES) and all(callable(f) for f in O.ROUTES.values()))
check("Student role can open only My Profile", E.ROLES["Student"]["pages"] == ["My Profile"], E.ROLES["Student"]["pages"])
check("Student role has no exports", E.ROLES["Student"]["exports"] == set())
for r in ("Admin", "Faculty"):
    check(f"{r} gets the cluster and outcomes pages", {"Advanced Cluster Analysis", "Learning Outcomes"} <= set(E.ROLES[r]["pages"]))
check("make_user roles match app roles", set(make_user.ROLES) == set(E.ROLES), (make_user.ROLES, list(E.ROLES)))
at = new_at().run()
check("login page has no Sign Up button", not any(b.key == "auth_tab_signup" for b in at.button))
check("login page loads without exception", not exc(at), exc(at))

# ---------------------------------------------------------------- 2. preprocessing
info = make_fixture(RAW)
meta = OP.run(RAW, OUT, force=True, chunksize=500)
d = OP.load_processed(OUT)
check("processed file has one row per student/module/presentation", len(d) == len(info) and d.student_key.is_unique)
w = OP.load_weekly(OUT)
tot = w.groupby("student_key").clicks.sum().reindex(d.set_index("student_key").index).fillna(0)
check("weekly clicks add up to total clicks", (tot.to_numpy() == d.total_clicks.to_numpy()).all())
check("students without scored work have empty score, not 0",
      d.loc[d.n_assessments_submitted == 0, "avg_score"].isna().all())
check("students who submitted nothing have submission_rate 0",
      (d.loc[d.n_assessments_submitted == 0, "submission_rate"].fillna(-1) == 0).all())
ok, why = OP.is_up_to_date(RAW, OUT)
check("second run detects nothing changed", ok, why)
check("metadata lists rows and outcomes", meta["n_rows"] == len(d) and sum(meta["outcome_counts"].values()) == len(d))

# ---------------------------------------------------------------- 3. engine
leak = [c for fs in CE.FEATURE_SETS.values() for c in fs["features"] if c in CE.OUTCOME_RELATED_COLUMNS]
check("outcome columns are never clustering inputs", not leak, leak)
R = CE.run_analysis(d, "combined")
check("three algorithms compared", list(R["comparison"]["Algorithm"]) == CE.ALGORITHMS)
km = R["comparison"].iloc[0]
check("K-Means has silhouette, Davies-Bouldin, Calinski-Harabasz and WCSS",
      all(np.isfinite(km[c]) for c in ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "WCSS (inertia)"]))
check("K chosen from the data (2-8)", 2 <= R["k_used"] <= 8)
check("results are repeatable (fixed seed)",
      CE.run_analysis(d, "combined")["comparison"]["Silhouette"].round(6).equals(R["comparison"]["Silhouette"].round(6)))

# ---------------------------------------------------------------- 4. login
at = new_at().run()
at.text_input[0].set_value("prof_test")
at.text_input[1].set_value("wrong-password-here")
at.button[0].click()
at = at.run()
check("wrong password rejected", at.session_state["authenticated"] is False and any("Incorrect" in e for e in errs(at)), errs(at))
at = new_at().run()
at.radio(key="login_as").set_value("Student")
at.text_input[0].set_value("stud_test")
at.text_input[1].set_value(PW)
at.button[0].click()
at = at.run()
check("student login works and carries the student ID",
      at.session_state["authenticated"] is True and at.session_state["role"] == "Student"
      and int(at.session_state["student_id"]) == STUDENT_ID, (at.session_state["authenticated"],))

# ---------------------------------------------------------------- 5. faculty
at = signed_in()
check("faculty sidebar has a Load OULAD button", any(b.key == "load_oulad_btn" for b in at.sidebar.button))
at.sidebar.button(key="load_oulad_btn").click()
at = at.run()
check("Load OULAD stores an oulad analysis", (at.session_state["analysis"] or {}).get("kind") == "oulad", errs(at))
nav = [b.label for b in at.sidebar.button if b.label in O.OULAD_PAGES]
check("faculty sees the 6 faculty pages and not My Profile", nav == O.OULAD_FACULTY_PAGES, nav)
bad = []
for pg in O.OULAD_FACULTY_PAGES:
    if pg in ("Advanced Cluster Analysis",):
        continue
    at = goto(at, pg)
    if exc(at) or errs(at):
        bad.append((pg, exc(at), errs(at)))
check("faculty OULAD pages open without exception", not bad, bad)
at = goto(at, "Class Overview")
check("Class Overview shows recorded outcomes and dataset card",
      "Recorded outcome" in text(at) and any("Dataset source" in str(e.label) for e in at.expander))
at = goto(at, "Student Profile")
at.text_input(key="prof_id").set_value(str(STUDENT_ID))
at = at.run()
check("faculty can open any student's profile", f"Student {STUDENT_ID}" in text(at) and not exc(at), exc(at))
at = goto(at, "Advanced Cluster Analysis")
check("cluster page opens before running", not exc(at), exc(at))
at.session_state["oulad_cparams"] = ("combined", O.ALL_M, O.ALL_P, 0)
at = at.run()
t = text(at)
check("cluster page shows the real comparison table", not exc(at) and "Davies-Bouldin" in t and "Calinski-Harabasz" in t, exc(at))
check("cluster page says clustering does not predict dropout", "does not predict dropout" in t.lower() or "not predict" in t.lower())
check("cluster page shows K-Means, Agglomerative and DBSCAN", all(x in t for x in ["K-Means", "Agglomerative", "DBSCAN"]))
at = goto(at, "At-Risk Students")
check("At-Risk page opens after grouping", not exc(at) and "Potentially at-risk" in text(at), exc(at))

# ---------------------------------------------------------------- 5b. navigation / UX (buttons must not surprise the user)
at = signed_in()
at.sidebar.button(key="load_oulad_btn").click()
at = at.run()
at.sidebar.button(key="run_analysis_btn").click()
at = at.run()
check("Run Analysis with no CSV chosen keeps the loaded OULAD data (it used to wipe it)",
      (at.session_state["analysis"] or {}).get("kind") == "oulad" and not exc(at), exc(at))
at = goto(at, "Learning Outcomes")
at.sidebar.button(key="load_oulad_btn").click()
at = at.run()
check("pressing Load OULAD again stays on the current page", at.session_state["page"] == "Learning Outcomes",
      at.session_state["page"])
at = goto(at, "Student Directory")
at.selectbox(key="dir_mod").select("BBB")
at = at.run()
at = goto(at, "Learning Outcomes")
check("module filter is remembered when changing pages", at.selectbox(key="lo_mod").value == "BBB",
      at.selectbox(key="lo_mod").value)
O._groups_marker().unlink(missing_ok=True)      # simulate a machine where grouping has never been run
at = goto(at, "At-Risk Students")
check("first visit to At-Risk asks before the one-minute grouping instead of freezing",
      any(b.key == "risk_group_btn" for b in at.button) and not exc(at), exc(at))
at.button(key="risk_group_btn").click()
at = at.run()
check("pressing 'Group students now' shows the at-risk group", "Potentially at-risk" in text(at) and not exc(at), exc(at))
at.session_state["oulad_back"] = "Student Directory"
at = goto(at, "Student Profile")
check("Student Profile offers a Back button to where you came from", any(b.key == "prof_back" for b in at.button))
at.button(key="prof_back").click()
at = at.run()
check("the Back button returns to that page", at.session_state["page"] == "Student Directory", at.session_state["page"])

# ---------------------------------------------------------------- 6. student security
at = signed_in("stud_test", "Student", STUDENT_ID)
check("student auto-loads their data", (at.session_state["analysis"] or {}).get("kind") == "oulad", errs(at))
nav = [b.label for b in at.sidebar.button if b.label in E.PAGE_NAMES + E.FACULTY_EXTRA_PAGES + ["My Profile"]]
check("student sidebar shows only My Profile", nav == ["My Profile"], nav)
check("student has no CSV uploader or Run Analysis", not any(b.key == "run_analysis_btn" for b in at.sidebar.button))
t = text(at)
others = {str(i) for i in d.id_student if int(i) != STUDENT_ID}
found = [i for i in others if re.search(rf"(?<!\d){i}(?!\d)", t)]
check("My Profile shows the student's own ID", f"Student {STUDENT_ID}" in t or "Your record" in t, t[:200])
check("My Profile shows no other student's ID", not found, found[:3])
check("student page has no exception", not exc(at), exc(at))
at.session_state["page"] = "Student Directory"
at = at.run()
check("tampering with the page name cannot open a faculty page", at.session_state["page"] == "My Profile" and not
      any("Student ID" in str(df.value.columns) for df in at.dataframe), at.session_state["page"])
at.session_state["oulad_sel_key"] = d[d.id_student != STUDENT_ID].iloc[0].student_key
at = at.run()
t = text(at)
other_id = str(int(d[d.id_student != STUDENT_ID].iloc[0].id_student))
check("a stored selection of another student does not change My Profile", not re.search(rf"(?<!\d){other_id}(?!\d)", t))


def _gate_script():
    import streamlit as st
    import app as E2
    import oulad_dashboard as O2
    E2.bind_sub_dashboards()
    st.session_state.setdefault("role", "Student")
    st.session_state.setdefault("analysis", {"kind": "oulad", "name": "x", "n": 1, "meta": {}})
    for fn in (O2.page_student_directory, O2.page_at_risk, O2.page_student_profile, O2.page_cluster_analysis,
               O2.page_learning_outcomes, O2.page_class_overview):
        fn()


g = AppTest.from_function(_gate_script, default_timeout=60).run()
check("every faculty page refuses to render for the Student role (even if called directly)",
      not g.exception and not g.dataframe and sum("Not available for student accounts" in str(m.value) for m in g.markdown) == 6,
      (str(g.exception), len(g.dataframe)))

at = signed_in("stud_unlinked", "Student", None)
at = goto(at, "My Profile") if any(b.label == "My Profile" for b in at.sidebar.button) else at
check("a Student account with no linked ID is refused politely",
      "not linked to a student ID" in text(at) and not exc(at), text(at)[:200])

# student cannot use other (non-OULAD) datasets
raw_m, _ = E.read_csv_bytes(open("Mtechlabeldataset_sample.csv", "rb").read())
A_m = E.build_analysis("Mtechlabeldataset_sample.csv", raw_m.reset_index(drop=True))
at = new_at()
set_state(at, authenticated=True, username="stud_test", user="Stud Test", role="Student",
          student_id=STUDENT_ID, page="Class Overview", analysis=A_m, oulad_autoload_tried=True)
at = at.run()
check("a student loaded into another dataset sees no student rows or profiles",
      not exc(at) and not at.dataframe and not [b for b in at.sidebar.button if b.label in E.PAGE_NAMES], exc(at))

# ---------------------------------------------------------------- 7. existing features
for f in ("Mtechlabeldataset_sample.csv", "xAPI-Edu-Data_sample.csv"):
    raw, _ = E.read_csv_bytes(open(f, "rb").read())
    raw = raw.reset_index(drop=True)
    A = E.build_analysis(f, raw)
    at = new_at()
    set_state(at, authenticated=True, username="prof_test", user="Prof", role="Faculty",
              page="Class Overview", analysis=A, oulad_autoload_tried=True,
              upload={"name": f, "raw": raw, "error": None, "val": E.validate_upload(raw)})
    at = at.run()
    bad = []
    for pg in E.PAGE_NAMES:
        at = goto(at, pg)
        if exc(at) or errs(at):
            bad.append((pg, exc(at), errs(at)))
    check(f"{f}: all original pages still render", not bad, bad)

# ---------------------------------------------------------------- 8. accounts
blk = make_user.build_block("amit_s", "Amit", ["Student"], "hash", 500007)
check("student account block contains the linked student_id", "student_id = 500007" in blk)
blk2 = make_user.build_block("prof_x", "Prof X", ["Faculty"], "hash")
check("faculty account block has no student_id", "student_id" not in blk2)

fails = [r for r in results if not r[1]]
print(f"\n{len(results) - len(fails)}/{len(results)} passed")
for n, _, dd in fails:
    print("FAILED:", n, dd)
sys.exit(1 if fails else 0)
