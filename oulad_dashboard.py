"""
oulad_dashboard.py - EduLens pages for the real OULAD dataset (fifth dataset mode).

Faculty / Admin pages
    Class Overview, Student Directory, At-Risk Students, Student Profile,
    Advanced Cluster Analysis, Learning Outcomes
Student page
    My Profile  (only the student's own record, found from the student ID linked to the account)

How the data gets here
    oulad_prep.py turns the 433 MB raw OULAD files into small processed files once.
    This module only ever loads those small files (cached), never the raw files.

Privacy rule
    A Student account is linked to ONE student ID in .streamlit/secrets.toml. The ID is read from the
    login session, never from a widget, and every faculty page refuses to render for the Student role.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import cluster_engine as ce
import oulad_prep as op

UI = SimpleNamespace()


def bind(**helpers):
    UI.__dict__.update(helpers)


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
OULAD_PAGES = ["Class Overview", "Student Directory", "At-Risk Students", "Student Profile",
               "Advanced Cluster Analysis", "Learning Outcomes", "My Profile"]
OULAD_FACULTY_PAGES = OULAD_PAGES[:-1]
OULAD_STUDENT_PAGES = ["My Profile"]
OULAD_DEFAULT_PAGE = "Class Overview"
OULAD_STUDENT_DEFAULT_PAGE = "My Profile"

ALL_M, ALL_P = "All modules", "All presentations"
OUTCOMES = ["Distinction", "Pass", "Fail", "Withdrawn"]
OUTCOME_COLORS = {"Distinction": "#6A4CE2", "Pass": "#0AAC23", "Fail": "#DC3C3D", "Withdrawn": "#FBB315"}
PURPLE, PURPLE_L = "#6A4CE2", "#EBE7FB"
TIER_COLOR = {"High-performing": "#0AAC23", "Moderate": "#FBB315", "Potentially at-risk": "#DC3C3D",
              "High engagement": "#0AAC23", "Moderate engagement": "#FBB315", "Low engagement": "#DC3C3D"}
ALGO_KEY = {"K-Means": "kmeans", "Agglomerative (Ward)": "agglomerative", "DBSCAN": "dbscan"}
FEATURE_SET_LABEL = {"combined": "Engagement + academic performance", "engagement": "Engagement only"}
AT_RISK_TIER = "Potentially at-risk"
PASS_MARK = 40

FEATURE_DESC = {
    "total_clicks": ("Engagement", "Total clicks on the online learning site (log scale before scaling)"),
    "active_days": ("Engagement", "Number of different days with at least one click"),
    "active_weeks": ("Engagement", "Number of different weeks with at least one click"),
    "clicks_per_active_day": ("Engagement", "Average clicks on the days the student was active"),
    "clicks_first_4_weeks": ("Engagement", "Clicks in the first 4 weeks of the course (log scale)"),
    "n_activity_types": ("Engagement", "How many kinds of resources were used (forum, quiz, content, ...)"),
    "clicks_forumng": ("Engagement", "Clicks on the discussion forum (log scale)"),
    "weighted_score": ("Performance", "Coursework score weighted by assessment weight, 0-100"),
    "n_late_submissions": ("Performance", "Coursework items submitted after the due date"),
}

# (column, label, higher is better, number format)
INDICATORS = [
    ("total_clicks", "Total clicks", True, "{:,.0f}"),
    ("active_days", "Active days", True, "{:,.0f}"),
    ("clicks_first_4_weeks", "Clicks in first 4 weeks", True, "{:,.0f}"),
    ("n_activity_types", "Activity types used", True, "{:,.0f}"),
    ("avg_score", "Average coursework score", True, "{:.1f}"),
    ("n_late_submissions", "Late submissions", False, "{:,.0f}"),
    ("submission_rate", "Submission rate", True, "{:.0%}"),
]
ADVICE = {
    "total_clicks": "Spend a little time on the learning site more often; short sessions on more days work better than one long session.",
    "active_days": "Try to log in on more days of the week so the material stays fresh.",
    "clicks_first_4_weeks": "Start earlier: being active in the first four weeks helps build a study routine.",
    "n_activity_types": "Use more kinds of resources (forum, quizzes, wiki), not only the main content pages.",
    "avg_score": "Revisit the topics of your lowest-scoring assignments and ask your tutor for feedback.",
    "n_late_submissions": "Plan to finish assignments a few days before the due date.",
    "submission_rate": "Submit every assignment; a missing submission counts against the final result.",
}


# ----------------------------------------------------------------------------
# Data layer (small processed files only, cached)
# ----------------------------------------------------------------------------
def data_dir():
    return op.processed_dir()


def data_ready() -> bool:
    d = data_dir()
    return (d / op.PARQUET_NAME).exists() or (d / op.CSV_NAME).exists()


def _sig() -> str:
    d = data_dir()
    p = d / op.PARQUET_NAME if (d / op.PARQUET_NAME).exists() else d / op.CSV_NAME
    s = p.stat()
    return f"{p}:{s.st_mtime_ns}:{s.st_size}"


@st.cache_data(show_spinner=False, max_entries=2)
def _load_students(sig: str) -> pd.DataFrame:
    df = op.load_processed(data_dir())
    for c in ("code_module", "code_presentation", "final_result"):
        df[c] = df[c].astype(str)
    return df


@st.cache_data(show_spinner=False, max_entries=2)
def _load_meta(sig: str) -> dict:
    try:
        return op.load_metadata(data_dir())
    except Exception:
        return {}


@st.cache_data(show_spinner=False, max_entries=2)
def _load_weekly(sig: str):
    return op.load_weekly(data_dir())


@st.cache_data(show_spinner=False, max_entries=2)
def _load_assess(sig: str):
    return op.load_assessment_detail(data_dir())


def students() -> pd.DataFrame:
    return _load_students(_sig())


def build_oulad_analysis(progress=None):
    """What 'Load OULAD' stores in session state. Light: the data itself stays in the cache."""
    if not data_ready():
        raise FileNotFoundError("Processed OULAD file not found. Run once from the project folder:  "
                                "python oulad_prep.py")
    sig = _sig()
    if progress:
        progress(30, "Loading the processed OULAD file ...")
    df = _load_students(sig)
    meta = _load_meta(sig)
    if progress:
        progress(100, "Done")
    return {"kind": "oulad", "name": "OULAD (processed)", "n": int(len(df)), "meta": meta, "sig": sig}


@st.cache_data(show_spinner=False, persist="disk", max_entries=12)
def cached_cluster(sig: str, engine_version: str, feature_set: str, module: str, presentation: str, k: int):
    """Cluster analysis, saved to disk so it is trained once per setting, not on every page visit."""
    df = _load_students(sig)
    if module != ALL_M:
        df = df[df["code_module"] == module]
    if presentation != ALL_P:
        df = df[df["code_presentation"] == presentation]
    return ce.run_analysis(df.reset_index(drop=True), feature_set, k=int(k) if k else None)


def _engine_version() -> str:
    return str(os.path.getmtime(ce.__file__))


@st.cache_data(show_spinner=False, max_entries=40)
def _cohort_week_median(sig: str, module: str, presentation: str):
    df = _load_students(sig)
    keys = df.loc[(df["code_module"] == module) & (df["code_presentation"] == presentation), "student_key"]
    w = _load_weekly(sig)
    if w is None or len(keys) == 0:
        return None
    n = len(keys)
    w = w[w["student_key"].isin(set(keys))]
    rows = {}
    for wk, g in w.groupby("week"):
        v = np.concatenate([np.zeros(n - len(g)), g["clicks"].to_numpy(float)])
        rows[int(wk)] = {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                         "p75": float(np.percentile(v, 75))}
    return pd.DataFrame(rows).T.sort_index()


@st.cache_data(show_spinner=False, max_entries=40)
def _cohort_assess_mean(sig: str, module: str, presentation: str):
    df = _load_students(sig)
    keys = df.loc[(df["code_module"] == module) & (df["code_presentation"] == presentation), "student_key"]
    a = _load_assess(sig)
    if a is None or len(keys) == 0:
        return None
    a = a[a["student_key"].isin(set(keys))]
    return a.groupby(["assessment_type", "due_day"], observed=True)["score"].mean().reset_index()


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _role():
    return st.session_state.get("role")


def _is_student() -> bool:
    return _role() == "Student"


def _faculty_gate() -> bool:
    """Defence in depth: faculty pages never render for a Student account."""
    if _is_student():
        UI.callout("err", "<b>Not available for student accounts.</b> You can open only your own profile "
                          "(My Profile).")
        return False
    return True


def _need_data(title, sub):
    A = st.session_state.get("analysis")
    UI.page_header(title, sub, A)
    if A is None or A.get("kind") != "oulad":
        UI.callout("note", "<b>OULAD data is not loaded.</b> Press <b>Load OULAD dataset</b> in the sidebar. "
                           "If it says the processed file is missing, run <code>python oulad_prep.py</code> once.")
        return False
    if not data_ready():
        UI.callout("err", "<b>The processed OULAD file is missing.</b> Run <code>python oulad_prep.py</code>.")
        return False
    return True


def _student_id():
    try:
        return int(st.session_state.get("student_id"))
    except (TypeError, ValueError):
        return None


def _cohort_filter(df, key):
    """Module / presentation filter. The choice is remembered when you switch pages."""
    mods = [ALL_M] + sorted(students()["code_module"].unique())
    pres = [ALL_P] + sorted(students()["code_presentation"].unique())
    sm = st.session_state.get("oulad_f_mod", ALL_M)
    sp = st.session_state.get("oulad_f_pres", ALL_P)
    c1, c2 = st.columns(2)
    m = c1.selectbox("Module", mods, index=mods.index(sm) if sm in mods else 0, key=f"{key}_mod")
    p = c2.selectbox("Presentation", pres, index=pres.index(sp) if sp in pres else 0, key=f"{key}_pres")
    st.session_state["oulad_f_mod"], st.session_state["oulad_f_pres"] = m, p
    out = df
    if m != ALL_M:
        out = out[out["code_module"] == m]
    if p != ALL_P:
        out = out[out["code_presentation"] == p]
    return out, m, p


def _open_profile(origin: str):
    """Button callback: remember where we came from, then open Student Profile."""
    st.session_state["oulad_back"] = origin
    UI.request_nav("Student Profile")


def _bump(name: str):
    st.session_state[name] = st.session_state.get(name, 0) + 1


def _pct_rank(series, value):
    s = series.dropna().to_numpy(float)
    if len(s) == 0 or value is None or pd.isna(value):
        return np.nan
    return float((np.sum(s < value) + 0.5 * np.sum(s == value)) / len(s) * 100)


def _num(v, nd=1):
    return "-" if pd.isna(v) else f"{v:,.{nd}f}"


def _pretty(df: pd.DataFrame, nd: int = 3) -> pd.DataFrame:
    """Round numbers and show undefined values as a dash instead of None/NaN."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "—" if pd.isna(v) else f"{v:,.{nd}f}".rstrip("0").rstrip("."))
    return out


def _csv(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _outcome_fig(counts: pd.Series, title=None):
    d = counts.reindex(OUTCOMES).fillna(0).reset_index()
    d.columns = ["Outcome", "Students"]
    fig = px.bar(d, x="Outcome", y="Students", color="Outcome", color_discrete_map=OUTCOME_COLORS, text="Students")
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                      unselected=dict(marker=dict(opacity=0.35)))
    return UI.style_fig(fig, h=290, title=title)


def _plot_select(fig, key, modes=("points",)):
    """Plotly chart the user can click / box-select / lasso. Returns the selected points (empty if none)."""
    try:
        ev = st.plotly_chart(fig, use_container_width=True, key=key, theme=None, on_select="rerun",
                             selection_mode=modes)
    except TypeError:                      # very old Streamlit without chart selection
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None)
        return []
    try:
        return list(ev.selection.points)
    except Exception:
        return []


def _selected_keys(points) -> list:
    keys = []
    for pt in points:
        cd = pt.get("customdata")
        if cd is not None:
            keys.append(cd[0] if isinstance(cd, (list, tuple)) else cd)
    return keys


def _group_summary(sel: pd.DataFrame, everyone: pd.DataFrame, label: str) -> pd.DataFrame:
    """Selected students vs all grouped students, from real values."""
    def row(d, name):
        n = len(d)
        out = {"": name, "Students": n, "Avg score": d["avg_score"].mean(), "Median clicks": d["total_clicks"].median(),
               "Median active days": d["active_days"].median()}
        for o in OUTCOMES:
            out[f"{o} %"] = (d["final_result"] == o).mean() * 100 if n else np.nan
        return out
    return _pretty(pd.DataFrame([row(sel, label), row(everyone, "All grouped students")]), nd=1)


def _dataset_card(meta: dict, n: int):
    with st.expander("Dataset source, preprocessing and features used", expanded=False):
        if not meta:
            UI.callout("warn", "The metadata file was not found. Run <code>python oulad_prep.py --force</code> "
                               "to rebuild it.")
            return
        src = meta.get("source", {})
        st.markdown(
            f"**Source:** {src.get('name', 'OULAD')} ({src.get('licence', '')}). {src.get('citation', '')}  \n"
            f"**Link:** {src.get('url', '')}  \n"
            f"**Rows:** {meta.get('n_rows', n):,} (one row per student × module × presentation) · "
            f"**Unique students:** {meta.get('n_students_unique', 0):,} · **Columns:** {meta.get('n_columns', 0)}  \n"
            f"**Processed on:** {meta.get('created_utc', '-')} UTC · **File size:** "
            f"{meta.get('data_file_bytes', 0) / 1e6:.1f} MB (the raw studentVle.csv of about 433 MB is not "
            f"read by the app)  \n"
            f"**Raw click records summarised:** {meta.get('vle_rows_read', 0):,} · **Total clicks:** "
            f"{meta.get('total_clicks', 0):,}")
        st.markdown("**Preprocessing method**")
        for line in meta.get("method", []):
            st.markdown(f"- {line}")
        st.markdown("**Features by group**")
        groups = meta.get("feature_groups", {})
        st.table(pd.DataFrame({"Group": list(groups), "Columns": [", ".join(v) for v in groups.values()]}))
        st.markdown(
            f"**Missing data, kept honest:** {meta.get('students_without_vle_record', 0):,} enrolments have no click "
            f"record (clicks shown as 0, flagged by has_vle_record) and "
            f"{meta.get('students_without_any_score', 0):,} have no scored coursework (scores left empty, "
            f"never filled with 0). OULAD has no attendance data, so none is shown.")
        if meta.get("note_on_outcome_related_columns"):
            st.caption(meta["note_on_outcome_related_columns"])


# ----------------------------------------------------------------------------
# Class Overview
# ----------------------------------------------------------------------------
def page_class_overview():
    if not _need_data("Class Overview", "Real students: engagement, coursework and recorded outcomes"):
        return
    if not _faculty_gate():
        return
    A = st.session_state["analysis"]
    df, m, p = _cohort_filter(students(), "ov")
    if df.empty:
        UI.callout("warn", "No students match this module and presentation.")
        return
    n = len(df)
    oc = df["final_result"].value_counts()
    pass_pct = (oc.get("Pass", 0) + oc.get("Distinction", 0)) / n * 100
    wd_pct = oc.get("Withdrawn", 0) / n * 100
    scored = df["avg_score"].dropna()
    UI.kpis([
        ("👥", "Students", f"{n:,}", "enrolments in selection", PURPLE),
        ("📝", "Avg coursework score", _num(scored.mean()), f"{len(scored):,} students with scores", "#6D4AD8"),
        ("🖱️", "Median total clicks", _num(df["total_clicks"].median(), 0), "online learning site", "#46329B"),
        ("🎓", "Passed or Distinction", f"{pass_pct:.1f}%", "recorded outcome", "#1FA463"),
        ("🚪", "Withdrawn", f"{wd_pct:.1f}%", "recorded outcome", "#C4831A"),
    ])
    UI.callout("note", "<b>Recorded outcome</b> is what actually happened in the dataset (Distinction, Pass, Fail, "
                       "Withdrawn). It is real data, not a model prediction. <b>Tip:</b> click a bar below to focus "
                       "the charts and the course table on that outcome; click empty space to clear.")
    c1, c2 = st.columns(2)
    with c1:
        UI.section_title("Recorded outcomes (click a bar)")
        pts = _plot_select(_outcome_fig(oc), f"ov_outcomes_{m}_{p}_{st.session_state.get('ov_nonce', 0)}")
    chosen = [pt.get("x") for pt in pts if pt.get("x") in OUTCOMES]
    view = df[df["final_result"].isin(chosen)] if chosen else df
    if chosen:
        st.markdown(f"<div class='callout note'>Focus: <b>{', '.join(chosen)}</b> · {len(view):,} of {n:,} students. "
                    f"Charts and the table below show only these students.</div>", unsafe_allow_html=True)
        st.button("✕ Clear focus", key="ov_clear", on_click=_bump, args=("ov_nonce",))
    vscored = view["avg_score"].dropna()
    with c2:
        UI.section_title("Average coursework score")
        if len(vscored):
            fig = px.histogram(vscored, nbins=25, color_discrete_sequence=[PURPLE])
            fig.update_layout(xaxis_title="Average score", yaxis_title="Students")
            UI.plot(UI.style_fig(fig, h=290), key="ov_scores")
        else:
            UI.plot(None)
    c3, c4 = st.columns(2)
    with c3:
        UI.section_title("Engagement: total clicks (log scale)")
        pos = view.loc[view["total_clicks"] > 0, "total_clicks"]
        if len(pos):
            fig = px.histogram(np.log10(pos), nbins=30, color_discrete_sequence=[PURPLE])
            fig.update_layout(xaxis_title="log10(total clicks)", yaxis_title="Students")
            UI.plot(UI.style_fig(fig, h=290), key="ov_clicks")
        else:
            UI.plot(None)
    with c4:
        UI.section_title("Median engagement by recorded outcome")
        g = (df.groupby("final_result")[["total_clicks", "active_days"]].median().reindex(OUTCOMES).reset_index())
        fig = px.bar(g.melt("final_result", var_name="Measure", value_name="Median"), x="final_result", y="Median",
                     color="Measure", barmode="group", color_discrete_sequence=["#257DE0", "#F47230"])
        fig.update_layout(xaxis_title="")
        UI.plot(UI.style_fig(fig, h=290, legend=True), key="ov_eng_outcome")
    UI.section_title("Courses in this selection")
    t = (view.groupby(["code_module", "code_presentation"])
         .agg(Students=("student_key", "size"), Median_clicks=("total_clicks", "median"),
              Avg_score=("avg_score", "mean"),
              Pass_or_Distinction=("final_result", lambda s: s.isin(["Pass", "Distinction"]).mean() * 100),
              Withdrawn=("final_result", lambda s: (s == "Withdrawn").mean() * 100))
         .round(1).reset_index())
    t.columns = ["Module", "Presentation", "Students", "Median clicks", "Avg score", "Pass/Distinction %",
                 "Withdrawn %"]
    UI.show_df(t, height=UI.fit_h(len(t), cap=320))
    _dataset_card(A.get("meta", {}), n)



# ----------------------------------------------------------------------------
# Student Directory
# ----------------------------------------------------------------------------
DIR_COLS = {"id_student": "Student ID", "code_module": "Module", "code_presentation": "Presentation",
            "total_clicks": "Total clicks", "active_days": "Active days", "avg_score": "Avg score",
            "n_late_submissions": "Late submissions", "final_result": "Recorded outcome"}
MAX_ROWS = 300


def page_student_directory():
    if not _need_data("Student Directory", "Search real student records and open a profile"):
        return
    if not _faculty_gate():
        return
    df, _, _ = _cohort_filter(students(), "dir")
    c1, c2 = st.columns([1, 2])
    q = c1.text_input("Student ID contains", key="dir_q", placeholder="e.g. 11391")
    oc = c2.multiselect("Recorded outcome", OUTCOMES, default=OUTCOMES, key="dir_oc")
    if q.strip():
        df = df[df["id_student"].astype(str).str.contains(q.strip(), regex=False)]
    df = df[df["final_result"].isin(oc)]
    UI.kpis([("👥", "Students shown", f"{len(df):,}", "after filters", PURPLE)], four_col=True)
    if df.empty:
        UI.callout("warn", "No students match these filters.")
        return
    view = df.sort_values("id_student").head(MAX_ROWS)
    st.caption(f"Showing the first {len(view):,} of {len(df):,} rows. Tick a row on the left, then press Open profile. "
               f"Your module and presentation choice is kept when you change pages.")
    table = view[list(DIR_COLS)].rename(columns=DIR_COLS).reset_index(drop=True)
    cfg = {"Avg score": st.column_config.ProgressColumn("Avg score", min_value=0, max_value=100, format="%.1f"),
           "Total clicks": st.column_config.NumberColumn("Total clicks", format="%d"),
           "Student ID": st.column_config.NumberColumn("Student ID", format="%d")}
    sig = abs(hash((st.session_state.get("oulad_f_mod"), st.session_state.get("oulad_f_pres"), q.strip(),
                    tuple(oc)))) % 10**8
    ev = st.dataframe(table, hide_index=True, use_container_width=True, height=420, on_select="rerun",
                      selection_mode="single-row", key=f"dir_table_{sig}", column_config=cfg)
    rows = []
    try:
        rows = list(ev.selection.rows)
    except Exception:
        rows = []
    if rows:
        key = view.iloc[rows[0]]["student_key"]
        st.session_state["oulad_sel_key"] = key
        st.button(f"Open profile of student {view.iloc[rows[0]]['id_student']}", type="primary",
                  on_click=_open_profile, args=("Student Directory",), key="dir_open")
    if UI.can_export("results"):
        st.download_button("Download these rows (CSV)", _csv(df[list(DIR_COLS)].rename(columns=DIR_COLS)),
                           "oulad_students.csv", "text/csv", key="dir_dl")


# ----------------------------------------------------------------------------
# Groups used by the At-Risk page and the profile page
# ----------------------------------------------------------------------------
def _groups_marker():
    import hashlib
    import tempfile
    from pathlib import Path
    h = hashlib.md5((_sig() + _engine_version()).encode()).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"edulens_groups_{h}.ok"


def default_groups():
    """K-Means groups for the whole dataset (Engagement + performance, automatic K). Cached on disk.

    The very first time this takes about a minute, so the user starts it with a button instead of the page
    freezing without explanation. After that it loads instantly.
    """
    ready = st.session_state.get("oulad_groups") is not None or _groups_marker().exists()
    if not ready:
        UI.callout("note", "<b>The students must be grouped once before this page can show the at-risk group.</b> "
                           "The first time takes about a minute; the result is saved, so later visits are instant. "
                           "You can keep using the other pages while you decide.")
        if not st.button("Group students now (about 1 minute)", type="primary", key="risk_group_btn"):
            return None
    with st.spinner("Grouping students with K-Means. Please wait, the first run takes about a minute ..."):
        R = cached_cluster(_sig(), _engine_version(), "combined", ALL_M, ALL_P, 0)
    try:
        _groups_marker().touch()
    except OSError:
        pass
    st.session_state["oulad_groups"] = R["students"][["kmeans_cluster", "kmeans_tier"]]
    return R


def page_at_risk():
    if not _need_data("At-Risk Students", "Students with the lowest engagement and scores relative to others"):
        return
    if not _faculty_gate():
        return
    try:
        R = default_groups()
    except ValueError as e:
        UI.callout("err", f"<b>Could not group the students.</b> {UI.esc(e)}")
        return
    if R is None:
        return
    S = R["students"]
    df, _, _ = _cohort_filter(students(), "risk")
    df = df.merge(S[["kmeans_cluster", "kmeans_tier"]], left_on="student_key", right_index=True, how="left")
    grouped = df[df["kmeans_tier"].notna()]
    risk = grouped[grouped["kmeans_tier"] == AT_RISK_TIER]
    top = grouped[grouped["kmeans_tier"] == R["tiers"][0]]
    rec = lambda d: d["final_result"].isin(["Fail", "Withdrawn"]).mean() * 100 if len(d) else np.nan  # noqa: E731
    UI.kpis([
        ("🔻", "Potentially at-risk", f"{len(risk):,}", f"{len(risk) / max(len(grouped), 1) * 100:.1f}% of grouped students", "#E03E52"),
        ("⚠️", "Fail or Withdrawn (recorded)", f"{rec(risk):.1f}%" if len(risk) else "-", "inside the at-risk group", "#C4831A"),
        ("✅", f"Same, {R['tiers'][0]} group", f"{rec(top):.1f}%" if len(top) else "-", "for comparison", "#1FA463"),
        ("❔", "Could not be grouped", f"{len(df) - len(grouped):,}", "no click record or no scored work", PURPLE),
    ])
    UI.callout("warn", "<b>How to read this page.</b> The groups come from clustering (K-Means on engagement and "
                       "coursework). They show who is <i>doing less than others</i>; they do <b>not predict</b> who will "
                       "drop out. “Recorded outcome” is what really happened in the dataset.")
    UI.section_title("Explore the groups: drag a box or lasso around students")
    pool = grouped.sample(min(len(grouped), 5000), random_state=3).copy()
    pool["log10 total clicks"] = np.log10(pool["total_clicks"].clip(lower=1))
    pool["Group"] = pool["kmeans_tier"]
    fig = px.scatter(pool, x="log10 total clicks", y="avg_score", color="Group", color_discrete_map=TIER_COLOR,
                     opacity=0.55, custom_data=["student_key"],
                     hover_data={"id_student": True, "code_module": True, "final_result": True,
                                 "log10 total clicks": ":.2f", "avg_score": ":.1f"},
                     labels={"avg_score": "Average coursework score", "final_result": "Recorded outcome",
                             "id_student": "Student", "code_module": "Module"})
    fig.update_traces(marker=dict(size=5), unselected=dict(marker=dict(opacity=0.12)))
    pts = _plot_select(UI.style_fig(fig, h=380, legend=True), f"risk_scatter_{st.session_state.get('oulad_f_mod')}_{st.session_state.get('oulad_f_pres')}", ("box", "lasso"))
    st.caption(f"5,000 random grouped students are plotted. Colour = K-Means group. Select students to see them "
               f"listed below; click empty space to clear.")
    keys = _selected_keys(pts)
    if keys:
        chosen_df = grouped[grouped["student_key"].isin(keys)]
        bad = chosen_df["final_result"].isin(["Fail", "Withdrawn"]).mean() * 100
        st.markdown(f"**{len(chosen_df):,} students selected** · {bad:.1f}% of them have a recorded outcome of Fail "
                    f"or Withdrawn · average score {_num(chosen_df['avg_score'].mean())}")
        sc = chosen_df[["id_student", "code_module", "code_presentation", "total_clicks", "active_days", "avg_score",
                        "final_result"]].rename(columns={"id_student": "Student ID", "code_module": "Module",
                                                         "code_presentation": "Presentation",
                                                         "total_clicks": "Total clicks", "active_days": "Active days",
                                                         "avg_score": "Avg score", "final_result": "Recorded outcome"})
        UI.show_df(sc.head(200), height=UI.fit_h(min(len(sc), 200), cap=300))
        opener = st.selectbox("Open one of the selected students", ["-"] + [str(v) for v in sc["Student ID"].head(200)],
                              key="risk_open_pick")
        if opener != "-":
            hit = chosen_df[chosen_df["id_student"].astype(str) == opener].iloc[0]
            st.session_state["oulad_sel_key"] = hit["student_key"]
            st.button(f"Open profile of student {opener}", type="primary", on_click=_open_profile,
                      args=("At-Risk Students",), key="risk_open_btn")
    oc = st.multiselect("Recorded outcome", OUTCOMES, default=OUTCOMES, key="risk_oc")
    t = risk[risk["final_result"].isin(oc)].sort_values(["avg_score", "total_clicks"])
    cols = {"id_student": "Student ID", "code_module": "Module", "code_presentation": "Presentation",
            "total_clicks": "Total clicks", "active_days": "Active days", "avg_score": "Avg score",
            "n_late_submissions": "Late submissions", "final_result": "Recorded outcome"}
    st.caption(f"{len(t):,} students in the Potentially at-risk group. Showing the lowest {min(len(t), MAX_ROWS)} by score.")
    UI.show_df(t.head(MAX_ROWS)[list(cols)].rename(columns=cols), height=420)
    if UI.can_export("intervention"):
        st.download_button("Download full at-risk list (CSV)", _csv(t[list(cols)].rename(columns=cols)),
                           "oulad_at_risk_students.csv", "text/csv", key="risk_dl")
    nc = R["not_clustered"]
    if len(nc):
        UI.section_title("Students who could not be grouped (shown separately, never guessed)")
        UI.show_df(nc, height=UI.fit_h(len(nc), cap=240))


# ----------------------------------------------------------------------------
# Student profile (shared view)
# ----------------------------------------------------------------------------
def _indicator_table(row, cohort):
    out = []
    for col, label, higher, fmt in INDICATORS:
        if col not in cohort.columns or pd.isna(row.get(col)):
            continue
        val = float(row[col])
        pr = _pct_rank(cohort[col], val)
        eff = pr if higher else 100 - pr
        status = "Strength" if eff >= 75 else ("Needs attention" if eff <= 25 else "On track")
        out.append({"col": col, "Indicator": label, "You": fmt.format(val),
                    "Class median": fmt.format(float(cohort[col].median())),
                    "Compared with classmates": f"Better than {eff:.0f}% of the class", "Status": status,
                    "eff": eff})
    return pd.DataFrame(out)


def _profile_view(row, df, faculty: bool, key: str):
    mod, pres = row["code_module"], row["code_presentation"]
    cohort = df[(df["code_module"] == mod) & (df["code_presentation"] == pres)]
    sid = int(row["id_student"])
    UI.section_title(f"{'Student ' + str(sid) if faculty else 'Your record'} · {mod} · {pres}")
    st.caption(f"Compared with {len(cohort):,} classmates on the same course.")
    kp = [
        ("📝", "Avg coursework score", _num(row["avg_score"]), "empty means no scored work", PURPLE),
        ("🖱️", "Total clicks", _num(row["total_clicks"], 0), "online learning site", "#6D4AD8"),
        ("📅", "Active days", _num(row["active_days"], 0), "days with a click", "#46329B"),
        ("⏰", "Late submissions", _num(row["n_late_submissions"], 0), "coursework items", "#C4831A"),
    ]
    UI.kpis(kp, four_col=True)
    oc = row["final_result"]
    badge = f'<b style="color:{OUTCOME_COLORS.get(oc, PURPLE)}">{UI.esc(oc)}</b>'
    UI.callout("note", f"<b>Recorded outcome for this course:</b> {badge} "
                       f"<span style='color:#6B7280'>(actual result in the dataset, not a prediction)</span>")
    if faculty:
        g = st.session_state.get("oulad_groups")
        if g is not None and row["student_key"] in g.index:
            tier = g.loc[row["student_key"], "kmeans_tier"]
            st.markdown(f"**K-Means group:** <span style='color:{TIER_COLOR.get(tier, PURPLE)};font-weight:700'>"
                        f"{UI.esc(tier)}</span> (relative to all OULAD students; a grouping, not a prediction)",
                        unsafe_allow_html=True)
        else:
            st.caption("K-Means group: open At-Risk Students or Advanced Cluster Analysis once to see it here.")
    if not bool(row.get("has_vle_record", True)):
        UI.callout("warn", "This enrolment has <b>no click record</b> on the learning site, so clicks are shown as 0.")

    ind = _indicator_table(row, cohort)
    c1, c2 = st.columns(2)
    with c1:
        UI.section_title("Engagement over the weeks")
        wk = _load_weekly(_sig())
        if wk is None:
            UI.callout("note", "Weekly data not found. Run <code>python oulad_prep.py --force</code>.")
        else:
            mine = wk[wk["student_key"] == row["student_key"]].sort_values("week")
            med = _cohort_week_median(_sig(), mod, pres)
            if mine.empty:
                UI.callout("warn", "No weekly clicks recorded for this enrolment.")
            else:
                fig = go.Figure()
                fig.add_scatter(x=mine["week"], y=mine["clicks"], mode="lines+markers", name="You",
                                line=dict(color=PURPLE, width=3))
                if med is not None:
                    fig.add_scatter(x=med.index, y=med["p75"], mode="lines", line=dict(width=0), showlegend=False,
                                    hoverinfo="skip")
                    fig.add_scatter(x=med.index, y=med["p25"], mode="lines", line=dict(width=0), fill="tonexty",
                                    fillcolor="rgba(168,162,154,0.25)", name="Middle half of class",
                                    hoverinfo="skip")
                    fig.add_scatter(x=med.index, y=med["median"], mode="lines", name="Class typical (median)",
                                    line=dict(color="#8B8579", dash="dash"))
                fig.update_layout(xaxis_title="Week of the course (negative = before start)", yaxis_title="Clicks")
                UI.plot(UI.style_fig(fig, h=300, legend=True), key=f"{key}_weekly")
    with c2:
        UI.section_title("Coursework scores over time")
        ad = _load_assess(_sig())
        if ad is None:
            UI.callout("note", "Assessment data not found. Run <code>python oulad_prep.py --force</code>.")
        else:
            mine = ad[(ad["student_key"] == row["student_key"]) & (ad["assessment_type"] != "Exam")].copy()
            mine["day"] = mine["due_day"].fillna(mine["submitted_day"])
            mine = mine.dropna(subset=["score", "day"]).sort_values("day")
            if mine.empty:
                UI.callout("warn", "No scored coursework for this enrolment, so there is no score trend. "
                                   "Nothing was filled in.")
            else:
                cm = _cohort_assess_mean(_sig(), mod, pres)
                fig = go.Figure()
                fig.add_scatter(x=mine["day"], y=mine["score"], mode="lines+markers", name="Your score",
                                line=dict(color=PURPLE, width=3))
                if cm is not None and len(cm):
                    cmn = cm[cm["assessment_type"] != "Exam"].sort_values("due_day")
                    fig.add_scatter(x=cmn["due_day"], y=cmn["score"], mode="lines+markers", name="Class average",
                                    line=dict(color="#A8A29A", dash="dash"))
                fig.add_hline(y=PASS_MARK, line_dash="dot", line_color="#E03E52", annotation_text="pass mark 40")
                fig.update_layout(xaxis_title="Assessment day", yaxis_title="Score", yaxis_range=[0, 100])
                UI.plot(UI.style_fig(fig, h=300, legend=True), key=f"{key}_scores")

    UI.section_title("Risk and engagement indicators")
    if ind.empty:
        UI.callout("warn", "There is not enough data for this enrolment to compare with classmates.")
        return
    n_att = int((ind["Status"] == "Needs attention").sum())
    below_pass = (not pd.isna(row["avg_score"])) and row["avg_score"] < PASS_MARK
    level = "Needs attention" if (n_att >= 3 or below_pass and n_att >= 2) else ("Watch" if n_att >= 1 or below_pass else "On track")
    color = {"On track": "#1FA463", "Watch": "#C4831A", "Needs attention": "#E03E52"}[level]
    st.markdown(f"**Overall:** <span style='color:{color};font-weight:800;font-size:1.1rem'>{level}</span> "
                f"<span style='color:#6B7280'>({n_att} of {len(ind)} indicators in the lowest quarter of the class"
                f"{'; average score below the pass mark of 40' if below_pass else ''})</span>",
                unsafe_allow_html=True)
    show = ind.drop(columns=["col", "eff"]).copy()
    show["Status"] = show["Status"].map({"Strength": "✅ Strength", "On track": "➖ On track",
                                         "Needs attention": "⚠️ Needs attention"})
    t_col, r_col = st.columns([1.35, 1])
    with t_col:
        UI.show_df(show, height=UI.fit_h(len(show), cap=320))
    with r_col:
        theta = list(ind["Indicator"]) + [ind["Indicator"].iloc[0]]
        rvals = list(ind["eff"]) + [ind["eff"].iloc[0]]
        fig = go.Figure()
        fig.add_scatterpolar(r=[50] * len(theta), theta=theta, mode="lines", name="Class middle",
                             line=dict(color="#A8A29A", dash="dash"))
        fig.add_scatterpolar(r=rvals, theta=theta, fill="toself", name="You", line=dict(color=PURPLE, width=3),
                             fillcolor="rgba(91,65,196,0.25)")
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100])))
        UI.plot(UI.style_fig(fig, h=330, title="Better than ...% of classmates", legend=True), key=f"{key}_radar")
    st.caption("These indicators compare this student with classmates on the same course. They describe the past "
               "and do not predict the future result.")
    s_col, w_col = st.columns(2)
    strengths = ind[ind["Status"] == "Strength"]["Indicator"].tolist()
    weak = ind[ind["Status"] == "Needs attention"]
    with s_col:
        UI.section_title("Strengths")
        st.markdown("\n".join(f"- {s}" for s in strengths) if strengths else
                    "No indicator is in the top quarter of the class yet.")
    with w_col:
        UI.section_title("Weaknesses")
        st.markdown("\n".join(f"- {s}" for s in weak["Indicator"]) if len(weak) else
                    "No indicator is in the lowest quarter of the class.")
    UI.section_title("Suggested next steps" if not faculty else "Suggested support")
    tips = [ADVICE[c] for c in weak["col"] if c in ADVICE]
    if below_pass:
        tips.insert(0, "The average coursework score is below the pass mark of 40: arrange extra help on the "
                       "assessments with the lowest scores.")
    if tips:
        st.markdown("\n".join(f"- {t}" for t in tips))
    else:
        st.markdown("- Keep up the current routine; no indicator needs attention.")
    st.caption("Suggestions come from simple rules applied to the indicators above.")


def page_student_profile():
    if not _need_data("Student Profile", "Open one student's profile"):
        return
    if not _faculty_gate():
        return
    df = students()
    sel_key = st.session_state.get("oulad_sel_key")
    default = ""
    if sel_key:
        hit = df[df["student_key"] == sel_key]
        if len(hit):
            default = str(int(hit.iloc[0]["id_student"]))
    origin = st.session_state.get("oulad_back")
    if origin and origin != "Student Profile":
        st.button(f"← Back to {origin}", key="prof_back", on_click=UI.request_nav, args=(origin,))
    sid_txt = st.text_input("Student ID", value=default, key="prof_id", placeholder="Enter a student ID")
    if not sid_txt.strip():
        UI.callout("note", "Enter a student ID, or open a student from the Student Directory or At-Risk list.")
        return
    try:
        sid = int(sid_txt.strip())
    except ValueError:
        UI.callout("err", "Student ID must be a number.")
        return
    rows = df[df["id_student"] == sid]
    if rows.empty:
        UI.callout("warn", f"No student with ID {sid} was found.")
        return
    labels = [f"{r.code_module} · {r.code_presentation}" for r in rows.itertuples()]
    pick = labels[0]
    if len(labels) > 1:
        pick = st.selectbox("Course enrolment", labels, key=f"prof_enrol_{sid}")
    _profile_view(rows.iloc[labels.index(pick)], df, True, "fprof")


def page_my_profile():
    """The only page a Student account can open. The ID comes from the login, never from a widget."""
    if not _is_student():
        UI.page_header("My Profile", "Student accounts only", st.session_state.get("analysis"))
        UI.callout("note", "This page is for student accounts. Faculty can open any student from Student Profile.")
        return
    if not _need_data("My Profile", "Your own record"):
        return
    sid = _student_id()
    if sid is None:
        UI.callout("err", "<b>Your account is not linked to a student ID.</b> Ask your administrator to create the "
                          "account again with <code>python make_user.py</code> and enter your student ID.")
        return
    df = students()
    rows = df[df["id_student"] == sid]
    if rows.empty:
        UI.callout("warn", "No record was found for your student ID in this dataset.")
        return
    labels = [f"{r.code_module} · {r.code_presentation}" for r in rows.itertuples()]
    pick = labels[0]
    if len(labels) > 1:
        pick = st.selectbox("Your course enrolments", labels, key=f"my_enrol_{sid}")
    _profile_view(rows.iloc[labels.index(pick)], df, False, "myprof")


# ----------------------------------------------------------------------------
# Learning Outcomes
# ----------------------------------------------------------------------------
def page_learning_outcomes():
    if not _need_data("Learning Outcomes", "How real outcomes differ by course, background and behaviour"):
        return
    if not _faculty_gate():
        return
    df, _, _ = _cohort_filter(students(), "lo")
    if df.empty:
        UI.callout("warn", "No students match this selection.")
        return
    n = len(df)
    oc = df["final_result"].value_counts()
    UI.kpis([(("🏅" if o in ("Distinction", "Pass") else "⚠️"), o, f"{oc.get(o, 0):,}",
              f"{oc.get(o, 0) / n * 100:.1f}% of students", OUTCOME_COLORS[o]) for o in OUTCOMES], four_col=True)
    UI.callout("note", "Everything here is <b>descriptive</b>: it shows how recorded outcomes differ between groups. "
                       "It does not show cause, and it is not a prediction. Withdrawn students stop submitting, so "
                       "their lower scores partly reflect leaving.")
    mode = st.radio("Show outcome mix as", ["% of students", "Number of students"], horizontal=True, key="lo_mode")
    as_pct = mode.startswith("%")
    UI.section_title("Outcome mix by course")
    ct = df.assign(course=df["code_module"] + " " + df["code_presentation"])
    cnt = pd.crosstab(ct["course"], ct["final_result"]).reindex(columns=OUTCOMES, fill_value=0)
    val = cnt.div(cnt.sum(axis=1), axis=0) * 100 if as_pct else cnt
    fig = px.bar(val.reset_index().melt("course", var_name="Outcome", value_name="Value"), x="course", y="Value",
                 color="Outcome", color_discrete_map=OUTCOME_COLORS, barmode="stack")
    fig.update_layout(xaxis_title="", yaxis_title="% of students" if as_pct else "Students")
    UI.plot(UI.style_fig(fig, h=320, legend=True), key="lo_course")

    UI.section_title("Outcome mix by background")
    dims = {"highest_education": "Highest education", "age_band": "Age band", "imd_band": "Deprivation band (IMD)",
            "gender": "Gender", "disability": "Disability", "region": "Region"}
    pick = st.selectbox("Group students by", list(dims), format_func=lambda c: dims[c], key="lo_dim")
    g = df.assign(**{pick: df[pick].astype(str)})
    tab = pd.crosstab(g[pick], g["final_result"]).reindex(columns=OUTCOMES, fill_value=0)
    vv = tab.div(tab.sum(axis=1), axis=0) * 100 if as_pct else tab
    pc = vv.reset_index().melt(pick, var_name="Outcome", value_name="Value")
    fig = px.bar(pc, x=pick, y="Value", color="Outcome", color_discrete_map=OUTCOME_COLORS, barmode="stack")
    fig.update_layout(xaxis_title=dims[pick], yaxis_title="% of students" if as_pct else "Students")
    UI.plot(UI.style_fig(fig, h=320, legend=True), key="lo_dim_chart")
    tab.insert(0, "Students", tab.sum(axis=1))
    UI.show_df(tab.reset_index().rename(columns={pick: dims[pick]}), height=UI.fit_h(len(tab), cap=300))

    UI.section_title("Engagement and coursework by recorded outcome (medians)")
    med = (df.groupby("final_result")[["total_clicks", "active_days", "clicks_first_4_weeks", "avg_score",
                                       "n_late_submissions"]].median().reindex(OUTCOMES).round(1).reset_index())
    med.columns = ["Recorded outcome", "Total clicks", "Active days", "Clicks first 4 weeks", "Avg score",
                   "Late submissions"]
    UI.show_df(med, height=UI.fit_h(len(med), cap=240))
    measures = {"Average coursework score": "avg_score", "Total clicks": "total_clicks", "Active days": "active_days",
                "Clicks in first 4 weeks": "clicks_first_4_weeks", "Late submissions": "n_late_submissions"}
    mlabel = st.selectbox("Compare outcomes on", list(measures), key="lo_measure")
    mcol = measures[mlabel]
    d = df[df[mcol].notna()]
    if mcol in ("total_clicks", "clicks_first_4_weeks"):
        d = d[d[mcol] > 0]
    fig = px.box(d, x="final_result", y=mcol, color="final_result", color_discrete_map=OUTCOME_COLORS,
                 category_orders={"final_result": OUTCOMES}, log_y=mcol in ("total_clicks", "clicks_first_4_weeks"))
    fig.update_layout(xaxis_title="", yaxis_title=mlabel)
    UI.plot(UI.style_fig(fig, h=340, title=f"{mlabel} by recorded outcome"), key="lo_box")


# ----------------------------------------------------------------------------
# Advanced Cluster Analysis
# ----------------------------------------------------------------------------
def _tab_method(A):
    UI.section_title("Dataset used")
    meta = A.get("meta", {})
    st.markdown(
        f"Real **OULAD** data (Open University, UK): {meta.get('n_rows', A['n']):,} student enrolments, built by "
        f"`oulad_prep.py` from {meta.get('vle_rows_read', 0):,} raw click records. The app loads this small "
        f"processed file, not the 433 MB raw file.")
    UI.section_title("Features used")
    rows = []
    for fs, spec in ce.FEATURE_SETS.items():
        for c in spec["features"]:
            grp, how = FEATURE_DESC.get(c, ("", ""))
            rows.append({"Feature": ce.FEATURE_LABELS[c], "Group": grp, "What it means": how,
                         "In 'Engagement only'": "Yes" if c in ce.FEATURE_SETS["engagement"]["features"] else "No",
                         "In 'Engagement + performance'": "Yes"})
        break
    UI.show_df(pd.DataFrame(rows), height=UI.fit_h(len(rows), cap=380))
    st.caption("Final result, unregistration and exam score are never used as inputs, so the groups are "
               "independent of the outcome. The outcome is only compared afterwards.")
    UI.section_title("Why scaling is required")
    st.markdown(
        "K-Means, Agglomerative clustering and DBSCAN all work with **distances** between students. Clicks run into "
        "the thousands while the score is 0–100, so without scaling, clicks would decide every group and the score "
        "would be ignored. Every feature is therefore **standardised** (mean 0, standard deviation 1). The click "
        "counts are also put on a **log scale** first, because a few very heavy users would otherwise stretch them.")
    UI.section_title("The three algorithms")
    for name, why, how in [
        ("K-Means", "Fast, easy to explain, gives every student a group; the standard first choice.",
         "Picks K centres, puts each student with the nearest centre, moves each centre to the middle of its "
         "students, and repeats until nothing changes. Tried for K = 2 to 8."),
        ("Agglomerative (Ward)", "Builds groups a different way (bottom-up), so it checks that K-Means groups are "
                                 "not just an artefact of K-Means.",
         "Starts with every student alone and keeps merging the two groups whose merge adds the least spread, until K "
         "groups remain. It needs every pairwise distance, so it is fitted on a random sample of students and the "
         "rest join the nearest group."),
        ("DBSCAN", "Can find groups of any shape and mark unusual students as noise, but only if the data has dense "
                   "islands separated by gaps. It is tested honestly, not assumed.",
         "A student with enough neighbours inside a small radius (eps) starts a dense group; connected dense students "
         "form one group; anyone far from every group is noise. Five eps values from the k-distance curve are tried.")]:
        with st.expander(name):
            st.markdown(f"**Why selected:** {why}")
            st.markdown(f"**How it works:** {how}")
    UI.section_title("How the number of groups (K) is chosen")
    st.markdown(
        "K-Means is run for K = 2 to 8 and scored with **Silhouette** (higher is better), **Davies-Bouldin** (lower is "
        "better) and **Calinski-Harabasz** (higher is better). K is the value with the best average rank over these "
        "three; the **elbow** of the WCSS (inertia) curve is shown as a cross-check. You can also set K by hand.")
    UI.section_title("What the scores mean")
    st.markdown(
        "- **Silhouette** (−1 to 1): how clearly students sit in their own group; above 0.5 is reasonable, below 0.25 "
        "means the groups overlap a lot.\n"
        "- **Davies-Bouldin**: how similar each group is to its closest neighbour; lower is better.\n"
        "- **Calinski-Harabasz**: between-group spread divided by within-group spread; higher is better.\n"
        "- **WCSS / inertia** (K-Means only): total squared distance of students to their centre; it always falls as K "
        "grows, so it is read as an elbow, not a minimum.")


def _tab_k(R):
    t = R["k_table"]
    UI.callout("note", f"<b>Suggested K = {R['suggested_k']}</b> (best average rank). Votes by metric: "
                       f"Silhouette K = {R['k_votes']['Silhouette']}, Davies-Bouldin K = "
                       f"{R['k_votes']['Davies-Bouldin']}, Calinski-Harabasz K = {R['k_votes']['Calinski-Harabasz']}. "
                       f"Elbow of WCSS: K = {R['elbow_k']}. <b>K used: {R['k_used']}.</b>")
    c1, c2 = st.columns(2)
    for col, ttl, area, ykey in [("Silhouette", "Silhouette (higher is better)", c1, "k1"),
                                 ("Davies-Bouldin", "Davies-Bouldin (lower is better)", c2, "k2"),
                                 ("Calinski-Harabasz", "Calinski-Harabasz (higher is better)", c1, "k3"),
                                 ("WCSS (inertia)", "WCSS / inertia (look for the elbow)", c2, "k4")]:
        with area:
            fig = px.line(t, x="K", y=col, markers=True, color_discrete_sequence=[PURPLE])
            fig.add_vline(x=R["k_used"], line_dash="dash", line_color="#E03E52")
            UI.plot(UI.style_fig(fig, h=250, title=ttl), key=f"acs_{ykey}")
    UI.show_df(_pretty(t), height=UI.fit_h(len(t), cap=330))


def _tab_compare(R):
    comp = R["comparison"].copy()
    UI.section_title("Algorithm comparison (calculated from this data)")
    UI.show_df(_pretty(comp), height=UI.fit_h(len(comp), cap=200))
    st.caption("All three algorithms use the same scaled data. Silhouette is measured on one shared random sample "
               f"of {R['settings']['silhouette_sample']:,} students. DBSCAN scores ignore its noise points. "
               "A dash means the value is not defined for that algorithm.")
    v = R["verdict"]
    UI.callout("ok" if not v.get("weak_structure") else "warn", f"<b>Which performed better?</b> {UI.esc(v['text'])}")
    st.caption(v["caveat"])
    c1, c2, c3 = st.columns(3)
    c1.metric("K-Means vs Ward agreement (ARI)", f"{R['agreement_ari_kmeans_vs_agglo']:.2f}",
              help="1 means both algorithms put students into identical groups.")
    c2.metric("Groups found by DBSCAN", f"{R['dbscan']['trials'].loc[R['dbscan']['trials']['eps percentile'] == R['dbscan']['chosen_percentile'], 'clusters found'].iloc[0]}")
    c3.metric("DBSCAN suitable?", "Yes" if R["dbscan"]["suitable"] else "No")
    UI.section_title("DBSCAN trials")
    UI.show_df(_pretty(R["dbscan"]["trials"]), height=UI.fit_h(len(R["dbscan"]["trials"]), cap=260))
    fig = go.Figure(go.Scatter(y=R["dbscan"]["kdist"], mode="lines", line=dict(color=PURPLE)))
    fig.update_layout(xaxis_title="Students (sorted, thinned)", yaxis_title=f"Distance to neighbour {R['dbscan']['min_samples']}")
    UI.plot(UI.style_fig(fig, h=250, title="k-distance curve used to choose eps"), key="acs_kdist")
    st.caption("A sharp bend in this curve would suggest a natural eps. A smooth curve means there is no clear gap "
               "between dense groups.")
    d = R["dendrogram"]
    UI.section_title("Agglomerative (Ward) dendrogram (last 24 merges of the sample)")
    fig = go.Figure()
    for xs, ys in zip(d["icoord"], d["dcoord"]):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=PURPLE, width=1.5), showlegend=False,
                        hoverinfo="skip")
    if d.get("cut_height"):
        fig.add_hline(y=d["cut_height"], line_dash="dash", line_color="#E03E52",
                      annotation_text=f"cut for K = {R['k_used']}")
    fig.update_layout(xaxis=dict(showticklabels=False, title="Merged groups"), yaxis_title="Ward distance")
    UI.plot(UI.style_fig(fig, h=280), key="acs_dendro")


def _tab_groups(R):
    avail = [a for a in ce.ALGORITHMS if a != ce.ALGO_DBSCAN or R["dbscan"]["suitable"]]
    algo = st.radio("Algorithm", avail, horizontal=True, key=f"acs_algo_{len(avail)}")
    res = R["algorithms"][algo]
    table = res["table"]
    S = R["students"]
    tag = ALGO_KEY[algo]
    UI.section_title("Students in each cluster")
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.bar(table, x="cluster", y="students", color="tier", text="students",
                     color_discrete_map=TIER_COLOR)
        fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title="", yaxis_title="Students")
        UI.plot(UI.style_fig(fig, h=300, title="Cluster distribution", legend=True), key=f"acs_sizes_{tag}")
    with c2:
        fig = px.pie(table, names="cluster", values="students", color="tier", color_discrete_map=TIER_COLOR, hole=.45)
        fig.update_traces(textinfo="percent+label")
        UI.plot(UI.style_fig(fig, h=300, title="Share of grouped students"), key=f"acs_pie_{tag}")
    show = table[["cluster", "tier", "students", "share_pct", "description"]].copy()
    show["share_pct"] = show["share_pct"].round(1)
    show.columns = ["Cluster", "Interpretation", "Students", "Share %", "What characterises it"]
    UI.show_df(show, height=UI.fit_h(len(show), cap=300))

    UI.section_title("PCA 2D view")
    ex = R["pca"]["explained"]
    samp = S.sample(min(6000, len(S)), random_state=1).copy()
    samp["Group"] = samp[f"{tag}_cluster"] + " · " + samp[f"{tag}_tier"]
    spare = ["#6D4AD8", "#0EA5A4", "#8B5CF6", "#F59E0B", "#64748B"]
    cmap, used = {}, set()
    for g_name, tier_name in samp[["Group", f"{tag}_tier"]].drop_duplicates().itertuples(index=False):
        col = TIER_COLOR.get(tier_name)
        if col is None or col in used:
            col = next((c for c in spare if c not in used), "#94A3B8")
        used.add(col)
        cmap[g_name] = col
    samp["student_key"] = samp.index
    fig = px.scatter(samp, x="PC1", y="PC2", color="Group", opacity=0.55, color_discrete_map=cmap,
                     category_orders={"Group": sorted(cmap)}, custom_data=["student_key"],
                     labels={"PC1": f"PC1 ({ex[0] * 100:.0f}% of variance)", "PC2": f"PC2 ({ex[1] * 100:.0f}% of variance)"})
    fig.update_traces(marker=dict(size=5), unselected=dict(marker=dict(opacity=0.12)))
    pts = _plot_select(UI.style_fig(fig, h=420, legend=True), f"acs_pca_{tag}_{abs(hash(str(st.session_state.get('oulad_cparams')))) % 10**6}", ("box", "lasso"))
    keys = _selected_keys(pts)
    if keys:
        full = students().set_index("student_key")
        sel = full.loc[full.index.intersection(keys)]
        everyone = full.loc[full.index.intersection(S.index)]
        st.markdown(f"**{len(sel):,} students selected.** Compare them with everyone who was grouped:")
        UI.show_df(_group_summary(sel, everyone, "Selected students"), height=150)
        st.caption("Select a region of the plot to see who is there; click empty space to clear.")
    st.caption(f"PCA squeezes the {len(R['features'])} features into 2 axes that keep {R['pca']['total_explained'] * 100:.0f}% "
               f"of the variation (6,000 random students plotted). Groups that overlap here overlap in the data, "
               f"which matches the low Silhouette score.")
    ld = R["pca"]["loadings"].copy()
    ld.index = [R["feature_labels"][i] for i in ld.index]
    with st.expander("What PC1 and PC2 are made of (loadings)"):
        UI.show_df(ld.round(2).reset_index().rename(columns={"index": "Feature"}), height=UI.fit_h(len(ld), cap=340))

    UI.section_title("Cluster-wise feature comparison")
    z = res["profile_z"].copy()
    z.columns = [R["feature_labels"][c] for c in z.columns]
    fig = go.Figure(go.Heatmap(z=z.values, x=list(z.columns), y=list(z.index), zmid=0, colorscale=[[0, "#F3B8C0"], [0.5, "#F7F6F0"], [1, "#5B41C4"]],
                               text=np.round(z.values, 2), texttemplate="%{text}", colorbar=dict(title="SD")))
    UI.plot(UI.style_fig(fig, h=max(220, 70 * len(z))), key=f"acs_heat_{tag}")
    st.caption("Each cell is the cluster's average in standard deviations from the all-student average "
               "(positive = above average).")
    med = res["profile_median"].copy()
    med.columns = [R["feature_labels"][c] for c in med.columns]
    UI.show_df(med.round(1).reset_index().rename(columns={"index": "Cluster"}), height=UI.fit_h(len(med), cap=300))
    st.caption("Median value of each feature in original units.")

    if UI.can_export("results"):
        out = S[[f"{tag}_cluster", f"{tag}_tier", "final_result"]].reset_index()
        out.columns = ["student_key", "cluster", "interpretation", "recorded_outcome"]
        st.download_button(f"Download {algo} assignments (CSV)", _csv(out), f"oulad_{tag}_groups.csv",
                           "text/csv", key=f"acs_dl_{tag}")


def _tab_outcomes(R):
    UI.callout("warn", "<b>Clustering does not predict dropout.</b> The groups were built without ever seeing the "
                       "outcome. Below, the real recorded outcome is shown for each group only to check how the "
                       "groups relate to what happened.")
    algo = st.radio("Algorithm", ce.ALGORITHMS, horizontal=True, key="acs_out_algo")
    res = R["algorithms"][algo]
    pct = res["outcome_pct"].copy()
    pct = pct[pct.index != "Noise"] if "Noise" in pct.index else pct
    long = pct.reset_index().melt(id_vars=pct.index.name or "index", var_name="Outcome", value_name="%")
    xcol = long.columns[0]
    fig = px.bar(long, x=xcol, y="%", color="Outcome", color_discrete_map=OUTCOME_COLORS, barmode="stack")
    fig.update_layout(xaxis_title="", yaxis_title="% of cluster (recorded outcome)")
    UI.plot(UI.style_fig(fig, h=320, legend=True), key=f"acs_oc_{ALGO_KEY[algo]}")
    UI.show_df(res["outcome_counts"].reset_index().rename(columns={"index": "Cluster", "cluster": "Cluster"}),
               height=UI.fit_h(len(res["outcome_counts"]), cap=260))
    oc = R["outcome_check"]
    UI.section_title("How strongly groups line up with real outcomes")
    UI.show_df(_pretty(oc), height=UI.fit_h(len(oc), cap=200))
    st.caption("NMI and ARI near 0 mean the groups carry little information about the final outcome; near 1 means they "
               "almost match it. Low values here are expected: clustering describes behaviour, it is not a "
               "dropout classifier.")
    nc = R["not_clustered"]
    if len(nc):
        UI.section_title("Students who could not be grouped")
        UI.show_df(nc, height=UI.fit_h(len(nc), cap=240))


def page_cluster_analysis():
    if not _need_data("Advanced Cluster Analysis", "K-Means, Agglomerative and DBSCAN compared on real student data"):
        return
    if not _faculty_gate():
        return
    A = st.session_state["analysis"]
    UI.callout("note", "<b>What this page does.</b> It groups students who behave and score alike, compares three "
                       "clustering algorithms with real quality scores, and shows what each group looks like. "
                       "Clustering <b>identifies groups</b>; it does <b>not predict dropout</b>.")
    mods = [ALL_M] + sorted(students()["code_module"].unique())
    pres = [ALL_P] + sorted(students()["code_presentation"].unique())
    with st.form("acs_form"):
        c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
        fs = c1.selectbox("Features", list(FEATURE_SET_LABEL), format_func=lambda k: FEATURE_SET_LABEL[k])
        mod = c2.selectbox("Module", mods)
        pr = c3.selectbox("Presentation", pres)
        kc = c4.selectbox("Number of groups (K)", ["Automatic"] + [f"K = {k}" for k in ce.K_RANGE])
        run = st.form_submit_button("Run cluster analysis", type="primary", use_container_width=True)
    if run:
        st.session_state["oulad_cparams"] = (fs, mod, pr, 0 if kc == "Automatic" else int(kc.split("=")[1]))
    params = st.session_state.get("oulad_cparams")
    R = None
    if params:
        try:
            with st.spinner("Running the analysis (the first run for all students takes about a minute; "
                            "results are then saved) ..."):
                R = cached_cluster(_sig(), _engine_version(), *params)
            if params == ("combined", ALL_M, ALL_P, 0):
                st.session_state["oulad_groups"] = R["students"][["kmeans_cluster", "kmeans_tier"]]
        except ValueError as e:
            UI.callout("err", f"<b>Cannot run this selection.</b> {UI.esc(e)}")
        except Exception as e:  # keep the page usable and the message readable
            UI.callout("err", f"<b>The analysis failed.</b> {UI.esc(e)}")
    else:
        UI.callout("warn", "Choose the settings above and press <b>Run cluster analysis</b>. The explanation in the "
                           "first tab is available right away.")
    if R is not None:
        UI.kpis([
            ("👥", "Students grouped", f"{R['n_eligible']:,}", f"of {R['n_total']:,} in selection", PURPLE),
            ("🧩", "Groups (K)", str(R["k_used"]), "chosen from the data" if not params[3] else "set by you", "#46329B"),
            ("📐", "Best silhouette", f"{R['comparison']['Silhouette'].max():.3f}", "higher is better", "#6D4AD8"),
            ("🏁", "Better algorithm", str(R["verdict"]["winner"]), "by average rank", "#1FA463"),
        ], four_col=True)
        st.caption(f"Showing: {R['title']} · module: {params[1]} · presentation: {params[2]} · "
                   f"K: {'automatic' if not params[3] else params[3]}. {R['note']} (computed in {R['seconds']} s, "
                   f"random seed {R['settings']['random_state']}). Change the settings above and press Run to update.")
    tabs = st.tabs(["1 · Data & method", "2 · Choosing K", "3 · Algorithm comparison", "4 · Groups & PCA",
                    "5 · Groups vs real outcomes"])
    with tabs[0]:
        _tab_method(A)
    for tab, fn in zip(tabs[1:], (_tab_k, _tab_compare, _tab_groups, _tab_outcomes)):
        with tab:
            if R is None:
                st.info("Run the cluster analysis above to see this section.")
            else:
                fn(R)


ROUTES = {
    "Class Overview": page_class_overview,
    "Student Directory": page_student_directory,
    "At-Risk Students": page_at_risk,
    "Student Profile": page_student_profile,
    "Advanced Cluster Analysis": page_cluster_analysis,
    "Learning Outcomes": page_learning_outcomes,
    "My Profile": page_my_profile,
}
