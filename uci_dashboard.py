"""
EduLens: UCI "Predict Students' Dropout and Academic Success" pages
matched to the reference UI layout while computing all figures from the
actual dataset and model outputs.
"""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import outcome_model as om

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "outcome_model"
MIN_STUDENTS = 100

UCI_PAGES = ["Class Overview", "Student Directory", "At-Risk Students", "Student Profile"]
UCI_DEFAULT_PAGE = "Class Overview"
UCI_PAGE_INFO = {
    "Class Overview": "A quick snapshot of your class performance and dropout risk.",
    "Student Directory": "Every student with their predicted outcome. Click a row to open the student's profile.",
    "At-Risk Students": "Review students with higher model-estimated dropout probability.",
    "Student Profile": "One student's prediction, graphs and details.",
}
SCENARIO_LABEL = {
    "first_semester": "After the 1st semester (more accurate)",
    "early": "At admission only (earliest, less accurate)",
}
OUTCOME_ORDER = ["Dropout", "Enrolled", "Graduate"]

COURSES = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}
YES_NO = {0: "No", 1: "Yes"}
BINARY_MAP = {
    "Gender": {0: "Female", 1: "Male"},
    "Scholarship holder": YES_NO,
    "Debtor": YES_NO,
    "Tuition fees up to date": YES_NO,
    "Displaced": YES_NO,
    "International": YES_NO,
    "Educational special needs": YES_NO,
    "Daytime/evening attendance": {0: "Evening", 1: "Daytime"},
}
FEATURE_LABEL = {
    "Curricular units 1st sem (approved)": "1st-sem units passed",
    "Curricular units 1st sem (grade)": "1st-sem average grade",
    "Curricular units 1st sem (evaluations)": "1st-sem exams taken",
    "Curricular units 1st sem (enrolled)": "1st-sem units enrolled",
    "Curricular units 1st sem (credited)": "1st-sem units credited",
    "Curricular units 1st sem (without evaluations)": "1st-sem units without exam",
    "Previous qualification (grade)": "Previous qualification grade",
    "Age at enrollment": "Age at enrolment",
}

UI = SimpleNamespace()


def bind(**helpers):
    UI.__dict__.update(helpers)


# ----------------------------------------------------------------------------
# Pure helpers & model runner (preserved)
# ----------------------------------------------------------------------------
def course_name(code):
    try:
        return COURSES.get(int(code), f"Course {int(code)}")
    except (TypeError, ValueError):
        return "Unknown"


def value_text(col, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if col == "Course":
        return course_name(v)
    if col in BINARY_MAP:
        try:
            return BINARY_MAP[col].get(int(v), str(v))
        except (TypeError, ValueError):
            return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else f"{v:.1f}"
    return str(v)


def read_chosen_columns(df):
    out = om.clean_uci_columns(df).reset_index(drop=True)
    for c in om.ALL_FEATURE_COLS:
        if c in out.columns and out[c].dtype == object:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def validate_uci_upload(raw):
    u = om.validate_uci(raw, require_target=True)
    errors, warnings = list(u["errors"]), list(u["warnings"])
    n = len(raw)
    if not errors:
        if n < MIN_STUDENTS:
            errors.append(
                f"Only {n} students found. At least {MIN_STUDENTS} are needed to train and test a "
                "prediction model."
            )
        dead = [c for c, k in u["nulls"].items() if k == n]
        if dead:
            errors.append("These columns have no valid numbers: " + ", ".join(dead) + ".")
    return {
        "errors": errors,
        "warnings": warnings,
        "kind": "uci",
        "n": n,
        "n_cols": raw.shape[1],
        "rows": [],
        "used": [],
        "missing_cells": int(sum(u["nulls"].values())),
        "dup_rows": int(u["n_duplicate_rows"]),
        "dup_ids": 0,
        "uci": u,
    }


def _config(df_scenarios, fast):
    return {"cv": 5, "repeats": 1, "fast": fast, "scenarios": list(df_scenarios)}


def _accepted_hashes(df, fast):
    return {
        om.fingerprint(df, _config(s, fast))
        for s in (om.DEFAULT_SCENARIOS, om.DEFAULT_SCENARIOS + ("early_extended",))
    }


def saved_results_match(df, out_dir=OUT_DIR, fast=False):
    out = Path(out_dir)
    try:
        S = om.load_summary(out)
    except Exception:
        return False
    if S.get("config_hash") not in _accepted_hashes(df, fast):
        return False
    return all(
        sc in S.get("scenarios", {}) and (out / sc / "student_predictions.csv").exists()
        for sc in om.DEFAULT_SCENARIOS
    )


def load_saved(out_dir=OUT_DIR, scenarios=om.DEFAULT_SCENARIOS):
    out = Path(out_dir)
    S = om.load_summary(out)
    res = {"meta": S["meta"], "config_hash": S.get("config_hash", ""), "caveats": S["caveats"], "scenarios": {}}
    for sc in scenarios:
        d, s = out / sc, S["scenarios"][sc]
        ens = dict(s["ensemble"])
        ens["adopted"] = str(ens.get("adopted")).lower() == "true"
        res["scenarios"][sc] = {
            "info": s["info"],
            "selected_model": s["selected_model"],
            "best_single_model": s["best_single_model"],
            "ensemble": ens,
            "holdout": {
                **s["holdout"],
                "confusion": pd.read_csv(d / "holdout_confusion.csv", index_col=0),
                "per_class": pd.read_csv(d / "holdout_per_class.csv"),
            },
            "cv_summary": pd.read_csv(d / "cv_summary.csv"),
            "importance": pd.read_csv(d / "permutation_importance.csv"),
            "predictions": pd.read_csv(d / "student_predictions.csv", index_col="row"),
        }
    return res


def build_uci_analysis(name, raw, progress=None, out_dir=OUT_DIR, fast=False, n_jobs=-1):
    step = progress or (lambda p, t: None)
    step(5, "Reading the UCI file...")
    df = read_chosen_columns(raw)
    v = om.validate_uci(df, require_target=True)
    if v["errors"]:
        raise ValueError(" ".join(v["errors"]))
    from_cache = saved_results_match(df, out_dir, fast)
    if from_cache:
        step(60, "Loading the saved prediction results for this file...")
    else:
        step(8, "Training the prediction models...")
        res = om.run_outcome_analysis(
            df,
            scenarios=om.DEFAULT_SCENARIOS,
            fast=fast,
            n_jobs=n_jobs,
            progress=lambda f, t: step(int(8 + 82 * f), t),
        )
        om.save_results(res, out_dir, om.fingerprint(df, _config(om.DEFAULT_SCENARIOS, fast)))
    step(92, "Preparing the student table...")
    R = load_saved(out_dir)
    for sc, r in R["scenarios"].items():
        if len(r["predictions"]) != len(df):
            raise ValueError(f"Saved results for '{sc}' do not match the file ({len(r['predictions'])} vs {len(df)} rows).")
    step(100, "Done.")
    return {
        "name": name,
        "n": len(df),
        "kind": "uci",
        "df": df,
        "results": R,
        "id_col": None,
        "from_cache": from_cache,
        "built": time.strftime("%Y-%m-%d %H:%M"),
    }


# ----------------------------------------------------------------------------
# Tables and numbers computed from dataset & model outputs
# ----------------------------------------------------------------------------
def student_table(A, scenario):
    df, pred = A["df"], A["results"]["scenarios"][scenario]["predictions"].reset_index(drop=True)
    n = len(df)
    enrolled = df["Curricular units 1st sem (enrolled)"]
    passed = df["Curricular units 1st sem (approved)"]
    t = pd.DataFrame({
        "Student": np.arange(1, n + 1),
        "Course": df["Course"].map(course_name),
        "Age": df["Age at enrollment"],
        "Gender": [value_text("Gender", v) for v in df["Gender"]],
        "Scholarship": [value_text("Scholarship holder", v) for v in df["Scholarship holder"]],
        "Admission grade": df["Admission grade"].round(1),
        "1st sem: units passed": [f"{value_text('x', a)} of {value_text('x', e)}" for a, e in zip(passed, enrolled)],
        "1st sem: average grade": df["Curricular units 1st sem (grade)"].round(1),
        "Predicted outcome": pred["Predicted outcome"].to_numpy(),
        "Dropout chance (%)": (pred["P(Dropout)"] * 100).round(0).astype(int).to_numpy(),
    })
    if "Target" in df.columns:
        t["Actual outcome (in file)"] = df["Target"].to_numpy()
    return t


def filter_table(t, outcomes, course):
    v = t[t["Predicted outcome"].isin(outcomes)]
    if course and course not in ("All courses", "All Courses"):
        v = v[v["Course"] == course]
    return v.sort_values(["Dropout chance (%)", "Student"], ascending=[False, True]).reset_index(drop=True)


def student_percentiles(df, i):
    cols = [
        ("Admission grade", "Admission grade"),
        ("Previous qualification (grade)", "Previous qualification"),
        ("Curricular units 1st sem (approved)", "1st-sem units passed"),
        ("Curricular units 1st sem (grade)", "1st-sem average grade"),
        ("Curricular units 1st sem (evaluations)", "1st-sem exams taken"),
    ]
    out = []
    for c, short_lbl in cols:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() > 1 and pd.notna(s.iat[i]):
            out.append((short_lbl, float(s.rank(pct=True).iat[i] * 100)))
    return out


def student_details(df, i):
    r = df.iloc[i]
    rows = [
        ("Course", "Course"),
        ("Scholarship holder", "Scholarship"),
        ("Age at enrollment", "Age"),
        ("Admission grade", "Admission grade"),
        ("Gender", "Gender"),
        ("Daytime/evening attendance", "Attends"),
        ("Previous qualification (grade)", "Previous qualification grade"),
        ("Curricular units 1st sem (approved)", "1st-sem units passed"),
        ("Curricular units 1st sem (grade)", "1st-sem average grade"),
        ("Curricular units 1st sem (enrolled)", "1st-sem units enrolled"),
        ("Tuition fees up to date", "Tuition up to date"),
        ("Debtor", "Debtor"),
    ]
    return pd.DataFrame([{"Detail": lab, "Value": value_text(c, r[c])} for c, lab in rows if c in df.columns])


def outcome_counts(A, scenario):
    p = A["results"]["scenarios"][scenario]["predictions"]["Predicted outcome"].value_counts()
    return {c: int(p.get(c, 0)) for c in OUTCOME_ORDER}


def _need_uci(A):
    return A is not None and A.get("kind") == "uci"


def _open_profile(student_no: int, return_to: str = "Student Directory"):
    st.session_state["uci_pick"] = int(student_no)
    st.session_state["uci_profile_back"] = return_to
    UI.request_nav("Student Profile")
    st.rerun()


def _paginate(df: pd.DataFrame, state_key: str, page_size: int = 20):
    total = len(df)
    pages = max(1, (total + page_size - 1) // page_size)
    cur = max(1, min(int(st.session_state.get(state_key, 1)), pages))
    st.session_state[state_key] = cur
    s = (cur - 1) * page_size
    e = min(s + page_size, total)
    return df.iloc[s:e].reset_index(drop=True), cur, pages, s, e


def _page_numbers(cur: int, pages: int):
    if pages <= 7:
        return list(range(1, pages + 1))
    nums = [1, 2, 3, 4, 5]
    if cur > 5 and cur < pages:
        nums = sorted({1, cur - 1, cur, cur + 1, pages})
    elif cur >= pages:
        nums = [1, pages - 2, pages - 1, pages]
    return nums


def _pagination_bar(state_key: str, cur: int, pages: int, s: int, e: int, total: int):
    if total == 0:
        return
    nums = _page_numbers(cur, pages)
    cols = st.columns([2.2] + [0.65] * (len(nums) + 2) + [0.95])
    cols[0].caption(f"Showing {s + 1}–{e} of {total:,} students")
    with cols[1]:
        if st.button("< Previous", key=f"{state_key}_prev", disabled=(cur <= 1), use_container_width=True):
            st.session_state[state_key] = cur - 1
            st.rerun()
    for idx_p, p_num in enumerate(nums):
        with cols[2 + idx_p]:
            if st.button(
                str(p_num),
                key=f"{state_key}_p_{p_num}",
                type="primary" if p_num == cur else "secondary",
                use_container_width=True,
            ):
                st.session_state[state_key] = p_num
                st.rerun()
    with cols[2 + len(nums)]:
        if st.button(f"{pages}", key=f"{state_key}_last", type="primary" if cur == pages else "secondary", use_container_width=True):
            st.session_state[state_key] = pages
            st.rerun()
    with cols[-1]:
        if st.button("Next >", key=f"{state_key}_next", disabled=(cur >= pages), use_container_width=True):
            st.session_state[state_key] = cur + 1
            st.rerun()


def _outcome_badge(outcome: str) -> str:
    o = str(outcome)
    if o == "Dropout":
        return '<span class="pill pill-red">Dropout</span>'
    if o == "Graduate":
        return '<span class="pill pill-green">Graduate</span>'
    return '<span class="pill pill-muted">Enrolled</span>'


def _risk_badge(drop_pct: int) -> str:
    if drop_pct >= 70:
        return '<span class="pill pill-red">High</span>'
    if drop_pct >= 40:
        return '<span class="pill pill-amber">Medium</span>'
    return '<span class="pill pill-green">Low</span>'


def _dropout_pill(drop_pct: int) -> str:
    cls = "prob-pill" if drop_pct >= 50 else "prob-pill prob-pill-low"
    return f'<span class="{cls}">{int(drop_pct)}%</span>'


def _dropout_bar(drop_pct: int) -> str:
    val = max(0, min(100, int(drop_pct)))
    fill_cls = "prob-bar-fill high" if val >= 70 else "prob-bar-fill"
    return (
        f'<div class="prob-bar-wrap">'
        f'<span class="prob-bar-track"><span class="{fill_cls}" style="width:{val}%;"></span></span>'
        f'<b>{val}%</b></div>'
    )


# ----------------------------------------------------------------------------
# Pages matching Reference Screenshots 2, 3, 4, 5
# ----------------------------------------------------------------------------
def page_class_overview():
    A = st.session_state.get("analysis")
    UI.page_header("Class Overview", "A quick snapshot of your class performance and dropout risk.", A)
    if not _need_uci(A):
        UI.callout("note", "Upload the UCI student dropout file in the sidebar and press Run Analysis.")
        return

    df = A["df"]
    n = len(df)
    target = df["Target"].astype(str) if "Target" in df.columns else pd.Series([], dtype=str)
    actual = target.value_counts()
    graduate = int(actual.get("Graduate", 0))
    dropout = int(actual.get("Dropout", 0))
    finished = graduate + dropout

    success_rate = (graduate / finished * 100.0) if finished else 0.0
    dropout_rate = (dropout / finished * 100.0) if finished else 0.0

    grade_col = "Curricular units 1st sem (grade)"
    grades = pd.to_numeric(df.get(grade_col, pd.Series(index=df.index, dtype=float)), errors="coerce")
    valid_grades = grades[grades > 0]
    avg_grade = float(valid_grades.mean()) if len(valid_grades) else 0.0

    pred = A["results"]["scenarios"]["first_semester"]["predictions"].reset_index(drop=True)
    risk = pd.to_numeric(pred["P(Dropout)"], errors="coerce").fillna(0).clip(0, 1)
    high_risk_cnt = int((risk >= 0.70).sum())

    UI.kpis([
        ("👥", "Total Students", f"{n:,}", "In the uploaded file", "#5B41C4"),
        ("✅", "Success Rate", f"{success_rate:.1f}%", "graduated, of finished students", "#1FA463"),
        ("⚠️", "Dropout Rate", f"{dropout_rate:.1f}%", "dropped out, of finished students", "#E03E52"),
        ("📊", "Avg Grade", f"{avg_grade:.1f}", "1st semester, out of 20", "#4C6EF5"),
    ], four_col=True)

    # Middle row: Performance Overview (donut) + Academic Performance (line)
    mid_l, mid_r = st.columns([1.05, 1.25], gap="medium")
    with mid_l:
        with st.container(border=True):
            UI.section_title("Performance Overview")
            if finished > 0:
                fig_d = go.Figure(go.Pie(
                    labels=[f"Graduated ({success_rate:.1f}%)", f"Dropped Out ({dropout_rate:.1f}%)"],
                    values=[graduate, dropout],
                    hole=0.66,
                    sort=False,
                    marker=dict(colors=["#1FA463", "#E85A6C"]),
                    textinfo="none",
                    hovertemplate="%{label}: %{value:,} students<extra></extra>",
                ))
                fig_d.add_annotation(
                    text=f"<b>{success_rate:.1f}%</b><br><span style='font-size:11px;color:#6B6585'>Success Rate</span>",
                    x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#19113D"),
                )
                fig_d.update_layout(
                    legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=0.82, font=dict(size=11.5))
                )
                fig_d.update_layout(margin=dict(t=12, b=12, l=8, r=135), height=235, paper_bgcolor="rgba(0,0,0,0)", showlegend=True)
                st.plotly_chart(fig_d, use_container_width=True, key="uci_perf_donut", theme=None)
            else:
                UI.callout("note", "No finished Graduate/Dropout records available.")

    with mid_r:
        with st.container(border=True):
            hdr_l, hdr_r = st.columns([2, 1])
            with hdr_l:
                UI.section_title("Academic Performance")
            with hdr_r:
                st.markdown('<div style="text-align:right;font-size:.78rem;font-weight:700;color:#5B41C4;">● Average grade</div>', unsafe_allow_html=True)

            passed_col = "Curricular units 1st sem (approved)"
            if passed_col in df.columns and grade_col in df.columns:
                p_vals = pd.to_numeric(df[passed_col], errors="coerce")
                g_vals = pd.to_numeric(df[grade_col], errors="coerce")
                sub_perf = pd.DataFrame({"Units": p_vals, "Grade": g_vals}).dropna()
                sub_perf = sub_perf[(sub_perf["Units"] >= 1) & (sub_perf["Units"] <= 7) & (sub_perf["Grade"] > 0)]
                if not sub_perf.empty:
                    grp = sub_perf.groupby("Units", as_index=False)["Grade"].mean().sort_values("Units")
                    fig_line = px.line(grp, x="Units", y="Grade", markers=True)
                    fig_line.update_traces(
                        line=dict(color="#6D4AD8", width=2.5),
                        marker=dict(size=6, color="#6D4AD8"),
                        fill="tozeroy",
                        fillcolor="rgba(109,74,216,0.12)",
                        hovertemplate="Units passed: %{x}<br>Avg grade: %{y:.2f}<extra></extra>",
                    )
                    fig_line.update_layout(
                        yaxis=dict(range=[0, max(15, float(grp["Grade"].max()) + 2)], title=""),
                        xaxis=dict(tickmode="linear", dtick=1, title="Units passed in the 1st semester"),
                    )
                    UI.plot(UI.style_fig(fig_line, 235, legend=False), "uci_acad_line")
                else:
                    UI.plot(None)
            else:
                UI.plot(None)

    # Bottom row: Quick Insights | Top Performers | Highest-Risk Students
    b1, b2, b3 = st.columns([1.05, 1.1, 1.15], gap="medium")

    with b1:
        with st.container(border=True):
            UI.section_title("⚡ Quick Insights")
            st.markdown(
                f'<div class="insight-item"><span class="insight-ic">✅</span>'
                f'<span><b>{success_rate:.1f}%</b> of students with a final outcome graduated.</span></div>'
                f'<div class="insight-item"><span class="insight-ic">⚠️</span>'
                f'<span><b>{dropout_rate:.1f}%</b> of those students dropped out.</span></div>'
                f'<div class="insight-item"><span class="insight-ic">🔴</span>'
                f'<span><b>{high_risk_cnt:,}</b> students have an estimated dropout chance of 70% or more.</span></div>',
                unsafe_allow_html=True,
            )
            st.button("View At-Risk Students →", key="uci_ov_at_risk_btn", use_container_width=True,
                      on_click=UI.request_nav, args=("At-Risk Students",))

    with b2:
        with st.container(border=True):
            c_t1, c_t2 = st.columns([2, 1])
            with c_t1:
                UI.section_title("🏆 Top Performers")
            with c_t2:
                st.markdown('<div class="ref-link-btn">', unsafe_allow_html=True)
                if st.button("View All →", key="uci_top_all"):
                    UI.request_nav("Student Directory")
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

            perf_series = pd.to_numeric(df.get(grade_col, pd.Series(index=df.index, dtype=float)), errors="coerce").fillna(0.0)
            top_idx = perf_series.sort_values(ascending=False).head(3).index.tolist()
            top_rows = []
            for rank_i, r_idx in enumerate(top_idx, start=1):
                stu_num = int(r_idx) + 1
                g_val = float(perf_series.loc[r_idx])
                top_rows.append(
                    f"<tr><td><b>{rank_i}</b></td>"
                    f"<td><span class='stu-cell'><span class='stu-av'>👤</span>Student {stu_num}</span></td>"
                    f"<td><b>{g_val:.2f}</b></td></tr>"
                )
            st.markdown(
                '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
                '<th>#</th><th>Student</th><th>Grade</th></tr></thead><tbody>'
                + "".join(top_rows)
                + "</tbody></table></div>",
                unsafe_allow_html=True,
            )

    with b3:
        with st.container(border=True):
            c_r1, c_r2 = st.columns([2, 1])
            with c_r1:
                UI.section_title("⚠️ Highest-Risk Students")
            with c_r2:
                st.markdown('<div class="ref-link-btn">', unsafe_allow_html=True)
                if st.button("View All →", key="uci_risk_all"):
                    UI.request_nav("At-Risk Students")
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

            t_all = student_table(A, "first_semester")
            top_risk = t_all.sort_values(["Dropout chance (%)", "Student"], ascending=[False, True]).head(3)
            risk_rows = []
            for _, r_row in top_risk.iterrows():
                d_pct = int(r_row["Dropout chance (%)"])
                risk_rows.append(
                    f"<tr><td><span class='stu-cell'><span class='stu-av'>👤</span>Student {int(r_row['Student'])}</span></td>"
                    f"<td>{_dropout_pill(d_pct)}</td>"
                    f"<td>{_risk_badge(d_pct)}</td></tr>"
                )
            st.markdown(
                '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
                '<th>Student</th><th>Dropout chance</th><th>Risk Level</th></tr></thead><tbody>'
                + "".join(risk_rows)
                + "</tbody></table></div>",
                unsafe_allow_html=True,
            )


def page_student_table():
    A = st.session_state.get("analysis")
    UI.page_header("Student Directory", UCI_PAGE_INFO["Student Directory"], A)
    if not _need_uci(A):
        UI.callout("note", "Upload the UCI student dropout file in the sidebar and press Run Analysis.")
        return

    scen = st.radio(
        "Prediction based on",
        list(SCENARIO_LABEL),
        format_func=SCENARIO_LABEL.get,
        horizontal=True,
        key="uci_scen_table",
    )
    t = student_table(A, scen)
    cnt = outcome_counts(A, scen)
    n = len(t)

    UI.kpis([
        ("👥", "Total Students", f"{n:,}", "in uploaded dataset", "#5B41C4"),
        ("✅", "Predicted to Graduate", f"{cnt['Graduate']:,}", f"({cnt['Graduate'] / max(n, 1) * 100:.0f}% of students)", "#1FA463"),
        ("⚠️", "Predicted to Drop Out", f"{cnt['Dropout']:,}", f"({cnt['Dropout'] / max(n, 1) * 100:.0f}% of students)", "#E03E52"),
        ("📘", "Still Enrolled", f"{cnt['Enrolled']:,}", f"({cnt['Enrolled'] / max(n, 1) * 100:.0f}% of students)", "#4C6EF5"),
    ], four_col=True)

    c1, c2, c3 = st.columns([1.8, 1.2, 1.2], gap="medium")
    search_q = c1.text_input("Search student", placeholder="Search student (e.g., 2444)", key="uci_dir_search", label_visibility="collapsed")
    courses = ["All Courses"] + sorted(t["Course"].unique())
    course = c2.selectbox("Course", courses, key="uci_f_course", label_visibility="collapsed")
    outcome_opts = ["All Outcomes"] + OUTCOME_ORDER
    outcome_sel = c3.selectbox("Outcome", outcome_opts, key="uci_f_outcome_single", label_visibility="collapsed")
    outcomes = OUTCOME_ORDER if outcome_sel == "All Outcomes" else [outcome_sel]

    view = filter_table(t, outcomes, course)
    if search_q.strip():
        q_clean = search_q.strip().lower().replace("student", "").strip()
        if q_clean:
            mask = (
                view["Student"].astype(str).str.contains(q_clean, case=False, na=False, regex=False)
                | view["Course"].astype(str).str.contains(q_clean, case=False, na=False, regex=False)
            )
            view = view[mask].reset_index(drop=True)

    if view.empty:
        UI.callout("note", "No students match the selected search and filters.")
        return

    page_df, cur, pages, s, e = _paginate(view, "uci_dir_page", page_size=15)
    rows_html = []
    for _, r in page_df.iterrows():
        sid = int(r["Student"])
        d_pct = int(r["Dropout chance (%)"])
        rows_html.append(
            f"<tr>"
            f"<td>{sid}</td>"
            f"<td><span class='stu-cell'><span class='stu-av'>👤</span>Student {sid}</span></td>"
            f"<td>{UI.esc(r['Course'])}</td>"
            f"<td>{UI.esc(r['Age'])}</td>"
            f"<td>{UI.esc(r['Gender'])}</td>"
            f"<td>{UI.esc(r['1st sem: average grade'])}</td>"
            f"<td>{_outcome_badge(r['Predicted outcome'])}</td>"
            f"<td>{_dropout_pill(d_pct)}</td>"
            f"</tr>"
        )
    st.markdown(
        '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
        '<th>#</th><th>Student</th><th>Course</th><th>Age</th><th>Gender</th>'
        '<th>Avg Grade</th><th>Predicted Outcome</th><th>Dropout Chance</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    _pagination_bar("uci_dir_page", cur, pages, s, e, len(view))

    pick_c1, pick_c2 = st.columns([2.6, 1.0])
    chosen_sid = int(pick_c1.selectbox(
        "Click or select a student to open profile",
        page_df["Student"].astype(int).tolist(),
        format_func=lambda x: f"Student {x} — {page_df.loc[page_df['Student'] == x, 'Course'].iat[0]} ({page_df.loc[page_df['Student'] == x, 'Predicted outcome'].iat[0]})",
        key="uci_dir_pick_student",
        label_visibility="collapsed",
    ))
    with pick_c2:
        if st.button("Open Profile →", key="uci_dir_open_btn", type="primary", use_container_width=True):
            _open_profile(chosen_sid, return_to="Student Directory")


def page_at_risk():
    A = st.session_state.get("analysis")
    UI.page_header("At-Risk Students", UCI_PAGE_INFO["At-Risk Students"], A)
    if not _need_uci(A):
        UI.callout("note", "Upload the UCI student dropout file in the sidebar and press Run Analysis.")
        return

    t = student_table(A, "first_semester")

    f1, f2 = st.columns([2.2, 1.0], gap="large")
    threshold = f1.slider(
        "Dropout chance threshold",
        min_value=50,
        max_value=95,
        value=70,
        step=5,
        format="%d%%",
        key="uci_risk_threshold",
    )
    courses = ["All Courses"] + sorted(t["Course"].unique())
    course = f2.selectbox("Course", courses, key="uci_risk_course")

    view = t[t["Dropout chance (%)"] >= threshold].copy()
    if course != "All Courses":
        view = view[view["Course"] == course]
    view = view.sort_values(["Dropout chance (%)", "Student"], ascending=[False, True]).reset_index(drop=True)

    count = len(view)
    share_all = (count / max(len(t), 1)) * 100.0
    max_risk = int(view["Dropout chance (%)"].max()) if count else 0

    UI.kpis([
        ("⚠️", "At-Risk Students", f"{count:,}", f"≥ {threshold}% dropout chance", "#E03E52"),
        ("◔", "Avg Dropout Chance", f"{share_all:.1f}%", f"Of all students ({count:,} of {len(t):,})", "#5B41C4"),
        ("🔥", "Highest Risk", f"{max_risk}%" if count else "—", "max dropout chance", "#C92A3E"),
        ("🎚️", "Threshold", f"{threshold}%", "current cutoff", "#C4831A"),
    ], four_col=True)

    if view.empty:
        UI.callout("note", f"No students meet the {threshold}% dropout threshold for the selected course.")
        return

    page_df, cur, pages, s, e = _paginate(view, "uci_risk_page", page_size=15)
    rows_html = []
    for _, r in page_df.iterrows():
        sid = int(r["Student"])
        d_pct = int(r["Dropout chance (%)"])
        rows_html.append(
            f"<tr>"
            f"<td>{sid:,}</td>"
            f"<td><span class='stu-cell'><span class='stu-av'>👤</span>Student {sid}</span></td>"
            f"<td>{UI.esc(r['Course'])}</td>"
            f"<td>{_dropout_bar(d_pct)}</td>"
            f"<td>{_risk_badge(d_pct)}</td>"
            f"</tr>"
        )
    st.markdown(
        '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
        '<th>#</th><th>Student</th><th>Course</th><th>Dropout Chance</th><th>Risk Level</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    _pagination_bar("uci_risk_page", cur, pages, s, e, len(view))

    p1, p2 = st.columns([2.6, 1.0])
    chosen_sid = int(p1.selectbox(
        "Select at-risk student",
        page_df["Student"].astype(int).tolist(),
        format_func=lambda x: f"Student {x} — {page_df.loc[page_df['Student'] == x, 'Course'].iat[0]} ({int(page_df.loc[page_df['Student'] == x, 'Dropout chance (%)'].iat[0])}%)",
        key="uci_risk_pick_student",
        label_visibility="collapsed",
    ))
    with p2:
        if st.button("Open Profile →", key="uci_risk_open_btn", type="primary", use_container_width=True):
            _open_profile(chosen_sid, return_to="At-Risk Students")


def page_student_profile():
    A = st.session_state.get("analysis")
    if not _need_uci(A):
        UI.page_header("Student Profile", UCI_PAGE_INFO["Student Profile"], A)
        UI.callout("note", "Upload the UCI student dropout file in the sidebar and press Run Analysis.")
        return

    df, n = A["df"], A["n"]
    cur_pick = st.session_state.get("uci_pick", 1)
    if not isinstance(cur_pick, (int, np.integer)) or not (1 <= int(cur_pick) <= n):
        cur_pick = 1
        st.session_state["uci_pick"] = 1

    courses = df["Course"].map(course_name).tolist()
    back_target = st.session_state.get("uci_profile_back", "Student Directory")
    if back_target not in ("Student Directory", "At-Risk Students", "Class Overview"):
        back_target = "Student Directory"

    h1, h2 = st.columns([3.3, 1.1])
    with h1:
        st.markdown(
            '<div class="ph"><div><div class="ph-title">Student Profile</div>'
            '<div class="ph-sub">One student\'s prediction, graphs and details.</div></div></div>',
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        if st.button("← Back to Directory", key="back_dir_btn", use_container_width=True):
            UI.request_nav(back_target)
            st.rerun()

    sid = int(
        st.selectbox(
            "Select student",
            list(range(1, n + 1)),
            index=int(cur_pick) - 1,
            format_func=lambda s_num: f"Student {s_num} — {courses[s_num - 1]}",
            key="uci_profile_select",
            label_visibility="collapsed",
        )
    )
    st.session_state["uci_pick"] = sid
    i = sid - 1

    R = A["results"]["scenarios"]
    p1 = R["first_semester"]["predictions"].iloc[i]
    actual = str(df["Target"].iat[i]) if "Target" in df.columns and pd.notna(df["Target"].iat[i]) else None

    pred_out = str(p1["Predicted outcome"])
    drop_pct = int(round(float(p1.get("P(Dropout)", 0.0)) * 100.0))

    st.markdown(
        '<div class="profile-grid">'
        f'<div class="p-stat"><div class="p-stat-k">STUDENT</div><div class="p-stat-v">#{sid}</div><div class="p-stat-s">{UI.esc(courses[i])}</div></div>'
        f'<div class="p-stat"><div class="p-stat-k">PREDICTED OUTCOME</div><div class="p-stat-v">{UI.esc(pred_out)}</div><div class="p-stat-s">({drop_pct}% chance)</div></div>'
        f'<div class="p-stat"><div class="p-stat-k">DROPOUT CHANCE</div><div class="p-stat-v">{drop_pct}%</div><div class="p-stat-s">After 1st semester</div></div>'
        f'<div class="p-stat"><div class="p-stat-k">ACTUAL OUTCOME</div><div class="p-stat-v">{UI.esc(actual) if actual else "—"}</div><div class="p-stat-s">{"(From dataset)" if actual else "Not in file"}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            prob_rows = [
                {"Outcome": c_name, "Chance (%)": int(round(float(p1.get(f"P({c_name})", 0.0)) * 100.0))}
                for c_name in OUTCOME_ORDER
            ]
            d_prob = pd.DataFrame(prob_rows)
            fig = px.bar(
                d_prob,
                x="Outcome",
                y="Chance (%)",
                color="Outcome",
                color_discrete_map={"Dropout": "#E03E52", "Enrolled": "#8E96A4", "Graduate": "#1FA463"},
                text=d_prob["Chance (%)"].astype(str) + "%",
            )
            fig.update_layout(yaxis_range=[0, 112], xaxis_title="", yaxis_title="Chance (%)")
            fig.update_traces(textposition="outside", cliponaxis=False)
            UI.plot(UI.style_fig(fig, 250, "Chance of each outcome", legend=False), "uci_prob_chart")

    with right:
        with st.container(border=True):
            pcts = student_percentiles(df, i)
            if pcts:
                d_pct = pd.DataFrame(pcts, columns=["Measure", "Percentile"])
                fig = px.bar(
                    d_pct,
                    x="Percentile",
                    y="Measure",
                    orientation="h",
                    range_x=[0, 108],
                    color_discrete_sequence=["#6D4AD8"],
                    text=d_pct["Percentile"].round(0).astype(int).astype(str) + "%",
                )
                fig.add_vline(x=50, line_dash="dash", line_color=UI.MUTED, annotation_text="Median")
                fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Percentile among all students", yaxis_title="")
                fig.update_traces(textposition="outside", cliponaxis=False)
                UI.plot(UI.style_fig(fig, 250, "Where this student stands", legend=False), "uci_pct_chart")
            else:
                UI.plot(None)

    with st.container(border=True):
        UI.section_title("Student Details")
        det = student_details(df, i)
        kv_cards = "".join(
            f'<div class="kv-item"><span class="kv-label">{UI.esc(r.Detail)}</span>'
            f'<span class="kv-val">{UI.esc(r.Value)}</span></div>'
            for r in det.itertuples()
        )
        st.markdown(f'<div class="detail-kv">{kv_cards}</div>', unsafe_allow_html=True)


ROUTES = {
    "Class Overview": page_class_overview,
    "Student Directory": page_student_table,
    "At-Risk Students": page_at_risk,
    "Student Profile": page_student_profile,
}