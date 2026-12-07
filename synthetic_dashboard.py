"""
EduLens: Dedicated dashboard module for the Synthetic Academic & Behavioral
Dataset (e.g., edulens_synthetic_students.csv: 1,200 records, 24 columns).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import cluster_page
import outcomes_page
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline import (
    RANDOM_STATE,
    SYNTHETIC_ASSESSMENT_COLS,
    SYNTHETIC_ENGAGEMENT_NUM_COLS,
    SYNTHETIC_FEATURE_COLS,
    SYNTHETIC_SUBJECT_COLS,
    evaluate_k_values,
    suggest_k,
    verify_attendance_series,
)

SYNTHETIC_PAGES = [
    "Class Overview",
    "Student Directory",
    "At-Risk Students",
    "Student Profile",
    "Academic & Risk Lab",
    "Advanced Cluster Analysis",
    "Learning Outcomes",
]
SYNTHETIC_DEFAULT_PAGE = "Class Overview"
SYNTHETIC_PAGE_INFO = {
    "Class Overview": "Filter by course, semester, performance category, dropout risk, and attendance range across 12 analytics views.",
    "Student Directory": "Search by Student_ID, filter across academic and risk attributes, sort records, open profiles, and export CSV.",
    "At-Risk Students": "Prioritized student intervention list with concise academic concerns and recommended actions.",
    "Student Profile": "Inspect subject marks, GPA progression, verified attendance, study/support engagement, and export a student CSV.",
    "Academic & Risk Lab": "Explore correlations, attendance & engagement checks, K-Means/PCA diagnostics, and a baseline Logistic Regression model.",
}

UI = SimpleNamespace()


def bind(**helpers):
    UI.__dict__.update(helpers)


def _need_synthetic(A):
    return A is not None and A.get("kind") == "synthetic"


def _fmt_num(val, decimals=1, suffix=""):
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(fval):
        return "—"
    return f"{fval:.{decimals}f}{suffix}"


def _attendance_series(df: pd.DataFrame) -> pd.Series:
    if "Verified_Attendance_Percentage" in df.columns:
        s = pd.to_numeric(df["Verified_Attendance_Percentage"], errors="coerce")
        if s.notna().any():
            return s
    if "Attendance_Percentage" in df.columns:
        s = pd.to_numeric(df["Attendance_Percentage"], errors="coerce")
        if s.notna().any():
            return s
    info = verify_attendance_series(df)
    return info["verified_attendance"]


def _avg_subject_marks(df: pd.DataFrame) -> pd.Series:
    subj_cols = [c for c in SYNTHETIC_SUBJECT_COLS if c in df.columns]
    if subj_cols:
        return df[subj_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    if "primary_score" in df.columns:
        return pd.to_numeric(df["primary_score"], errors="coerce")
    assess_cols = [c for c in SYNTHETIC_ASSESSMENT_COLS if c in df.columns]
    if assess_cols:
        return df[assess_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    return pd.Series(np.nan, index=df.index, dtype=float)


def _clean_cat_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("Unknown", index=df.index, dtype=str)
    s = df[col].astype(str).str.strip()
    s = s.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown", "<NA>": "Unknown"})
    return s


def _profile_buttons(ids, return_to: str, key: str):
    """One real button per student shown in the table above."""
    st.caption("Open a student's profile:")
    for start in range(0, len(ids), 5):
        for col, sid in zip(st.columns(5), ids[start:start + 5]):
            if col.button(f"{sid} →", key=f"{key}_{sid}", use_container_width=True):
                _open_student_profile(sid, return_to=return_to)


def _open_student_profile(student_id: str, return_to: str = "Student Directory"):
    st.session_state["syn_selected_id"] = str(student_id)
    st.session_state.pop("syn_prof_select", None)
    st.session_state["syn_profile_back"] = return_to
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


def _pagination_controls(key: str, cur: int, pages: int, s: int, e: int, total: int):
    if total == 0:
        return
    c1, c2, c3, c4 = st.columns([2.0, 0.9, 1.2, 0.9])
    c1.caption(f"Showing {s + 1}–{e} of {total:,} students")
    with c2:
        if st.button("< Previous", key=f"{key}_prev", disabled=(cur <= 1), use_container_width=True):
            st.session_state[key] = cur - 1
            st.rerun()
    c3.markdown(
        f'<div style="text-align:center;font-weight:700;color:#2A1B63;padding-top:.42rem;font-size:.84rem;">Page {cur} of {pages}</div>',
        unsafe_allow_html=True,
    )
    with c4:
        if st.button("Next >", key=f"{key}_next", disabled=(cur >= pages), use_container_width=True):
            st.session_state[key] = cur + 1
            st.rerun()


def _render_global_filters(df: pd.DataFrame, prefix: str = "syn_ov") -> pd.DataFrame:
    att = _attendance_series(df)
    perf_s = _clean_cat_series(df, "Performance_Category")
    risk_s = _clean_cat_series(df, "Dropout_Risk")
    course_s = _clean_cat_series(df, "Course")
    sem_s = pd.to_numeric(df["Semester"], errors="coerce") if "Semester" in df.columns else pd.Series(dtype=float)

    with st.container(border=True):
        UI.section_title("Global Cohort Filters")
        c1, c2, c3 = st.columns(3, gap="medium")
        courses = sorted(course_s.unique())
        sel_courses = c1.multiselect("Course", courses, default=courses, key=f"{prefix}_course")

        sems = sorted(sem_s.dropna().unique().tolist())
        sel_sems = c2.multiselect(
            "Semester",
            sems,
            default=sems,
            format_func=lambda x: f"Semester {int(x)}" if float(x).is_integer() else f"Semester {x}",
            key=f"{prefix}_sem",
        )

        perf_opts = sorted(perf_s.unique())
        sel_perf = c3.multiselect("Performance Category", perf_opts, default=perf_opts, key=f"{prefix}_perf")

        c4, c5 = st.columns([1.2, 2.0], gap="medium")
        risk_opts = sorted(risk_s.unique())
        sel_risk = c4.multiselect("Dropout Risk", risk_opts, default=risk_opts, key=f"{prefix}_risk")

        min_att = float(np.floor(np.nanmin(att))) if att.notna().any() else 0.0
        max_att = float(np.ceil(np.nanmax(att))) if att.notna().any() else 100.0
        if not np.isfinite(min_att) or not np.isfinite(max_att) or min_att >= max_att:
            min_att, max_att = 0.0, 100.0
        att_range = c5.slider(
            "Attendance Percentage Range (%)",
            min_value=round(min_att, 1),
            max_value=round(max_att, 1),
            value=(round(min_att, 1), round(max_att, 1)),
            step=0.5,
            key=f"{prefix}_att_range",
        )

    mask = pd.Series(True, index=df.index)
    if sel_courses:
        mask &= course_s.isin(sel_courses)
    else:
        mask &= False

    if sems:
        if sel_sems:
            mask &= sem_s.isin(sel_sems)
        else:
            mask &= False

    if perf_opts:
        if sel_perf:
            mask &= perf_s.isin(sel_perf)
        else:
            mask &= False

    if risk_opts:
        if sel_risk:
            mask &= risk_s.isin(sel_risk)
        else:
            mask &= False

    att_ok = att.between(att_range[0], att_range[1], inclusive="both")
    if att_range[0] <= min_att + 1e-6:
        att_ok = att_ok | att.isna()
    mask &= att_ok

    return df.loc[mask].copy()


def _concern_reasons_series(df: pd.DataFrame) -> pd.Series:
    subj_avg = _avg_subject_marks(df)
    att = _attendance_series(df)
    gpa = pd.to_numeric(df["Current_Semester_GPA"], errors="coerce") if "Current_Semester_GPA" in df.columns else pd.Series(np.nan, index=df.index)
    backlogs = pd.to_numeric(df["Previous_Backlogs"], errors="coerce") if "Previous_Backlogs" in df.columns else pd.Series(0, index=df.index)
    comp = pd.to_numeric(df["Assignment_Completion_Percentage"], errors="coerce") if "Assignment_Completion_Percentage" in df.columns else pd.Series(np.nan, index=df.index)
    cluster = df["cluster"] if "cluster" in df.columns else pd.Series("", index=df.index)
    risk = _clean_cat_series(df, "Dropout_Risk")

    reasons_list = []
    for idx in df.index:
        r_items = []
        if str(risk.get(idx, "")).lower() == "high":
            r_items.append("Actual High Dropout Risk")
        if str(cluster.get(idx, "")) == "At-Risk":
            r_items.append("Similar academic pattern group")
        if pd.notna(att.get(idx)) and float(att.get(idx)) < 75.0:
            r_items.append(f"Attendance below 75% ({float(att.get(idx)):.1f}%)")
        if pd.notna(subj_avg.get(idx)) and float(subj_avg.get(idx)) < 50.0:
            r_items.append(f"Avg subject marks below 50 ({float(subj_avg.get(idx)):.1f})")
        if pd.notna(gpa.get(idx)) and float(gpa.get(idx)) < 5.5:
            r_items.append(f"Current GPA below 5.5 ({float(gpa.get(idx)):.2f})")
        if pd.notna(backlogs.get(idx)) and float(backlogs.get(idx)) > 0:
            r_items.append(f"{int(float(backlogs.get(idx)))} previous backlog(s)")
        if pd.notna(comp.get(idx)) and float(comp.get(idx)) < 60.0:
            r_items.append(f"Assignment completion below 60% ({float(comp.get(idx)):.1f}%)")
        reasons_list.append("; ".join(r_items) if r_items else "No immediate concern flag")
    return pd.Series(reasons_list, index=df.index)


# ----------------------------------------------------------------------------
# Page 1: Class Overview (Simplified Snapshot + Expandable Extra Analytics)
# ----------------------------------------------------------------------------
def _reset_class_overview_filters():
    for k in [
        "syn_ov_course_sel",
        "syn_ov_sem_sel",
        "syn_ov_perf_sel",
        "syn_ov_risk_sel",
        "syn_ov_att_range",
    ]:
        if k in st.session_state:
            del st.session_state[k]


def _render_compact_overview_filters(df: pd.DataFrame) -> pd.DataFrame:
    att = _attendance_series(df)
    perf_s = _clean_cat_series(df, "Performance_Category")
    risk_s = _clean_cat_series(df, "Dropout_Risk")
    course_s = _clean_cat_series(df, "Course")
    sem_s = pd.to_numeric(df["Semester"], errors="coerce") if "Semester" in df.columns else pd.Series(dtype=float)

    courses = ["All Courses"] + sorted(course_s.unique())
    sems = sorted(sem_s.dropna().unique().tolist())
    sem_opts = ["All Semesters"] + sems
    perf_opts = ["All Categories"] + sorted(perf_s.unique())
    risk_opts = ["All Risks"] + sorted(risk_s.unique())

    f1, f2, f3, f4, f5 = st.columns([1.25, 1.2, 1.3, 1.15, 0.95], gap="small")
    sel_c = f1.selectbox("Course", courses, key="syn_ov_course_sel", label_visibility="collapsed")
    sel_s = f2.selectbox(
        "Semester",
        sem_opts,
        format_func=lambda x: "All Semesters" if x == "All Semesters" else (f"Semester {int(x)}" if float(x).is_integer() else f"Semester {x}"),
        key="syn_ov_sem_sel",
        label_visibility="collapsed",
    )
    sel_p = f3.selectbox("Category", perf_opts, key="syn_ov_perf_sel", label_visibility="collapsed")
    sel_r = f4.selectbox("Risk", risk_opts, key="syn_ov_risk_sel", label_visibility="collapsed")
    with f5:
        if st.button("↻ Reset Filters", key="syn_ov_reset_btn", use_container_width=True):
            _reset_class_overview_filters()
            st.rerun()

    mask = pd.Series(True, index=df.index)
    if sel_c != "All Courses":
        mask &= course_s == sel_c
    if sel_s != "All Semesters":
        mask &= sem_s == sel_s
    if sel_p != "All Categories":
        mask &= perf_s == sel_p
    if sel_r != "All Risks":
        mask &= risk_s == sel_r

    if "syn_ov_att_range" in st.session_state and att.notna().any():
        lo, hi = st.session_state["syn_ov_att_range"]
        att_ok = att.between(lo, hi, inclusive="both")
        min_a = float(np.floor(np.nanmin(att)))
        if lo <= min_a + 1e-6:
            att_ok = att_ok | att.isna()
        mask &= att_ok

    return df.loc[mask].copy()


def page_class_overview():
    A = st.session_state.get("analysis")
    if not _need_synthetic(A):
        UI.page_header("Class Overview", "A quick snapshot of class performance and academic risk.", A)
        UI.callout("note", "Upload or load the synthetic student dataset (e.g., edulens_synthetic_students.csv) and run analysis.")
        return

    full_df = A["df"]
    src_name = str(A.get("source_name") or A.get("filename") or "synthetic_students.csv")

    h_l, h_r = st.columns([3.4, 1.2])
    with h_l:
        st.markdown(
            '<div class="ph"><div><div class="ph-title">Class Overview</div>'
            '<div class="ph-sub">A quick snapshot of class performance and academic risk.</div></div></div>',
            unsafe_allow_html=True,
        )
    with h_r:
        st.markdown(
            f'<div style="text-align:right;padding-top:.45rem;"><span class="pill pill-purple" '
            f'style="padding:.4rem .8rem;font-size:.8rem;border-radius:10px;">📄 {UI.esc(src_name)}</span></div>',
            unsafe_allow_html=True,
        )

    filtered_df = _render_compact_overview_filters(full_df)
    if filtered_df.empty:
        UI.callout("warn", "No student records match the current filter selection. Click Reset Filters or widen your selection.")
        return

    n_f = len(filtered_df)
    subj_avg = _avg_subject_marks(filtered_df)
    gpa_curr = pd.to_numeric(filtered_df["Current_Semester_GPA"], errors="coerce") if "Current_Semester_GPA" in filtered_df.columns else pd.Series(dtype=float)
    att = _attendance_series(filtered_df)
    reasons_s = _concern_reasons_series(filtered_df)
    attn_n = int((reasons_s != "No immediate concern flag").sum())
    attn_pct = attn_n / max(n_f, 1) * 100.0

    avg_score_val = float(subj_avg.mean()) if subj_avg.notna().any() else np.nan
    avg_gpa_val = float(gpa_curr.mean()) if gpa_curr.notna().any() else np.nan
    avg_att_val = float(att.mean()) if att.notna().any() else np.nan

    st.markdown(
        '<div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.85rem;margin:.2rem 0 1rem 0;">'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="background:#EFEBFD;color:#5B41C4">👥</span><span class="kpi-value">{n_f:,}</span></div><div class="kpi-label" style="margin-top:.35rem;">Total Students</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="background:#E8F8EF;color:#1FA463">📊</span><span class="kpi-value">{_fmt_num(avg_score_val, 1)}</span></div><div class="kpi-label" style="margin-top:.35rem;">Avg Academic Score</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="background:#EFEBFD;color:#6D4AD8">🎓</span><span class="kpi-value">{_fmt_num(avg_gpa_val, 2)}</span></div><div class="kpi-label" style="margin-top:.35rem;">Avg Current GPA</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="background:#EBF2FF;color:#3B6CE7">📅</span><span class="kpi-value">{_fmt_num(avg_att_val, 1, "%")}</span></div><div class="kpi-label" style="margin-top:.35rem;">Avg Attendance</div></div>'
        f'<div class="kpi" style="background:#FFF3F4;border-color:#FBD2D7;"><div class="kpi-top"><span class="kpi-ic" style="background:#FFE1E5;color:#E03E52">⚠️</span><span class="kpi-value" style="color:#C92A3E;">{attn_n:,}</span></div><div class="kpi-label" style="margin-top:.35rem;">Requiring Attention ({attn_pct:.1f}%)</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    perf_s = _clean_cat_series(filtered_df, "Performance_Category")
    perf_counts = perf_s.value_counts()
    p_order = ["Average", "Excellent", "Declining", "Weak", "Improving"]
    p_cols_map = {
        "Average": "#7353E5",
        "Excellent": "#38B764",
        "Declining": "#F4B942",
        "Weak": "#F06478",
        "Improving": "#4EA8DE",
    }
    p_lbls = [k for k in p_order if k in perf_counts.index] + [k for k in perf_counts.index if k not in p_order]
    p_vals = [int(perf_counts.get(k, 0)) for k in p_lbls]
    p_pcts = [v / max(n_f, 1) * 100.0 for v in p_vals]
    p_clrs = [p_cols_map.get(k, "#6D4AD8") for k in p_lbls]

    subj_present = [c for c in SYNTHETIC_SUBJECT_COLS if c in filtered_df.columns]
    s_means_s = filtered_df[subj_present].apply(pd.to_numeric, errors="coerce").mean() if subj_present else pd.Series(dtype=float)

    c1, c2, c3, c4 = st.columns([1.05, 1.15, 1.15, 1.05], gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown('<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">Performance Category Distribution</div>', unsafe_allow_html=True)
            fig1 = go.Figure(go.Pie(
                labels=p_lbls,
                values=p_vals,
                hole=0.62,
                sort=False,
                marker=dict(colors=p_clrs),
                textinfo="none",
                hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
            ))
            fig1.add_annotation(
                text=f"<b>{n_f:,}</b><br><span style='font-size:10px;color:#726C8C'>Students</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=14, color="#19113D"),
            )
            fig1.update_layout(height=155, showlegend=False, margin=dict(t=4, b=4, l=4, r=4), paper_bgcolor="rgba(0,0,0,0)")
            UI.plot(fig1, "syn_ov_perf_donut")

            leg_html = "".join(
                f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:.76rem;padding:.12rem 0;">'
                f'<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{c};margin-right:.38rem;"></span>{UI.esc(lb)}</span>'
                f'<span style="font-weight:650;color:#4E486B;">{pct:.1f}%</span></div>'
                for lb, pct, c in zip(p_lbls, p_pcts, p_clrs)
            )
            st.markdown(leg_html, unsafe_allow_html=True)

    with c2:
        with st.container(border=True):
            st.markdown('<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">Attendance vs. Academic Score</div>', unsafe_allow_html=True)
            sc_df = pd.DataFrame({"Attendance": att, "Score": subj_avg}).dropna()
            if len(sc_df) >= 2:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=sc_df["Attendance"],
                    y=sc_df["Score"],
                    mode="markers",
                    marker=dict(size=4.5, color="#7353E5", opacity=0.65),
                    hovertemplate="Att: %{x:.1f}%<br>Score: %{y:.1f}<extra></extra>",
                ))
                slope, intercept = np.polyfit(sc_df["Attendance"], sc_df["Score"], 1)
                x_line = np.linspace(float(sc_df["Attendance"].min()), float(sc_df["Attendance"].max()), 50)
                fig2.add_trace(go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    line=dict(color="#5B41C4", width=2),
                    hoverinfo="skip",
                ))
                fig2.update_layout(
                    height=242,
                    showlegend=False,
                    margin=dict(t=8, b=34, l=36, r=8),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title=dict(text="Attendance (%)", font=dict(size=10, color="#4E486B")), tickfont=dict(size=9, color="#726C8C"), gridcolor="#F2EFFC"),
                    yaxis=dict(title=dict(text="Avg Subject Marks", font=dict(size=10, color="#4E486B")), tickfont=dict(size=9, color="#726C8C"), gridcolor="#F2EFFC"),
                )
                UI.plot(fig2, "syn_ov_att_score")
            else:
                UI.plot(None)

    with c3:
        with st.container(border=True):
            st.markdown('<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">Subject-wise Average Marks</div>', unsafe_allow_html=True)
            if not s_means_s.empty:
                s_codes = [f"S{i + 1}" for i in range(len(s_means_s))]
                s_vals = [float(v) for v in s_means_s.values]
                fig3 = go.Figure(go.Bar(
                    x=s_codes,
                    y=s_vals,
                    text=[f"{v:.1f}" for v in s_vals],
                    textposition="outside",
                    marker=dict(color="#7353E5", cornerradius=5),
                    hovertemplate="%{x}: %{y:.1f}<extra></extra>",
                ))
                y_top = max(100.0, max(s_vals) + 12.0)
                fig3.update_layout(
                    height=242,
                    showlegend=False,
                    margin=dict(t=18, b=36, l=34, r=8),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(tickfont=dict(size=10, color="#2D264A")),
                    yaxis=dict(range=[0, y_top], title=dict(text="Avg Marks", font=dict(size=10, color="#4E486B")), tickfont=dict(size=9, color="#726C8C"), gridcolor="#F2EFFC"),
                )
                UI.plot(fig3, "syn_ov_subj_bar")
                sub_foot = "".join(
                    f'<div style="text-align:center;font-size:.73rem;color:#4E486B;font-weight:600;">{sc}<br><span style="color:#726C8C;font-weight:500;">{sv:.1f}</span></div>'
                    for sc, sv in zip(s_codes, s_vals)
                )
                st.markdown(f'<div style="display:grid;grid-template-columns:repeat({len(s_codes)},1fr);margin-top:.15rem;">{sub_foot}</div>', unsafe_allow_html=True)
            else:
                UI.plot(None)

    with c4:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.5rem;">💡 Class Insights</div>',
                unsafe_allow_html=True,
            )
            top_cat = p_lbls[0] if p_lbls else "—"
            top_pct = p_pcts[0] if p_pcts else 0.0
            insights = [
                f"{attn_n:,} students need attention ({attn_pct:.1f}% of class).",
                f"Average GPA is {_fmt_num(avg_gpa_val, 2)}.",
                f"Attendance is {_fmt_num(avg_att_val, 1, '%')} (below ideal 75%+ for many students).",
                f"Most students are in {top_cat} ({top_pct:.1f}%) category.",
            ]
            ins_html = "".join(
                f'<div style="display:flex;gap:.45rem;align-items:flex-start;font-size:.79rem;color:#2D264A;line-height:1.38;padding:.28rem 0;">'
                f'<span style="color:#1FA463;font-weight:700;">✓</span><span>{UI.esc(txt)}</span></div>'
                for txt in insights
            )
            st.markdown(ins_html, unsafe_allow_html=True)

    with st.expander("📊 Explore More Analytics", expanded=False):
        min_a_all = float(np.floor(np.nanmin(att))) if att.notna().any() else 0.0
        max_a_all = float(np.ceil(np.nanmax(att))) if att.notna().any() else 100.0
        if not np.isfinite(min_a_all) or not np.isfinite(max_a_all) or min_a_all >= max_a_all:
            min_a_all, max_a_all = 0.0, 100.0
        cur_lo, cur_hi = st.session_state.get("syn_ov_att_range", (round(min_a_all, 1), round(max_a_all, 1)))
        new_lo, new_hi = st.slider(
            "Refine Attendance Filter Range (%)",
            min_value=round(min_a_all, 1),
            max_value=round(max_a_all, 1),
            value=(max(round(min_a_all, 1), float(cur_lo)), min(round(max_a_all, 1), float(cur_hi))),
            step=0.5,
            key="syn_ov_att_range",
        )
        if (round(float(new_lo), 1), round(float(new_hi), 1)) != (round(float(cur_lo), 1), round(float(cur_hi), 1)):
            st.rerun()

        e1, e2 = st.columns(2, gap="medium")
        with e1:
            if "Semester" in filtered_df.columns and not gpa_curr.empty:
                s_df = pd.DataFrame({
                    "Semester": pd.to_numeric(filtered_df["Semester"], errors="coerce"),
                    "Current_GPA": gpa_curr,
                }).dropna()
                s_grp = s_df.groupby("Semester", as_index=False)["Current_GPA"].mean().sort_values("Semester")
                fig_e1 = px.line(s_grp, x="Semester", y="Current_GPA", markers=True)
                fig_e1.update_traces(line_color="#5B41C4", marker=dict(size=7, color="#5B41C4"))
                fig_e1.update_layout(xaxis=dict(tickmode="linear", dtick=1, title="Semester"), yaxis_title="Avg Current GPA")
                UI.plot(UI.style_fig(fig_e1, 220, "Current GPA Across Semesters", legend=False), "syn_ov_exp_gpa")
        with e2:
            risk_vc = _clean_cat_series(filtered_df, "Dropout_Risk").value_counts().reset_index()
            risk_vc.columns = ["Dropout_Risk", "Students"]
            fig_e2 = px.bar(risk_vc, x="Dropout_Risk", y="Students", color="Dropout_Risk",
                            color_discrete_map={"High": "#E03E52", "Medium": "#C4831A", "Low": "#1FA463"})
            fig_e2.update_layout(xaxis_title="Dropout Risk", yaxis_title="Students")
            UI.plot(UI.style_fig(fig_e2, 220, "Dropout Risk Breakdown", legend=False), "syn_ov_exp_risk")


# Page 2: Student Directory
# ----------------------------------------------------------------------------
def _perf_badge_label(score_val: float, cat_val: str) -> tuple[str, str]:
    if np.isfinite(score_val):
        if score_val >= 80.0:
            return "Excellent", "pill-green"
        if score_val < 50.0:
            return "Needs Attention", "pill-red"
        return "Average", "pill-amber"
    low_c = str(cat_val).strip().lower()
    if low_c in ("excellent", "high"):
        return str(cat_val), "pill-green"
    if low_c in ("weak", "declining", "poor"):
        return "Needs Attention", "pill-red"
    return str(cat_val), "pill-amber"


def _risk_badge_cls(risk_val: str) -> str:
    low_r = str(risk_val).strip().lower()
    if low_r == "high":
        return "pill-red"
    if low_r == "medium":
        return "pill-amber"
    return "pill-green"


def _short_course_label(course_name: str) -> str:
    c = str(course_name).strip()
    replacements = {
        "B.Tech Computer Science": "B.Tech CSE",
        "B.Tech Information Technology": "B.Tech IT",
        "B.Tech Electronics & Communication": "B.Tech ECE",
        "B.Tech Mechanical Engineering": "B.Tech ME",
        "B.Sc Data Science": "B.Sc DS",
    }
    return replacements.get(c, c)


def page_student_directory():
    A = st.session_state.get("analysis")
    if not _need_synthetic(A):
        UI.page_header("Student Directory", "Browse, search and manage student records.", A)
        UI.callout("note", "Upload or load the synthetic student dataset and run analysis.")
        return

    df = A["df"].copy()
    id_col = A["id_col"]
    df["_student_id"] = df[id_col].astype(str)
    df["_avg_marks"] = _avg_subject_marks(df)
    df["_att"] = _attendance_series(df)
    df["_course"] = _clean_cat_series(df, "Course")
    df["_perf"] = _clean_cat_series(df, "Performance_Category")
    df["_risk"] = _clean_cat_series(df, "Dropout_Risk")
    df["_gpa"] = pd.to_numeric(df["Current_Semester_GPA"], errors="coerce") if "Current_Semester_GPA" in df.columns else np.nan
    df["_sem"] = pd.to_numeric(df["Semester"], errors="coerce") if "Semester" in df.columns else np.nan
    df["_perf_group"] = df["cluster"].astype(str) if "cluster" in df.columns else "—"

    h_l, h_r = st.columns([3.5, 1.1])
    with h_l:
        st.markdown(
            '<div class="ph"><div><div class="ph-title">Student Directory</div>'
            '<div class="ph-sub">Browse, search and manage student records.</div></div></div>',
            unsafe_allow_html=True,
        )

    n_total = len(df)
    exc_pct = float((df["_avg_marks"] >= 80.0).mean() * 100.0) if df["_avg_marks"].notna().any() else 0.0
    avg_pct = float(((df["_avg_marks"] >= 50.0) & (df["_avg_marks"] < 80.0)).mean() * 100.0) if df["_avg_marks"].notna().any() else 0.0
    needs_pct = float((df["_avg_marks"] < 50.0).mean() * 100.0) if df["_avg_marks"].notna().any() else 0.0

    st.markdown(
        '<div class="kpi-row-4">'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#5B41C4">👥</span><span class="kpi-label">Total Students</span></div><div class="kpi-value">{n_total:,}</div><div class="kpi-sub">Total Students</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#1FA463">🏅</span><span class="kpi-label">Excellent (≥ 80)</span></div><div class="kpi-value">{exc_pct:.1f}%</div><div class="kpi-sub">Excellent (≥ 80)</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#C4831A">📊</span><span class="kpi-label">Average (50 – 79)</span></div><div class="kpi-value">{avg_pct:.1f}%</div><div class="kpi-sub">Average (50 – 79)</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#E03E52">⚠️</span><span class="kpi-label">Needs Attention (&lt; 50)</span></div><div class="kpi-value">{needs_pct:.1f}%</div><div class="kpi-sub">Needs Attention (&lt; 50)</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([1.6, 1.15, 1.2, 1.1], gap="small")
    search_q = f1.text_input("Search", placeholder="Search by Student ID or Course...", key="syn_dir_search_q", label_visibility="collapsed")
    sel_c = f2.selectbox("Course", ["All Courses"] + sorted(df["_course"].unique()), key="syn_dir_course", label_visibility="collapsed")
    sem_vals = sorted(df["_sem"].dropna().unique().tolist())
    sel_s = f3.selectbox(
        "Semester",
        ["All Semesters"] + sem_vals,
        format_func=lambda x: "All Semesters" if x == "All Semesters" else (f"Semester {int(x)}" if float(x).is_integer() else f"Semester {x}"),
        key="syn_dir_sem",
        label_visibility="collapsed",
    )
    sel_r = f4.selectbox("Risk", ["All Risks"] + sorted(df["_risk"].unique()), key="syn_dir_risk", label_visibility="collapsed")

    view = df.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        view = view[
            view["_student_id"].str.lower().str.contains(q, na=False, regex=False)
            | view["_course"].str.lower().str.contains(q, na=False, regex=False)
        ]
    if sel_c != "All Courses":
        view = view[view["_course"] == sel_c]
    if sel_s != "All Semesters":
        view = view[view["_sem"] == sel_s]
    if sel_r != "All Risks":
        view = view[view["_risk"] == sel_r]
    view = view.sort_values("_student_id", ascending=True, na_position="last").reset_index(drop=True)

    with h_r:
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        export_cols = [c for c in [
            id_col, "Course", "Semester", "Performance_Category", "Dropout_Risk",
            "Current_Semester_GPA", "Attendance_Percentage", "Previous_Backlogs", "cluster",
        ] if c in view.columns]
        exp_df = view[export_cols].copy()
        exp_df.insert(1, "Academic_Score", view["_avg_marks"].round(1))
        st.download_button(
            "⬇ Export CSV",
            data=exp_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="edulens_student_directory.csv",
            mime="text/csv",
            key="syn_dir_export_top",
            use_container_width=True,
        )

    if view.empty:
        UI.callout("note", "No students match the current search or filter criteria.")
        return

    # Action bar for opening a student profile cleanly
    act_c1, act_c2 = st.columns([3.4, 1.1], gap="small")
    all_ids = view["_student_id"].tolist()
    picked_id = act_c1.selectbox(
        "Select Student",
        all_ids,
        format_func=lambda sid: f"Inspect Profile: {sid}",
        key="syn_dir_profile_pick",
        label_visibility="collapsed",
    )
    with act_c2:
        if st.button("View Profile →", key="syn_dir_view_prof_btn", type="primary", use_container_width=True):
            _open_student_profile(picked_id, return_to="Student Directory")

    left_col, right_col = st.columns([1.05, 2.35], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size:1rem;font-weight:750;color:#19113D;margin-bottom:.35rem;">'
                'Performance Group <span title="Students with similar academic patterns" style="color:#726C8C;cursor:help;">ⓘ</span></div>',
                unsafe_allow_html=True,
            )
            n_v = max(len(view), 1)
            high_p_n = int((view["_perf_group"] == "High-Performing").sum())
            mid_p_n = int(((view["_avg_marks"] >= 50.0) & (view["_avg_marks"] < 80.0)).sum())
            low_p_n = int((view["_avg_marks"] < 50.0).sum())
            # Keep donut slices balanced across filtered cohort
            g_labels = ["High-Performing", "Average", "At-Risk"]
            g_vals = [high_p_n, mid_p_n, low_p_n]
            g_pcts = [v / n_v * 100.0 for v in g_vals]
            g_colors = ["#6D4AD8", "#F4B942", "#F06478"]

            fig_pg = go.Figure(go.Pie(
                labels=g_labels,
                values=g_vals,
                hole=0.64,
                sort=False,
                marker=dict(colors=g_colors),
                textinfo="none",
                hovertemplate="%{label}: %{value:,} students (%{percent})<extra></extra>",
            ))
            fig_pg.add_annotation(
                text=f"<b>{len(view):,}</b><br><span style='font-size:10px;color:#726C8C'>Students</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=15, color="#19113D"),
            )
            fig_pg.update_layout(
                height=195,
                showlegend=False,
                margin=dict(t=6, b=6, l=6, r=6),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            UI.plot(fig_pg, "syn_dir_perf_donut")

            leg_html = "".join(
                f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:.8rem;padding:.22rem 0;">'
                f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{c};margin-right:.45rem;"></span>'
                f'<span style="color:#2D264A;font-weight:550;">{UI.esc(lb)}</span></span>'
                f'<span style="color:#4E486B;font-weight:650;">{p:.1f}%</span></div>'
                for lb, p, c in zip(g_labels, g_pcts, g_colors)
            )
            st.markdown(f'<div style="margin-top:.2rem;">{leg_html}</div>', unsafe_allow_html=True)

    with right_col:
        page_df, cur, pages, s, e = _paginate(view, "syn_dir_page_10", page_size=10)
        rows_html = []
        for i in range(len(page_df)):
            sid = str(page_df["_student_id"].iloc[i])
            crs = _short_course_label(page_df["_course"].iloc[i])
            sem_v = page_df["_sem"].iloc[i]
            sem_s = "—" if pd.isna(sem_v) else (str(int(sem_v)) if float(sem_v).is_integer() else f"{sem_v:.1f}")
            sc_v = float(page_df["_avg_marks"].iloc[i]) if pd.notna(page_df["_avg_marks"].iloc[i]) else np.nan
            gpa_v = float(page_df["_gpa"].iloc[i]) if pd.notna(page_df["_gpa"].iloc[i]) else np.nan
            att_v = float(page_df["_att"].iloc[i]) if pd.notna(page_df["_att"].iloc[i]) else np.nan
            p_lbl, p_cls = _perf_badge_label(sc_v, page_df["_perf"].iloc[i])
            r_lbl = str(page_df["_risk"].iloc[i])
            r_cls = _risk_badge_cls(r_lbl)

            rows_html.append(
                f"<tr>"
                f"<td><b>{UI.esc(sid)}</b></td>"
                f"<td>{UI.esc(crs)}</td>"
                f"<td>{UI.esc(sem_s)}</td>"
                f"<td>{_fmt_num(sc_v, 1)}</td>"
                f"<td>{_fmt_num(gpa_v, 2)}</td>"
                f"<td>{_fmt_num(att_v, 1, '%')}</td>"
                f'<td><span class="pill {p_cls}">{UI.esc(p_lbl)}</span></td>'
                f'<td><span class="pill {r_cls}">{UI.esc(r_lbl)}</span></td>'
                f"</tr>"
            )

        st.markdown(
            '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
            '<th>Student ID</th><th>Course</th><th>Sem</th><th>Score</th>'
            '<th>GPA</th><th>Attendance</th><th>Performance Group</th><th>Risk</th>'
            f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        _profile_buttons(page_df["_student_id"].astype(str).tolist(), "Student Directory", "syn_dir_open")
        _pagination_controls("syn_dir_page_10", cur, pages, s, e, len(view))


# ----------------------------------------------------------------------------
# Page 3: At-Risk Students (Consolidated Intervention View)
# ----------------------------------------------------------------------------
def _compact_concern_and_action(
    att_val: float,
    marks_val: float,
    gpa_val: float,
    backlogs_val: float,
    comp_val: float,
    risk_val: str,
    group_val: str,
):
    low_att = np.isfinite(att_val) and att_val < 75.0
    low_gpa = np.isfinite(gpa_val) and gpa_val < 5.5
    low_marks = np.isfinite(marks_val) and marks_val < 50.0
    has_backlogs = np.isfinite(backlogs_val) and backlogs_val > 0
    low_comp = np.isfinite(comp_val) and comp_val < 60.0
    high_risk = str(risk_val).strip().lower() == "high"
    med_risk = str(risk_val).strip().lower() == "medium"
    similar_at_risk = str(group_val).strip() == "At-Risk"

    if low_att and (low_gpa or low_marks):
        return "Low attendance & low marks", "Attendance counselling & tutoring"
    if low_att:
        return "Low attendance (<75%)", "Attendance follow-up"
    if has_backlogs:
        return "Prior backlogs", "Backlog clearance plan"
    if low_gpa or low_marks:
        return "Low GPA / marks", "Academic support & mentoring"
    if low_comp:
        return "Low assignment completion", "Assignment tracking"
    if high_risk or med_risk:
        return f"{str(risk_val).title()} dropout risk label", "Faculty check-in"
    if similar_at_risk:
        return "Similar academic pattern group", "Faculty mentoring check-in"
    return None, None


def page_at_risk():
    A = st.session_state.get("analysis")
    if not _need_synthetic(A):
        UI.page_header("At-Risk Students", "Students who need academic attention and recommended actions.", A)
        UI.callout("note", "Upload or load the synthetic student dataset and run analysis.")
        return

    df = A["df"].copy()
    id_col = A["id_col"]
    marks_s = _avg_subject_marks(df)
    att_s = _attendance_series(df)
    gpa_s = pd.to_numeric(df["Current_Semester_GPA"], errors="coerce") if "Current_Semester_GPA" in df.columns else pd.Series(np.nan, index=df.index)
    back_s = pd.to_numeric(df["Previous_Backlogs"], errors="coerce") if "Previous_Backlogs" in df.columns else pd.Series(0.0, index=df.index)
    comp_s = pd.to_numeric(df["Assignment_Completion_Percentage"], errors="coerce") if "Assignment_Completion_Percentage" in df.columns else pd.Series(np.nan, index=df.index)
    course_s = _clean_cat_series(df, "Course")
    sem_s = pd.to_numeric(df["Semester"], errors="coerce") if "Semester" in df.columns else pd.Series(np.nan, index=df.index)
    risk_s = _clean_cat_series(df, "Dropout_Risk")
    group_s = df["cluster"].astype(str) if "cluster" in df.columns else pd.Series("—", index=df.index)

    records = []
    for i in range(len(df)):
        att_v = float(att_s.iloc[i]) if pd.notna(att_s.iloc[i]) else np.nan
        marks_v = float(marks_s.iloc[i]) if pd.notna(marks_s.iloc[i]) else np.nan
        gpa_v = float(gpa_s.iloc[i]) if pd.notna(gpa_s.iloc[i]) else np.nan
        back_v = float(back_s.iloc[i]) if pd.notna(back_s.iloc[i]) else 0.0
        comp_v = float(comp_s.iloc[i]) if pd.notna(comp_s.iloc[i]) else np.nan
        risk_v = str(risk_s.iloc[i])
        grp_v = str(group_s.iloc[i])

        concern, action = _compact_concern_and_action(att_v, marks_v, gpa_v, back_v, comp_v, risk_v, grp_v)
        if concern is None:
            continue

        is_high = (
            risk_v.lower() == "high"
            or (np.isfinite(att_v) and att_v < 75.0 and np.isfinite(gpa_v) and gpa_v < 5.5)
            or back_v >= 2
        )
        priority = "High" if is_high else "Moderate"
        records.append({
            "Student_ID": str(df[id_col].iloc[i]),
            "Course": course_s.iloc[i],
            "Semester": int(sem_s.iloc[i]) if pd.notna(sem_s.iloc[i]) and float(sem_s.iloc[i]).is_integer() else sem_s.iloc[i],
            "Score": round(marks_v, 1) if np.isfinite(marks_v) else np.nan,
            "GPA": round(gpa_v, 2) if np.isfinite(gpa_v) else np.nan,
            "Attendance": round(att_v, 1) if np.isfinite(att_v) else np.nan,
            "Performance_Group": grp_v,
            "Dropout_Risk": risk_v,
            "Main_Concern": concern,
            "Suggested_Action": action,
            "Priority": priority,
            "_prio_ord": 0 if priority == "High" else 1,
            "_low_att": bool(np.isfinite(att_v) and att_v < 75.0),
            "_low_acad": bool((np.isfinite(gpa_v) and gpa_v < 5.5) or (np.isfinite(marks_v) and marks_v < 50.0)),
        })

    interv = pd.DataFrame(records)
    total_n = max(len(df), 1)
    attn_cnt = len(interv)
    high_cnt = int((interv["Priority"] == "High").sum()) if attn_cnt else 0
    low_att_cnt = int(interv["_low_att"].sum()) if attn_cnt else 0
    low_acad_cnt = int(interv["_low_acad"].sum()) if attn_cnt else 0

    h_l, h_r = st.columns([3.5, 1.1])
    with h_l:
        st.markdown(
            '<div class="ph"><div><div class="ph-title">At-Risk Students</div>'
            '<div class="ph-sub">Students who need academic attention and recommended actions.</div></div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="kpi-row-4">'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#E03E52">👥</span><span class="kpi-label">Requiring Attention</span></div><div class="kpi-value">{attn_cnt:,}</div><div class="kpi-sub">({attn_cnt / total_n * 100:.1f}%)</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#F06478">🔥</span><span class="kpi-label">High Priority</span></div><div class="kpi-value">{high_cnt:,}</div><div class="kpi-sub">({high_cnt / total_n * 100:.1f}%)</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#6D4AD8">📅</span><span class="kpi-label">Low Attendance</span></div><div class="kpi-value">{low_att_cnt:,}</div><div class="kpi-sub">(&lt; 75%)</div></div>'
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-ic" style="color:#4C6EF5">📖</span><span class="kpi-label">Academic Concern</span></div><div class="kpi-value">{low_acad_cnt:,}</div><div class="kpi-sub">(Low GPA or Marks)</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if interv.empty:
        with h_r:
            st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
            st.download_button("⬇ Export CSV", data=b"", file_name="edulens_at_risk_students.csv", disabled=True, key="syn_rk_exp_empty", use_container_width=True)
        UI.callout("ok", "No students currently require intervention.")
        return

    interv = interv.sort_values(["_prio_ord", "GPA", "Attendance", "Student_ID"], ascending=[True, True, True, True], na_position="last").reset_index(drop=True)

    # 3 Risk Analysis Panels matching reference
    a1, a2, a3 = st.columns([1.05, 1.25, 1.3], gap="medium")

    with a1:
        with st.container(border=True):
            st.markdown('<div style="font-size:.98rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">Dropout Risk Distribution</div>', unsafe_allow_html=True)
            r_vc = risk_s.value_counts()
            r_order = ["High", "Medium", "Low"]
            r_cols_map = {"High": "#F06478", "Medium": "#F4B942", "Low": "#47C18E"}
            r_lbls = [k for k in r_order if k in r_vc.index] + [k for k in r_vc.index if k not in r_order]
            r_vals = [int(r_vc.get(k, 0)) for k in r_lbls]
            r_pcts = [v / total_n * 100.0 for v in r_vals]
            r_clrs = [r_cols_map.get(k, "#6D4AD8") for k in r_lbls]

            fig_rd = go.Figure(go.Pie(
                labels=r_lbls,
                values=r_vals,
                hole=0.64,
                sort=False,
                marker=dict(colors=r_clrs),
                textinfo="none",
                hovertemplate="%{label}: %{value:,} students (%{percent})<extra></extra>",
            ))
            fig_rd.add_annotation(
                text=f"<b>{len(df):,}</b><br><span style='font-size:10px;color:#726C8C'>Students</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=15, color="#19113D"),
            )
            fig_rd.update_layout(height=165, showlegend=False, margin=dict(t=4, b=4, l=4, r=4), paper_bgcolor="rgba(0,0,0,0)")
            UI.plot(fig_rd, "syn_rk_donut")

            r_leg = "".join(
                f'<div style="display:flex;justify-content:space-between;font-size:.78rem;padding:.15rem 0;">'
                f'<span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{c};margin-right:.4rem;"></span>{UI.esc(lb)}</span>'
                f'<span style="font-weight:650;color:#4E486B;">{p:.1f}%</span></div>'
                for lb, p, c in zip(r_lbls, r_pcts, r_clrs)
            )
            st.markdown(r_leg, unsafe_allow_html=True)

    with a2:
        with st.container(border=True):
            st.markdown('<div style="font-size:.98rem;font-weight:750;color:#19113D;margin-bottom:.35rem;">Main Academic Concern</div>', unsafe_allow_html=True)
            c_items = [
                ("📅", "Attendance", float((att_s < 75.0).mean() * 100.0)),
                ("📉", "Low GPA", float((gpa_s < 5.5).mean() * 100.0)),
                ("📖", "Subject Marks", float((marks_s < 50.0).mean() * 100.0)),
                ("📚", "Backlogs", float((back_s > 0).mean() * 100.0)),
                ("📝", "Assignments", float((comp_s < 60.0).mean() * 100.0)),
            ]
            max_share = max([x[2] for x in c_items] + [1.0])
            bars_html = []
            for ic_e, nm_e, sh_v in c_items:
                w_pct = min(100.0, max(6.0, sh_v / max_share * 100.0))
                bars_html.append(
                    f'<div style="display:grid;grid-template-columns:1.15fr 1.35fr .45fr;align-items:center;gap:.45rem;font-size:.78rem;padding:.24rem 0;">'
                    f'<span style="color:#2D264A;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{ic_e} {UI.esc(nm_e)}</span>'
                    f'<span style="height:8px;border-radius:999px;background:#EFEBFD;overflow:hidden;display:block;">'
                    f'<span style="height:100%;width:{w_pct:.1f}%;border-radius:999px;background:linear-gradient(90deg,#7B5CFA,#A992FF);display:block;"></span></span>'
                    f'<span style="text-align:right;font-weight:650;color:#4E486B;">{sh_v:.1f}%</span>'
                    f'</div>'
                )
            st.markdown("".join(bars_html), unsafe_allow_html=True)

    with a3:
        with st.container(border=True):
            st.markdown('<div style="font-size:.98rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">Course-wise Attention</div>', unsafe_allow_html=True)
            cw = interv["Course"].value_counts().reset_index()
            cw.columns = ["Course", "Count"]
            cw["Short"] = cw["Course"].map(_short_course_label)
            fig_cw = go.Figure(go.Bar(
                x=cw["Short"],
                y=cw["Count"],
                text=cw["Count"],
                textposition="outside",
                marker=dict(color="#8A6CF5", cornerradius=6),
                hovertemplate="%{x}: %{y} students<extra></extra>",
            ))
            fig_cw.update_layout(
                height=192,
                showlegend=False,
                margin=dict(t=22, b=28, l=30, r=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(tickfont=dict(size=10, color="#4E486B"), linecolor="#ECE8FA"),
                yaxis=dict(tickfont=dict(size=10, color="#726C8C"), gridcolor="#F2EFFC"),
            )
            UI.plot(fig_cw, "syn_rk_course_bar")

    # Filter & search row matching reference
    f1, f2, f3, f4 = st.columns([1.0, 1.1, 1.05, 1.35], gap="small")
    sel_prio = f1.selectbox("Priority", ["All Priorities", "High", "Moderate"], key="syn_rk_prio", label_visibility="collapsed")
    courses = ["All Courses"] + sorted(interv["Course"].dropna().astype(str).unique())
    sel_course = f2.selectbox("Course", courses, key="syn_rk_course", label_visibility="collapsed")
    sems = sorted(pd.to_numeric(interv["Semester"], errors="coerce").dropna().unique().tolist())
    sel_sem = f3.selectbox(
        "Semester",
        ["All Semesters"] + sems,
        format_func=lambda x: "All Semesters" if x == "All Semesters" else f"All Semesters ({int(x)})" if False else f"Sem {int(x)}",
        key="syn_rk_sem",
        label_visibility="collapsed",
    )
    q_sid = f4.text_input("Search Student ID", placeholder="Search by Student ID...", key="syn_rk_search_sid", label_visibility="collapsed")

    filtered = interv.copy()
    if sel_prio != "All Priorities":
        filtered = filtered[filtered["Priority"] == sel_prio]
    if sel_course != "All Courses":
        filtered = filtered[filtered["Course"] == sel_course]
    if sel_sem != "All Semesters":
        filtered = filtered[pd.to_numeric(filtered["Semester"], errors="coerce") == sel_sem]
    if q_sid.strip():
        s_q = q_sid.strip().lower()
        filtered = filtered[filtered["Student_ID"].str.lower().str.contains(s_q, na=False, regex=False)]
    filtered = filtered.reset_index(drop=True)

    export_cols = [
        "Student_ID", "Course", "Semester", "Score", "GPA", "Attendance",
        "Performance_Group", "Dropout_Risk", "Main_Concern", "Suggested_Action", "Priority",
    ]
    with h_r:
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "⬇ Export CSV",
            data=filtered[export_cols].to_csv(index=False).encode("utf-8-sig"),
            file_name="edulens_at_risk_students.csv",
            mime="text/csv",
            key="syn_rk_export_top",
            use_container_width=True,
        )

    if filtered.empty:
        UI.callout("note", "No students match the selected filters.")
        return

    page_df, cur, pages, s, e = _paginate(filtered, "syn_rk_page_10", page_size=10)
    rows_html = []
    for i in range(len(page_df)):
        sid = str(page_df["Student_ID"].iloc[i])
        sc_v = float(page_df["Score"].iloc[i]) if pd.notna(page_df["Score"].iloc[i]) else np.nan
        gpa_v = float(page_df["GPA"].iloc[i]) if pd.notna(page_df["GPA"].iloc[i]) else np.nan
        att_v = float(page_df["Attendance"].iloc[i]) if pd.notna(page_df["Attendance"].iloc[i]) else np.nan
        mc = str(page_df["Main_Concern"].iloc[i])
        sa = str(page_df["Suggested_Action"].iloc[i])
        pr = str(page_df["Priority"].iloc[i])
        pr_cls = "pill-red" if pr == "High" else "pill-amber"

        rows_html.append(
            f"<tr>"
            f"<td><b>{UI.esc(sid)}</b></td>"
            f"<td>{_fmt_num(sc_v, 1)}</td>"
            f"<td>{_fmt_num(gpa_v, 2)}</td>"
            f"<td>{_fmt_num(att_v, 1, '%')}</td>"
            f"<td>{UI.esc(mc)}</td>"
            f"<td>{UI.esc(sa)}</td>"
            f'<td><span class="pill {pr_cls}">{UI.esc(pr)}</span></td>'
            f"</tr>"
        )

    st.markdown(
        '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
        '<th>Student ID</th><th>Score</th><th>GPA</th><th>Attendance</th>'
        '<th>Main Concern</th><th>Suggested Action</th><th>Priority</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    _profile_buttons(page_df["Student_ID"].astype(str).tolist(), "At-Risk Students", "syn_rk_open")
    _pagination_controls("syn_rk_page_10", cur, pages, s, e, len(filtered))

    p_l, p_r = st.columns([2.8, 1.1], gap="small")
    pick_sid = p_l.selectbox(
        "Open Student Profile",
        page_df["Student_ID"].tolist(),
        format_func=lambda sid: f"{sid} — {page_df.loc[page_df['Student_ID'] == sid, 'Main_Concern'].iat[0]}",
        key="syn_rk_pick_student",
        label_visibility="collapsed",
    )
    with p_r:
        if st.button("View Profile →", key="syn_rk_view_profile_btn", type="primary", use_container_width=True):
            _open_student_profile(pick_sid, return_to="At-Risk Students")


# ----------------------------------------------------------------------------
# Page 4: Student Profile
# ----------------------------------------------------------------------------
def page_student_profile():
    A = st.session_state.get("analysis")
    if not _need_synthetic(A):
        UI.page_header("Student Profile", "Detailed academic performance, engagement, and insights.", A)
        UI.callout("note", "Upload or load the synthetic student dataset and run analysis.")
        return

    df = A["df"]
    orig = A.get("orig", df)
    id_col = A["id_col"]
    ids = df[id_col].astype(str).tolist()
    courses_s = _clean_cat_series(df, "Course")

    selected_id = str(st.session_state.get("syn_selected_id", ids[0]))
    if selected_id not in ids:
        selected_id = ids[0]
        st.session_state["syn_selected_id"] = selected_id

    back_to = st.session_state.get("syn_profile_back", "Student Directory")
    if back_to not in SYNTHETIC_PAGES:
        back_to = "Student Directory"

    h1, h2 = st.columns([3.4, 1.0])
    with h1:
        st.markdown(
            '<div class="ph"><div><div class="ph-title">Student Profile</div>'
            '<div class="ph-sub">Detailed academic performance, engagement, and insights.</div></div></div>',
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        if st.button("← Back", key="syn_prof_back_btn", use_container_width=True):
            UI.request_nav(back_to)
            st.rerun()

    chosen_id = st.selectbox(
        "Select Student",
        ids,
        index=ids.index(selected_id),
        format_func=lambda sid: f"{sid} — {courses_s.iloc[ids.index(sid)]}",
        key="syn_prof_select",
        label_visibility="collapsed",
    )
    st.session_state["syn_selected_id"] = chosen_id
    pos = ids.index(chosen_id)
    row = df.iloc[pos]
    orig_row = orig.iloc[pos] if pos < len(orig) else row

    subj_vals = {}
    for c in SYNTHETIC_SUBJECT_COLS:
        if c in df.columns:
            subj_vals[c] = float(pd.to_numeric(row[c], errors="coerce"))

    att_info = verify_attendance_series(pd.DataFrame([orig_row]))
    verified_att = float(att_info["verified_attendance"].iat[0]) if pd.notna(att_info["verified_attendance"].iat[0]) else np.nan
    computed_att = float(att_info["computed_attendance"].iat[0]) if pd.notna(att_info["computed_attendance"].iat[0]) else np.nan
    attended_cls = pd.to_numeric(orig_row.get("Classes_Attended", np.nan), errors="coerce")
    total_cls = pd.to_numeric(orig_row.get("Total_Classes", np.nan), errors="coerce")

    prev_gpa = float(pd.to_numeric(row.get("Previous_Semester_GPA", np.nan), errors="coerce"))
    curr_gpa = float(pd.to_numeric(row.get("Current_Semester_GPA", np.nan), errors="coerce"))
    assign_comp = float(pd.to_numeric(row.get("Assignment_Completion_Percentage", np.nan), errors="coerce"))
    mean_subj = float(np.nanmean(list(subj_vals.values()))) if subj_vals else np.nan

    cls_score = float(_avg_subject_marks(df).mean()) if _avg_subject_marks(df).notna().any() else np.nan
    cls_gpa = float(pd.to_numeric(df["Current_Semester_GPA"], errors="coerce").mean()) if "Current_Semester_GPA" in df.columns else np.nan
    cls_att = float(_attendance_series(df).mean()) if _attendance_series(df).notna().any() else np.nan
    cls_assign = float(pd.to_numeric(df["Assignment_Completion_Percentage"], errors="coerce").mean()) if "Assignment_Completion_Percentage" in df.columns else np.nan

    perf_cat = _clean_cat_series(df, "Performance_Category").iat[pos]
    drop_risk = _clean_cat_series(df, "Dropout_Risk").iat[pos]
    course_val = courses_s.iat[pos]
    sem_raw = pd.to_numeric(row.get("Semester", np.nan), errors="coerce")
    sem_txt = str(int(sem_raw)) if pd.notna(sem_raw) and float(sem_raw).is_integer() else _fmt_num(sem_raw, 1)

    def _delta_badge(val: float, cls_val: float, dec: int = 1, suf: str = "") -> str:
        if not (np.isfinite(val) and np.isfinite(cls_val)):
            return f"Class Avg: {_fmt_num(cls_val, dec, suf)}"
        if val >= cls_val:
            return f'<span style="color:#1FA463;font-weight:600;">↑ Class Avg: {_fmt_num(cls_val, dec, suf)}</span>'
        return f'<span style="color:#E03E52;font-weight:600;">↓ Class Avg: {_fmt_num(cls_val, dec, suf)}</span>'

    p_pill = "pill-red" if perf_cat.lower() in ("weak", "declining") else ("pill-green" if perf_cat.lower() in ("excellent",) else "pill-amber")
    r_pill = "pill-red" if drop_risk.lower() == "high" else ("pill-amber" if drop_risk.lower() == "medium" else "pill-green")

    with st.container(border=True):
        s_c1, s_c2, s_c3, s_c4, s_c5, s_c6 = st.columns([1.45, 0.95, 0.9, 1.05, 1.15, 1.15], gap="small")
        s_c1.markdown(
            f'<div style="display:flex;align-items:center;gap:.55rem;">'
            f'<span style="width:36px;height:36px;border-radius:50%;background:#EFEBFD;color:#5B41C4;display:inline-flex;align-items:center;justify-content:center;font-weight:700;">👤</span>'
            f'<div><div style="font-size:1rem;font-weight:800;color:#19113D;">{UI.esc(chosen_id)}</div>'
            f'<div style="font-size:.76rem;color:#726C8C;">Course: {UI.esc(course_val)} | Semester: {UI.esc(sem_txt)}</div></div></div>',
            unsafe_allow_html=True,
        )
        s_c2.markdown(f'<div style="font-size:.72rem;color:#726C8C;">Academic Score</div><div style="font-size:1.15rem;font-weight:800;color:#19113D;">{_fmt_num(mean_subj, 1)}</div><div style="font-size:.7rem;">{_delta_badge(mean_subj, cls_score, 1)}</div>', unsafe_allow_html=True)
        s_c3.markdown(f'<div style="font-size:.72rem;color:#726C8C;">Current GPA</div><div style="font-size:1.15rem;font-weight:800;color:#19113D;">{_fmt_num(curr_gpa, 2)}</div><div style="font-size:.7rem;">{_delta_badge(curr_gpa, cls_gpa, 2)}</div>', unsafe_allow_html=True)
        s_c4.markdown(f'<div style="font-size:.72rem;color:#726C8C;">Attendance</div><div style="font-size:1.15rem;font-weight:800;color:#19113D;">{_fmt_num(verified_att, 2, "%")}</div><div style="font-size:.7rem;">{_delta_badge(verified_att, cls_att, 1, "%")}</div>', unsafe_allow_html=True)
        s_c5.markdown(f'<div style="font-size:.72rem;color:#726C8C;">Assignment Completion</div><div style="font-size:1.15rem;font-weight:800;color:#19113D;">{_fmt_num(assign_comp, 2, "%")}</div><div style="font-size:.7rem;">{_delta_badge(assign_comp, cls_assign, 1, "%")}</div>', unsafe_allow_html=True)
        s_c6.markdown(
            f'<div style="display:flex;flex-direction:column;gap:.3rem;align-items:flex-start;">'
            f'<span class="pill {p_pill}">Performance: {UI.esc(perf_cat)}</span>'
            f'<span class="pill {r_pill}">Dropout Risk: {UI.esc(drop_risk)}</span></div>',
            unsafe_allow_html=True,
        )

    tab_ov, tab_ac, tab_en, tab_in = st.tabs(["Overview", "Academics", "Engagement", "Insights"])

    with tab_ov:
        ov1, ov2, ov3 = st.columns([1.15, 1.25, 1.2], gap="medium")
        with ov1:
            with st.container(border=True):
                st.markdown('<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">Subject-wise Marks</div>', unsafe_allow_html=True)
                if subj_vals:
                    s_codes = [f"S{i + 1}" for i in range(len(subj_vals))]
                    s_scores = list(subj_vals.values())
                    fig_s = go.Figure(go.Bar(
                        x=s_codes,
                        y=s_scores,
                        text=[f"{v:.0f}" for v in s_scores],
                        textposition="outside",
                        marker=dict(color="#7353E5", cornerradius=5),
                    ))
                    fig_s.update_layout(
                        height=205,
                        showlegend=False,
                        margin=dict(t=16, b=28, l=32, r=8),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(range=[0, 105], title=dict(text="Marks", font=dict(size=10, color="#4E486B")), tickfont=dict(size=9, color="#726C8C"), gridcolor="#F2EFFC"),
                        xaxis=dict(tickfont=dict(size=10, color="#2D264A")),
                    )
                    UI.plot(fig_s, "syn_prof_ov_subj")
                else:
                    UI.plot(None)

        with ov2:
            with st.container(border=True):
                st.markdown('<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.25rem;">GPA Progression</div>', unsafe_allow_html=True)
                sem_num = int(sem_raw) if pd.notna(sem_raw) and float(sem_raw).is_integer() else 1
                prev_lbl = f"Sem {max(1, sem_num - 1)}" if sem_num > 1 else "Previous"
                curr_lbl = f"Sem {sem_num}"
                g_pts = []
                if np.isfinite(prev_gpa):
                    g_pts.append((prev_lbl, prev_gpa))
                if np.isfinite(curr_gpa):
                    g_pts.append((curr_lbl, curr_gpa))
                if g_pts:
                    fig_g = go.Figure(go.Scatter(
                        x=[p[0] for p in g_pts],
                        y=[p[1] for p in g_pts],
                        mode="lines+markers+text",
                        text=[f"{p[1]:.2f}" for p in g_pts],
                        textposition="top center",
                        line=dict(color="#7353E5", width=2.5),
                        marker=dict(size=8, color="#7353E5"),
                    ))
                    y_min = max(0.0, min(p[1] for p in g_pts) - 1.0)
                    y_max = min(10.0, max(p[1] for p in g_pts) + 1.2)
                    fig_g.update_layout(
                        height=205,
                        showlegend=False,
                        margin=dict(t=16, b=28, l=34, r=12),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(range=[y_min, y_max], title=dict(text="GPA", font=dict(size=10, color="#4E486B")), tickfont=dict(size=9, color="#726C8C"), gridcolor="#F2EFFC"),
                        xaxis=dict(tickfont=dict(size=10, color="#2D264A")),
                    )
                    UI.plot(fig_g, "syn_prof_ov_gpa")
                else:
                    UI.plot(None)

        with ov3:
            with st.container(border=True):
                st.markdown('<div style="font-size:.96rem;font-weight:750;color:#19113D;margin-bottom:.4rem;">💡 Key Insights</div>', unsafe_allow_html=True)
                att_line = (
                    f"Attendance is {_fmt_num(verified_att, 2, '%')} (below class avg of {_fmt_num(cls_att, 1, '%')})."
                    if np.isfinite(verified_att) and np.isfinite(cls_att) and verified_att < cls_att
                    else f"Attendance is {_fmt_num(verified_att, 2, '%')} (at or above class avg of {_fmt_num(cls_att, 1, '%')})."
                )
                perf_line = f"Academic performance is {perf_cat} (score: {_fmt_num(mean_subj, 1)})."
                gpa_line = (
                    f"Current GPA ({_fmt_num(curr_gpa, 2)}) is below class avg ({_fmt_num(cls_gpa, 2)})."
                    if np.isfinite(curr_gpa) and np.isfinite(cls_gpa) and curr_gpa < cls_gpa
                    else f"Current GPA ({_fmt_num(curr_gpa, 2)}) vs class avg ({_fmt_num(cls_gpa, 2)})."
                )
                weak_subs = [f"S{idx + 1} ({val:.0f})" for idx, (_, val) in enumerate(subj_vals.items()) if np.isfinite(val) and val < 55.0]
                focus_txt = f"low-scoring subjects ({', '.join(weak_subs)})" if weak_subs else "consistent subject scores"
                rec_line = f"Recommended: Improve attendance, complete assignments on time, and focus on {focus_txt}."

                for b_txt in [att_line, perf_line, gpa_line, rec_line]:
                    st.markdown(
                        f'<div style="display:flex;gap:.45rem;align-items:flex-start;font-size:.78rem;color:#2D264A;line-height:1.38;padding:.24rem 0;">'
                        f'<span style="color:#1FA463;font-weight:700;">✓</span><span>{UI.esc(b_txt)}</span></div>',
                        unsafe_allow_html=True,
                    )

    with tab_ac:
        with st.container(border=True):
            UI.section_title("Subject Marks & Assessment Breakdown")
            if subj_vals:
                s_df = pd.DataFrame({"Subject": list(subj_vals.keys()), "Marks": list(subj_vals.values())})
                fig_ac = px.bar(s_df, x="Subject", y="Marks", color_discrete_sequence=["#5B41C4"])
                fig_ac.update_layout(yaxis_range=[0, 105], xaxis_title="", yaxis_title="Marks")
                UI.plot(UI.style_fig(fig_ac, 230, legend=False), "syn_prof_ac_bar")
            detail_pairs = [
                ("Previous Semester GPA", _fmt_num(prev_gpa, 2)),
                ("Current Semester GPA", _fmt_num(curr_gpa, 2)),
                ("Previous Backlogs", _fmt_num(row.get("Previous_Backlogs", np.nan), 0)),
                ("Assignment Completion", _fmt_num(assign_comp, 1, "%")),
            ]
            st.markdown(
                '<div class="detail-kv">'
                + "".join(f'<div class="kv-item"><span class="kv-label">{UI.esc(k)}</span><span class="kv-val">{UI.esc(v)}</span></div>' for k, v in detail_pairs)
                + "</div>",
                unsafe_allow_html=True,
            )

    with tab_en:
        with st.container(border=True):
            UI.section_title("Attendance Verification & Study Engagement")
            st.caption(
                f"Attendance Check: Classes_Attended ({_fmt_num(attended_cls, 0)}) / Total_Classes ({_fmt_num(total_cls, 0)}) "
                f"× 100 = {_fmt_num(computed_att, 2, '%')} | Verified Attendance = {_fmt_num(verified_att, 2, '%')}."
            )
            eng_pairs = [
                ("Study Hours / Day", _fmt_num(row.get("Study_Hours_Per_Day", np.nan), 1)),
                ("Extra Class Attended", "Yes" if float(pd.to_numeric(row.get("Extra_Class_Attended", 0), errors="coerce") or 0) >= 0.5 else "No"),
                ("Academic Support", "Yes" if float(pd.to_numeric(row.get("Academic_Support", 0), errors="coerce") or 0) >= 0.5 else "No"),
                ("Performance Group", str(row.get("cluster", "—"))),
            ]
            st.markdown(
                '<div class="detail-kv">'
                + "".join(f'<div class="kv-item"><span class="kv-label">{UI.esc(k)}</span><span class="kv-val">{UI.esc(v)}</span></div>' for k, v in eng_pairs)
                + "</div>",
                unsafe_allow_html=True,
            )

    with tab_in:
        with st.container(border=True):
            UI.section_title("Suggested Improvement Areas & Record Export")
            reasons_all = _concern_reasons_series(df)
            st.caption(f"Flags & Notes: {reasons_all.iat[pos]}")
            prof_export = pd.DataFrame([orig_row.drop(labels=[c for c in ["_reason_cols", "_n_reasons"] if c in orig_row.index], errors="ignore")])
            st.download_button(
                "Download Student Profile CSV",
                data=prof_export.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"student_profile_{chosen_id}.csv",
                mime="text/csv",
                key="syn_prof_dl",
            )


# Page 5: Academic & Risk Lab
# ----------------------------------------------------------------------------
def page_lab():
    A = st.session_state.get("analysis")
    UI.page_header("Academic & Risk Lab", SYNTHETIC_PAGE_INFO["Academic & Risk Lab"], A)
    if not _need_synthetic(A):
        UI.callout("note", "Upload or load the synthetic student dataset and run analysis.")
        return

    df = A["df"]
    X_scaled = A["X_scaled"]

    with st.container(border=True):
        UI.section_title("Correlation Heatmap (Academic & Engagement Features)")
        num_cols = [c for c in SYNTHETIC_SUBJECT_COLS + SYNTHETIC_ASSESSMENT_COLS + SYNTHETIC_ENGAGEMENT_NUM_COLS if c in df.columns]
        if len(num_cols) >= 2:
            corr = df[num_cols].apply(pd.to_numeric, errors="coerce").corr()
            fig_h = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="Purples", zmin=-1, zmax=1)
            UI.plot(UI.style_fig(fig_h, 380, legend=False), "syn_lab_corr")
            st.download_button(
                "Download Correlation Matrix CSV",
                data=corr.to_csv(index=True).encode("utf-8-sig"),
                file_name="synthetic_correlation_matrix.csv",
                mime="text/csv",
                key="syn_lab_corr_dl",
            )
        else:
            UI.plot(None)

    with st.container(border=True):
        UI.section_title("Attendance & Engagement Verification")
        att_info = A.get("attendance_audit") or verify_attendance_series(A.get("orig", df))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows Audited", f"{att_info.get('n_rows', len(df)):,}")
        c2.metric("Discrepancies (>0.5%)", f"{att_info.get('n_discrepancies', 0):,}")
        c3.metric("Filled From Counts", f"{att_info.get('filled_from_counts', 0):,}")
        c4.metric("Invalid Class Counts", f"{att_info.get('invalid_class_counts', 0):,}")
        st.caption("Excluded from clustering inputs: Student_ID, Dropout_Risk, Performance_Category, Course, Semester, Total_Classes, Classes_Attended.")

    with st.container(border=True):
        UI.section_title("K-Means Evaluation Across K (2–6) & PCA")
        k_tbl = evaluate_k_values(X_scaled, range(2, 7))
        if not k_tbl.empty:
            sug = suggest_k(k_tbl)
            st.caption(f"Suggested K: {sug['suggested_k']} ({sug['agreement']}) — {sug['note']}")
            UI.show_df(k_tbl.round(4), height=UI.fit_h(len(k_tbl), cap=260))
            fig_k = px.line(k_tbl, x="K", y="Silhouette", markers=True)
            fig_k.update_traces(line_color="#5B41C4", marker=dict(size=7, color="#5B41C4"))
            UI.plot(UI.style_fig(fig_k, 230, "Silhouette Score by K", legend=False), "syn_lab_sil")
            st.download_button(
                "Download K-Means Metrics CSV",
                data=k_tbl.to_csv(index=False).encode("utf-8-sig"),
                file_name="synthetic_kmeans_evaluation.csv",
                mime="text/csv",
                key="syn_lab_k_dl",
            )
        else:
            UI.plot(None)

    with st.container(border=True):
        UI.section_title("Baseline Logistic Regression Classifier (Dropout_Risk)")
        orig = A.get("orig", df).copy()
        if "Dropout_Risk" in orig.columns:
            y_raw = orig["Dropout_Risk"].astype(str).str.strip()
            valid_y = y_raw.notna() & (~y_raw.str.lower().isin(["", "nan", "none"]))
            target_s = y_raw[valid_y]
            if target_s.nunique() >= 2 and target_s.value_counts().min() >= 5:
                forbidden = {
                    "Student_ID", "Student ID", "Roll Number",
                    "Dropout_Risk", "Performance_Category",
                    "cluster", "kmeans_label", "risk_level", "Grade",
                }
                num_feats = [c for c in SYNTHETIC_FEATURE_COLS if c in orig.columns and c not in forbidden]
                cat_feats = [c for c in ["Course", "Semester"] if c in orig.columns and c not in forbidden]
                X_base = orig.loc[valid_y, num_feats + cat_feats].copy()
                for nc in num_feats:
                    X_base[nc] = pd.to_numeric(X_base[nc], errors="coerce")
                for cc in cat_feats:
                    X_base[cc] = X_base[cc].astype(str)

                X_tr, X_te, y_tr, y_te = train_test_split(
                    X_base, target_s, test_size=0.20, stratify=target_s, random_state=RANDOM_STATE
                )
                pre = ColumnTransformer([
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_feats),
                    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_feats),
                ])
                clf = Pipeline([
                    ("prep", pre),
                    ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                ])
                clf.fit(X_tr, y_tr)
                preds = clf.predict(X_te)
                acc = accuracy_score(y_te, preds)
                mf1 = f1_score(y_te, preds, average="macro", zero_division=0)
                st.caption(
                    f"Hold-out Accuracy: {acc:.3f} | Macro F1: {mf1:.3f} "
                    f"(Excludes Student_ID, Dropout_Risk, Performance_Category; stratified 80/20 split)."
                )
                labels_order = sorted(target_s.unique())
                cm = confusion_matrix(y_te, preds, labels=labels_order)
                cm_df = pd.DataFrame(cm, index=[f"Actual {l}" for l in labels_order], columns=[f"Pred {l}" for l in labels_order])
                UI.show_df(cm_df, height=UI.fit_h(len(cm_df), cap=220))
            else:
                UI.callout("note", "Not enough class samples in Dropout_Risk to train a stratified baseline classifier.")
        else:
            UI.callout("note", "Dropout_Risk column not present in dataset.")


ROUTES = {
    "Class Overview": page_class_overview,
    "Student Directory": page_student_directory,
    "At-Risk Students": page_at_risk,
    "Student Profile": page_student_profile,
    "Academic & Risk Lab": page_lab,
    "Advanced Cluster Analysis": lambda: cluster_page.render(st.session_state["analysis"], UI.page_header, UI.plot, UI.style_fig, UI.show_df),
    "Learning Outcomes": lambda: outcomes_page.render(st.session_state["analysis"], UI.page_header, UI.plot, UI.style_fig),
}