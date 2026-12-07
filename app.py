"""
EduLens - Student Performance & Dropout Analytics Dashboard (Streamlit frontend).

Supports synthetic academic/behavioral datasets (synthetic_dashboard.py),
UCI student dropout/success datasets (uci_dashboard.py / outcome_model.py),
and MTech / xAPI datasets via pipeline.py.
"""

import hashlib
import hmac
import html
import io
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pandas.io.formats.style import Styler

from pipeline import (
    MTECH_FEATURE_COLS,
    N_CLUSTERS,
    SYNTHETIC_BINARY_MAP,
    SYNTHETIC_FEATURE_COLS,
    XAPI_BINARY_MAP,
    XAPI_FEATURE_COLS,
    XAPI_NUMERIC_COLS,
    add_derived_grade,
    clean_columns,
    detect_dataset_type,
    map_binary_series,
    preprocess,
    run_kmeans,
    tier_names,
)
import synthetic_dashboard as S
import oulad_dashboard as O
import uci_dashboard as U
from edulens_theme import THEME_CSS
import edulens_ui as UI
import outcomes_page
import cluster_page

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
PRODUCT_NAME = "EduLens"
PRODUCT_TAG = "Student Performance & Dropout Analytics"

NAVY, NAVY2, NAVY_D, MUTED = "#23364D", "#33415C", "#18283B", "#6B7280"
SAGE, SAGE_D, AMBER, TERRA = "#1FA463", "#146C43", "#C4831A", "#E03E52"
LINE = "#E9E5F7"

TIERS = tier_names(N_CLUSTERS)
TIER_COLORS = {"High-Performing": SAGE, "Moderate": AMBER, "At-Risk": TERRA}
GRADES = ["O", "A", "B", "F"]
GRADE_COLORS = {"O": NAVY, "A": SAGE, "B": AMBER, "F": TERRA, "Unknown": "#A8A29A"}
HEAT = [[0, "#F7F6F0"], [0.5, "#B9C7B9"], [1, "#23364D"]]

MIN_RECORDS = 4
RECOMMENDED_RECORDS = 30
RECORD_RULE = (
    f"Minimum {MIN_RECORDS} student records (K-Means with K = {N_CLUSTERS} needs more than "
    f"{N_CLUSTERS}); {RECOMMENDED_RECORDS} or more recommended for stable groups."
)

PAGE_NAMES = ["Class Overview", "Student Directory", "At-Risk Students", "Student Profile"]
DEFAULT_PAGE = "Class Overview"

FACULTY_EXTRA_PAGES = ["Advanced Cluster Analysis", "Learning Outcomes"]

ROLES = {
    "Admin": {
        "pages": ["Class Overview", "Student Directory", "At-Risk Students", "Student Profile",
                  "Academic & Risk Lab"] + FACULTY_EXTRA_PAGES,
        "exports": {"results", "intervention", "summary", "lab"},
        "blurb": "Full access across all views and CSV exports.",
    },
    "Faculty": {
        "pages": ["Class Overview", "Student Directory", "At-Risk Students", "Student Profile",
                  "Academic & Risk Lab"] + FACULTY_EXTRA_PAGES,
        "exports": {"results", "intervention", "summary", "lab"},
        "blurb": "Access to cohort analytics, student profiles, risk lists, cluster analysis and lab diagnostics.",
    },
    "Student": {
        "pages": ["My Profile"],
        "exports": set(),
        "blurb": "Your own academic profile only (linked to your student ID).",
    },
    "Faculty Member": {
        "pages": PAGE_NAMES + FACULTY_EXTRA_PAGES,
        "exports": {"results", "intervention", "summary"},
        "blurb": "All pages; may download student results, intervention list and class summary.",
    },
    "Course Coordinator": {
        "pages": PAGE_NAMES + FACULTY_EXTRA_PAGES,
        "exports": {"intervention", "summary"},
        "blurb": "All pages; may download the intervention list and class summary only.",
    },
}

DISPLAY = {
    "10th Score(%)": "10th score (%)",
    "12th Score(%)": "12th score (%)",
    "CGPA(%)": "CGPA (%)",
    "AVG": "AVG (quiz average)",
    "QUIZ Attempt": "Quiz attempts",
    "Attendance": "Attendance",
    "Aim/Objective": "Aim/Objective",
    "Prior Knowledge of subject": "Prior knowledge",
    "Resource Visited": "Resources visited",
    "No. of Replies Posted": "Forum replies posted",
    "No. of views on forum": "Forum views",
    "raisedhands": "Raised hands",
    "VisITedResources": "Resources visited",
    "AnnouncementsView": "Announcements viewed",
    "Discussion": "Discussion posts",
    "StudentAbsenceDays": "Absence over 7 days (1 = yes)",
    "ParentAnsweringSurvey": "Parent answered survey (1 = yes)",
    "ParentschoolSatisfaction": "Parent satisfied (1 = yes)",
}

SCHEMAS = {
    "uci": {"name": "UCI student dropout & academic success"},
    "synthetic": {
        "name": "Synthetic academic & behavioral dataset",
        "features": SYNTHETIC_FEATURE_COLS,
        "numeric": SYNTHETIC_FEATURE_COLS,
        "key": ["Attendance_Percentage", "Current_Semester_GPA"],
        "table": ["Student_ID", "Course", "Semester", "Current_Semester_GPA", "Attendance_Percentage", "Dropout_Risk"],
        "low_concern": ["Attendance_Percentage", "Current_Semester_GPA", "Assignment_Completion_Percentage"],
        "high_concern": ["Previous_Backlogs"],
    },
    "mtech": {
        "name": "Academic records (MTech)",
        "features": MTECH_FEATURE_COLS,
        "numeric": MTECH_FEATURE_COLS,
        "key": ["Attendance", "QUIZ Attempt"],
        "table": ["Attendance", "QUIZ Attempt", "CGPA(%)", "Resource Visited", "No. of views on forum"],
        "low_concern": [
            "Attendance",
            "QUIZ Attempt",
            "CGPA(%)",
            "Resource Visited",
            "No. of views on forum",
            "No. of Replies Posted",
        ],
        "high_concern": [],
    },
    "xapi": {
        "name": "Classroom engagement (xAPI)",
        "features": XAPI_FEATURE_COLS,
        "numeric": XAPI_NUMERIC_COLS,
        "key": ["raisedhands", "VisITedResources"],
        "table": ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion", "StudentAbsenceDays"],
        "low_concern": ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"],
        "high_concern": ["StudentAbsenceDays"],
    },
}


# ----------------------------------------------------------------------------
# Styling (Purple & Lavender Reference UI)
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{
 --purple:#5B41C4;--purple-mid:#46329B;--purple-dark:#2A1B63;--purple-light:#EEEAFE;
 --bg:#F6F5FC;--card:#FFFFFF;--line:#E9E5F7;--text:#1E183D;--muted:#726C8C;
 --green:#1FA463;--green-bg:#DCF5E8;--green-fg:#146C43;
 --red:#E03E52;--red-bg:#FFE2E6;--red-fg:#A61B2B;
 --amber:#C4831A;--amber-bg:#FFF1D0;--amber-fg:#7C5208;
}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--bg);}
.stApp,.stApp p,.stApp label,.stApp input,.stApp textarea,.stApp button,.stApp li,.stApp td,.stApp th{
 font-family:Inter,"Segoe UI",Arial,sans-serif;color:var(--text);}
.stApp{line-height:1.5;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important;}
header[data-testid="stHeader"]{background:transparent;height:1.4rem;}
.main .block-container,[data-testid="stMainBlockContainer"]{max-width:1460px;padding:1.1rem 1.8rem 2.1rem;}
[data-testid="stVerticalBlock"]{gap:.72rem;}
[data-testid="stMarkdownContainer"]{margin-bottom:0!important;}
[data-testid="stMarkdownContainer"]>*:last-child{margin-bottom:0!important;}
.stApp label p,[data-testid="stWidgetLabel"] p{font-size:.82rem;font-weight:700;color:#271D4E;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{font-size:.78rem;color:var(--muted)!important;opacity:1!important;}

/* Top page header */
.ph{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:.5rem 1rem;margin:.05rem 0 .45rem;}
.ph-title{font-size:1.95rem;font-weight:800;color:#19113D;line-height:1.15;letter-spacing:-.03em;}
.ph-sub{font-size:.9rem;color:#5D5878;margin-top:.2rem;}
.ph-file-pill{
 display:inline-flex;align-items:center;gap:.45rem;
 font-size:.82rem;font-weight:650;color:#2A1B63;
 background:#FFFFFF;border:1px solid var(--line);border-radius:11px;
 padding:.45rem .85rem;box-shadow:0 4px 12px rgba(70,50,155,.05);
}

/* Sidebar */
[data-testid="stSidebar"]{
 background:linear-gradient(180deg,#26175D 0%,#3B268E 52%,#563CC2 100%)!important;
 border-right:0;min-width:252px!important;max-width:252px!important;
}
[data-testid="stSidebar"] *{color:#F7F5FF;}
[data-testid="stSidebarUserContent"]{padding:.95rem .85rem 1.15rem!important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.46rem;}
.brand2{text-align:center;padding:.15rem .15rem .8rem;border-bottom:1px solid rgba(255,255,255,.16);margin-bottom:.2rem;}
.brand2-ic{font-size:2.05rem;line-height:1.1;}
.brand2-n{font-size:1.65rem;font-weight:800;color:#fff;letter-spacing:-.02em;margin-top:.08rem;}
.brand2-t{font-size:.76rem;color:#E2DCFF;line-height:1.35;margin-top:.2rem;}
.side-nav-label{font-size:.72rem;font-weight:700;letter-spacing:.04em;color:#E2DCFF;margin:.2rem 0 .05rem;}
.side-sep{height:1px;background:rgba(255,255,255,.16);margin:.38rem 0 .18rem;}

[data-testid="stSidebar"] .stButton>button{
 width:100%;min-height:2.42rem;border-radius:10px;border:1px solid transparent;
 background:transparent;color:#EFEBFF;font-weight:600;text-align:left;padding:.45rem .72rem;
 box-shadow:none;white-space:nowrap;
}
[data-testid="stSidebar"] .stButton>button:hover{
 background:rgba(255,255,255,.12);border-color:rgba(255,255,255,.16);color:#fff;
}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{
 background:#7655E3;border-color:rgba(255,255,255,.22);color:#fff;
}
[data-testid="stSidebar"] .stButton>button[kind="primary"] p{color:#fff;font-weight:700;}
[data-testid="stSidebar"] .stButton>button p{color:inherit;font-size:.86rem;white-space:nowrap;}

/* Sidebar file uploader */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
 background:#FFFFFF!important;border:1.5px dashed #C3B5F6!important;border-radius:12px!important;
 padding:.62rem .65rem!important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div{color:#2A1B63!important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{
 background:#5B41C4!important;color:#FFFFFF!important;border:1px solid #5B41C4!important;
 border-radius:8px!important;font-weight:700!important;padding:.3rem .75rem!important;
 opacity:1!important;visibility:visible!important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover{
 background:#2A1B63!important;border-color:#2A1B63!important;color:#FFFFFF!important;
}
.file-chip{
 background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.22);
 border-radius:10px;padding:.42rem .6rem;
}
.file-chip-name{font-size:.78rem;font-weight:700;color:#fff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.file-chip-meta{font-size:.7rem;color:#E2DCFF;}
.st-key-remove_file_btn button{
 min-height:2.3rem!important;padding:.35rem .55rem!important;text-align:center!important;
 background:rgba(255,255,255,.15)!important;border:1px solid rgba(255,255,255,.28)!important;
 color:#fff!important;font-size:.76rem!important;
}
.st-key-remove_file_btn button p{font-size:.76rem!important;color:#fff!important;}

.status{font-size:.75rem;line-height:1.4;border-radius:10px;padding:.5rem .65rem;
 border:1px solid rgba(255,255,255,.18);background:rgba(255,255,255,.1);color:#fff;overflow-wrap:anywhere;}
.status.ok{background:rgba(31,164,99,.22);border-color:rgba(130,235,180,.38);color:#E8FFF3;}
.status.warn{background:rgba(217,155,54,.22);border-color:rgba(255,220,145,.38);color:#FFF5DC;}
.status.err{background:rgba(217,56,78,.24);border-color:rgba(255,170,185,.4);color:#FFE8EC;}

/* KPI cards matching reference */
.kpi-row-4{display:grid;grid-template-columns:repeat(4,1fr);gap:.85rem;}
@media(max-width:1050px){.kpi-row-4{grid-template-columns:repeat(2,1fr);}}
@media(max-width:600px){.kpi-row-4{grid-template-columns:1fr;}}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:.85rem;}
.kpi{
 background:var(--card);border:1px solid var(--line);border-radius:15px;
 padding:.85rem 1rem;box-shadow:0 4px 16px rgba(70,50,155,.045);
}
.kpi-top{display:flex;align-items:center;gap:.45rem;}
.kpi-ic{font-size:.92rem;line-height:1;}
.kpi-label{font-size:.78rem;font-weight:650;color:#4D476A;line-height:1.25;}
.kpi-value{font-size:1.55rem;font-weight:800;color:#19113D;line-height:1.15;margin-top:.32rem;overflow-wrap:anywhere;}
.kpi-sub{font-size:.74rem;color:var(--muted);margin-top:.18rem;line-height:1.32;}

/* Insights & callouts */
.insight-item{display:flex;align-items:flex-start;gap:.55rem;padding:.4rem 0;font-size:.83rem;line-height:1.45;color:#2E284D;}
.insight-ic{font-size:.9rem;line-height:1.35;flex:0 0 auto;}

.callout{border-radius:12px;padding:.72rem .95rem;font-size:.85rem;line-height:1.5;border:1px solid;}
.callout.info,.callout.ok{background:var(--green-bg);border-color:#BEE9D2;color:var(--green-fg);}
.callout.warn{background:var(--amber-bg);border-color:#F2D8A2;color:var(--amber-fg);}
.callout.err{background:var(--red-bg);border-color:#F5C2CA;color:var(--red-fg);}
.callout.note{background:var(--purple-light);border-color:#D8CFFB;color:#473882;}

.section-title{color:#19113D;font-size:1.05rem;font-weight:750;margin:.12rem 0 0;line-height:1.35;}
.empty{color:var(--muted);text-align:center;padding:1.4rem .9rem;font-size:.88rem;background:var(--card);border:1px solid var(--line);border-radius:14px;}

/* Styled HTML tables & badges matching reference */
.ui-table-wrap{
 background:#FFFFFF;border:1px solid var(--line);border-radius:14px;
 overflow-x:auto;box-shadow:0 4px 14px rgba(70,50,155,.04);
}
table.ui-tbl{width:100%;border-collapse:collapse;font-size:.82rem;}
table.ui-tbl th{
 text-align:left;padding:.58rem .75rem;font-size:.74rem;font-weight:700;
 color:#6B6585;border-bottom:1px solid var(--line);background:#FAF9FF;white-space:nowrap;
}
table.ui-tbl td{
 padding:.55rem .75rem;border-bottom:1px solid #F1EFF9;color:#211A42;
 vertical-align:middle;white-space:nowrap;
}
table.ui-tbl tr:last-child td{border-bottom:0;}
table.ui-tbl tr:hover td{background:#F8F6FF;}
.stu-cell{display:inline-flex;align-items:center;gap:.45rem;font-weight:650;color:#1F1842;}
.stu-av{
 width:22px;height:22px;border-radius:50%;background:#EEEAFE;color:#5B41C4;
 display:inline-flex;align-items:center;justify-content:center;font-size:.72rem;font-weight:700;flex:0 0 auto;
}
.pill{display:inline-block;padding:.18rem .6rem;border-radius:999px;font-size:.72rem;font-weight:700;line-height:1.25;}
.pill-red{background:var(--red-bg);color:var(--red-fg);}
.pill-green{background:var(--green-bg);color:var(--green-fg);}
.pill-amber{background:var(--amber-bg);color:var(--amber-fg);}
.pill-muted{background:#F0EEF8;color:#5B5578;}
.prob-pill{
 display:inline-block;padding:.18rem .55rem;border-radius:8px;font-size:.74rem;font-weight:750;
 background:#FFE6EA;color:#C92A3E;min-width:44px;text-align:center;
}
.prob-pill-low{background:#EFECFF;color:#4B36B8;}
.prob-bar-wrap{display:inline-flex;align-items:center;gap:.5rem;min-width:125px;}
.prob-bar-track{width:76px;height:7px;border-radius:999px;background:#EDEAF8;overflow:hidden;display:inline-block;}
.prob-bar-fill{height:100%;border-radius:999px;background:#5B41C4;}
.prob-bar-fill.high{background:#E03E52;}

/* Profile summary & detail cards */
.profile-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:.85rem;}
@media(max-width:1050px){.profile-grid{grid-template-columns:repeat(2,1fr);}}
@media(max-width:600px){.profile-grid{grid-template-columns:1fr;}}
.p-stat{background:#fff;border:1px solid var(--line);border-radius:15px;padding:.85rem 1rem;box-shadow:0 4px 16px rgba(70,50,155,.045);}
.p-stat-k{font-size:.7rem;font-weight:750;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);}
.p-stat-v{font-size:1.35rem;font-weight:800;color:#19113D;margin-top:.22rem;line-height:1.2;overflow-wrap:anywhere;}
.p-stat-s{font-size:.78rem;color:#5F5A7A;margin-top:.2rem;}
.detail-kv{display:grid;grid-template-columns:repeat(2,1fr);gap:.65rem .9rem;margin-top:.45rem;}
@media(max-width:750px){.detail-kv{grid-template-columns:1fr;}}
.kv-item{
 display:flex;justify-content:space-between;align-items:center;gap:.75rem;
 padding:.62rem .85rem;border-radius:11px;background:#FAF9FF;border:1px solid #ECE8FA;
}
.kv-label{font-size:.82rem;color:#656082;font-weight:600;}
.kv-val{font-size:.86rem;color:#19113D;font-weight:750;text-align:right;}

.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{
 border-radius:10px;font-weight:650;border:1px solid var(--line);
}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"],[data-testid="stFormSubmitButton"]>button[kind="primary"]{
 background:var(--purple);border-color:var(--purple);color:#fff;
}
.stButton>button[kind="primary"]:hover{background:var(--purple-dark);border-color:var(--purple-dark);color:#fff;}
.stFormSubmitButton>button[kind="primaryFormSubmit"],.stFormSubmitButton>button[kind="primary"]{
 background:var(--purple)!important;border:1px solid var(--purple)!important;color:#fff!important;font-weight:700;}
.stFormSubmitButton>button[kind="primaryFormSubmit"]:hover,.stFormSubmitButton>button[kind="primary"]:hover{
 background:var(--purple-dark)!important;border-color:var(--purple-dark)!important;color:#fff!important;}
.stFormSubmitButton>button[kind="primaryFormSubmit"] p,.stFormSubmitButton>button[kind="primary"] p{color:#fff!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn button,
section[data-testid="stSidebar"] .st-key-run_analysis_btn button{
 background:transparent!important;border:1.5px dashed rgba(255,255,255,.75)!important;color:#fff!important;font-weight:700;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn button:hover,
section[data-testid="stSidebar"] .st-key-run_analysis_btn button:hover{background:rgba(255,255,255,.16)!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn button p,
section[data-testid="stSidebar"] .st-key-run_analysis_btn button p{color:#fff!important;}
.stTextInput input,.stNumberInput input{background:#FFFFFF!important;color:#1B1340!important;
 -webkit-text-fill-color:#1B1340!important;border-radius:10px;}
.stTextInput input::placeholder{color:#8B86A8!important;-webkit-text-fill-color:#8B86A8!important;}
.st-key-back_dir_btn button,.st-key-syn_prof_back button{
 background:#F1EEFD!important;border:1px solid #D7CEFA!important;color:#2A1B63!important;border-radius:10px!important;
}
.st-key-back_dir_btn button p,.st-key-syn_prof_back button p{color:#2A1B63!important;font-weight:700!important;}
[data-testid="stPlotlyChart"]{background:transparent;padding:0;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:#fff;}
@media(max-width:800px){.main .block-container,[data-testid="stMainBlockContainer"]{padding:1.1rem .8rem;}.ph-title{font-size:1.55rem;}}
</style>
"""

HIDE_SIDEBAR = """<style>[data-testid="stSidebar"],[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"]{display:none !important;}</style>"""

login_css = """
<style>
[data-testid="stMainBlockContainer"]{max-width:1080px!important;padding:2.2rem 1.8rem 2rem!important}
.login-hero{
 min-height:520px;box-sizing:border-box;padding:2.4rem 2.2rem;border-radius:26px;
 background:linear-gradient(155deg,#25165C 0%,#4932A8 56%,#6F56DB 100%);color:#fff;
 box-shadow:0 20px 55px rgba(48,36,95,.22);display:flex;flex-direction:column;
 justify-content:space-between;position:relative;overflow:hidden;
}
.login-brand{text-align:center;margin-bottom:1.1rem;}
.login-logo{
 width:56px;height:56px;margin:0 auto .55rem;border-radius:16px;
 background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);
 display:flex;align-items:center;justify-content:center;font-size:1.8rem;
}
.login-brand-name{font-size:2.1rem;font-weight:800;line-height:1.1;color:#fff;letter-spacing:-.02em}
.login-brand-tag{font-size:.92rem;color:#E6E1FF;font-weight:500;margin-top:.3rem;line-height:1.4}
.login-art{
 margin:1rem auto 0;width:100%;max-width:340px;background:rgba(255,255,255,.11);
 border:1px solid rgba(255,255,255,.2);border-radius:18px;padding:1rem 1.15rem;
}
.login-art-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:.7rem;}
.login-art-dots span{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px;background:rgba(255,255,255,.55);}
.login-art-bars{display:flex;align-items:flex-end;gap:.55rem;height:78px;padding:.35rem .5rem;background:rgba(255,255,255,.12);border-radius:10px;}
.login-art-bar{flex:1;border-radius:6px 6px 2px 2px;background:linear-gradient(180deg,#A5F3FC 0%,#67E8F9 100%);}
.login-art-books{display:flex;gap:.45rem;margin-top:.65rem;align-items:center;}
.book-pill{height:14px;border-radius:4px;font-size:.65rem;font-weight:700;display:flex;align-items:center;justify-content:center;color:#25165C;}

.login-panel-title{font-size:1.75rem;font-weight:800;color:#1C1242;letter-spacing:-.03em;margin:.15rem 0 .2rem;text-align:center;}
.login-panel-sub{font-size:.9rem;color:#686282;line-height:1.45;margin-bottom:.9rem;text-align:center;}
[data-testid="stVerticalBlockBorderWrapper"]{
 background:#fff!important;border:1px solid #E6E1F5!important;border-radius:20px!important;
 padding:1.15rem 1.3rem!important;box-shadow:0 16px 44px rgba(48,36,95,.08)!important
}
[data-testid="stForm"]{background:transparent!important;border:0!important;padding:0!important}
[data-testid="stForm"] label p,[data-testid="stWidgetLabel"] p{
 color:#25175C!important;font-weight:700!important;font-size:.86rem!important;opacity:1!important
}
[data-testid="stForm"] input,[data-testid="stForm"] [data-baseweb="select"]>div{
 background:#FFFFFF!important;color:#1E2940!important;border:1px solid #D8D2EE!important;
 border-radius:10px!important;min-height:42px!important
}
[data-testid="stForm"] input::placeholder{color:#7A7494!important;opacity:1!important}
[data-testid="stForm"] input:focus,[data-testid="stForm"] [data-baseweb="select"]>div:focus-within{
 border-color:#5B41C4!important;box-shadow:0 0 0 3px rgba(91,65,196,.15)!important
}
[data-testid="stFormSubmitButton"]>button{
 background:#6845E8!important;border:1px solid #6845E8!important;color:#fff!important;
 min-height:44px!important;border-radius:11px!important;font-weight:750!important;font-size:.95rem!important
}
[data-testid="stFormSubmitButton"]>button:hover{background:#2A1B63!important;border-color:#2A1B63!important}
[data-testid="stFormSubmitButton"] button,[data-testid="stFormSubmitButton"] button *{
 color:#fff!important;opacity:1!important;visibility:visible!important
}
.st-key-auth_tab_login button,.st-key-auth_tab_signup button{min-height:40px;border-radius:10px;font-weight:750;}
.login-footer-link{text-align:center;font-size:.84rem;color:#686282;margin-top:.75rem;}
@media(max-width:900px){
 [data-testid="stMainBlockContainer"]{padding:1.1rem .8rem!important}
 .login-hero{min-height:unset;padding:1.8rem 1.3rem;border-radius:18px}
}
</style>
"""


def inject_css(logged_in):
    st.markdown(
        CSS + (SKIN_V2 if logged_in else login_css + LOGIN_V2) + THEME_CSS + UI.css() + ("" if logged_in else HIDE_SIDEBAR),
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------------
def esc(x):
    return html.escape(str(x))


def page_header(title, sub, A=None):
    file_badge = ""
    if A is not None:
        file_badge = (
            f'<div class="ph-file-pill"><span>📄</span><span>{esc(A["name"])}</span><span>▾</span></div>'
        )
    st.markdown(
        f'<div class="ph"><div><div class="ph-title">{esc(title)}</div>'
        f'<div class="ph-sub">{esc(sub)}</div></div>{file_badge}</div>',
        unsafe_allow_html=True,
    )


def kpis(items, four_col=False):
    cards = []
    for item in items:
        if len(item) == 5:
            icon, l, v, s, a = item
        else:
            l, v, s, a = item
            icon = "•"
        cards.append(
            f'<div class="kpi">'
            f'<div class="kpi-top"><span class="kpi-ic" style="color:{esc(a)}">{esc(icon)}</span>'
            f'<span class="kpi-label">{esc(l)}</span></div>'
            f'<div class="kpi-value">{esc(v)}</div>'
            f'<div class="kpi-sub">{esc(s)}</div>'
            f'</div>'
        )
    row_cls = "kpi-row-4" if four_col else "kpi-row"
    st.markdown(f'<div class="{row_cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def callout(kind, body):
    st.markdown(f'<div class="callout {kind}">{body}</div>', unsafe_allow_html=True)


def section_title(text):
    st.markdown(f'<div class="section-title">{esc(text)}</div>', unsafe_allow_html=True)


def label(col):
    return DISPLAY.get(col, col)


def pct(a, b):
    return f"{(a / b * 100):.1f}%" if b else "0.0%"


def request_nav(page):
    st.session_state["page"] = page


def safe_df(df):
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object and str(pd.api.types.infer_dtype(out[c], skipna=True)).startswith("mixed"):
            out[c] = out[c].astype(str)
    return out


def show_df(df, height=None):
    kw = {"use_container_width": True, "hide_index": True}
    if height:
        kw["height"] = height
    st.dataframe(df if isinstance(df, Styler) else safe_df(df), **kw)


def fit_h(rows, cap=300):
    return int(min(cap, 40 + 35 * max(rows, 1)))


def style_fig(fig, h=270, title=None, legend=False):
    fig.update_layout(
        template="plotly_white",
        height=h,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=11.5, color="#4A4566"),
        margin=dict(t=36 if title else 14, b=52 if legend else 34, l=42, r=14),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor=LINE),
        showlegend=legend,
    )
    if legend:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.16, x=0.5, xanchor="center", title_text="", font=dict(size=11)))
    if title:
        fig.update_layout(title=dict(text=title, x=0, xanchor="left", font=dict(size=13.5, color="#19113D")))
    fig.update_xaxes(gridcolor="#EFEDF7", zeroline=False, linecolor="#E2DDF2")
    fig.update_yaxes(gridcolor="#EFEDF7", zeroline=False, linecolor="#E2DDF2")
    return fig


def plot(fig, key=None):
    if fig is None:
        st.markdown('<div class="empty">Not enough data available to draw this chart.</div>',
                    unsafe_allow_html=True)
    else:
        st.plotly_chart(UI.style_chart(fig), use_container_width=True, key=key, theme=None)


def fmt(v):
    if pd.isna(v):
        return "-"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")


# ----------------------------------------------------------------------------
# Data layer: upload validation, analysis, exports
# ----------------------------------------------------------------------------
def _csv_separator(data):
    head = data[:20000].split(b"\n", 1)[0]
    return ";" if head.count(b";") > head.count(b",") else ","


def read_csv_bytes(data):
    last = None
    sep = _csv_separator(data)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, sep=sep), None
        except pd.errors.EmptyDataError:
            return None, "The file is empty."
        except Exception as exc:
            last = exc
    return None, f"The file could not be read as CSV ({last})."


def to_numeric_like_pipeline(series, col, kind):
    if kind == "xapi" and col in XAPI_BINARY_MAP:
        return series.map(XAPI_BINARY_MAP[col])
    if kind == "synthetic" and col in SYNTHETIC_BINARY_MAP:
        return map_binary_series(series, SYNTHETIC_BINARY_MAP[col])
    return pd.to_numeric(series, errors="coerce")


def validate_upload(raw):
    v = {"errors": [], "warnings": [], "kind": None, "n": len(raw), "n_cols": raw.shape[1],
         "rows": [], "used": [], "missing_cells": 0, "dup_rows": 0, "dup_ids": 0}
    if raw.shape[1] == 0 or len(raw) == 0:
        v["errors"].append("The file contains no data rows or no columns.")
        return v
    if U.om.detect_uci(raw):
        return U.validate_uci_upload(raw)
    cleaned = clean_columns(raw)
    kind = detect_dataset_type(cleaned)
    v["kind"] = kind
    if kind is None:
        v["errors"].append(
            "The columns do not match a supported dataset. The pipeline needs at least 3 recognised columns "
            "from one schema.")
        return v
    if v["n"] < MIN_RECORDS:
        v["errors"].append(f"Only {v['n']} records found. {RECORD_RULE}")
    elif v["n"] < RECOMMENDED_RECORDS:
        v["warnings"].append(f"Small cohort ({v['n']} records): groups can change a lot with a few students. "
                             f"{RECOMMENDED_RECORDS}+ recommended.")
    sch = SCHEMAS[kind]
    for col in sch["features"]:
        found = col in cleaned.columns
        is_cat = (kind == "xapi" and col in XAPI_BINARY_MAP) or (kind == "synthetic" and col in SYNTHETIC_BINARY_MAP)
        role = "Categorical (binary)" if is_cat else "Numeric"
        row = {"Column": col, "Role": role, "Found": "Yes" if found else "No", "Missing": "", "Invalid": ""}
        if found:
            s = cleaned[col]
            num = to_numeric_like_pipeline(s, col, kind)
            invalid = int((s.notna() & num.isna()).sum())
            missing = int(s.isna().sum())
            row["Missing"], row["Invalid"] = missing, invalid
            v["used"].append(col)
            v["missing_cells"] += missing
            if num.notna().sum() == 0:
                if kind == "xapi" and col in XAPI_BINARY_MAP:
                    allowed = " / ".join(XAPI_BINARY_MAP[col])
                    v["errors"].append(f"Column '{col}' has no valid values. Expected text values: {allowed}.")
                else:
                    v["errors"].append(f"Column '{col}' has no valid numeric values.")
            elif invalid:
                v["warnings"].append(
                    f"Column '{col}': {invalid} value(s) are not valid and will be treated as missing.")
        v["rows"].append(row)
    return v


def build_analysis(name, raw, progress=None):
    step = progress or (lambda p, t: None)
    step(10, "Reading column names...")
    cleaned = clean_columns(raw).reset_index(drop=True)
    step(30, "Cleaning values, filling gaps and scaling indicators...")
    prep = preprocess(cleaned)
    step(55, f"Grouping students with K-Means (K = {N_CLUSTERS})...")
    df, _model, metrics = run_kmeans(prep, N_CLUSTERS)
    step(80, "Deriving grades, risk flags and indicators...")
    df = add_derived_grade(df, "primary_score")
    g = df["Grade"].astype(object)
    df["Grade"] = g.where(g.notna(), "Unknown").astype(str)
    df = df.reset_index(drop=True)

    kind, id_col, features = prep["dataset_type"], prep["id_col"], list(prep["available_cols"])
    n = len(df)
    orig = cleaned.copy()
    if id_col not in orig.columns:
        orig.insert(0, id_col, range(1, n + 1))

    trail = []
    for c in features:
        raw_num = to_numeric_like_pipeline(orig[c], c, kind)
        lo, hi = prep["clipping_bounds"][c]
        imputed = int(raw_num.isna().sum())
        clipped = int((raw_num.notna() & ((raw_num - df[c]).abs() > 1e-9)).sum())
        trail.append({"col": c, "imputed": imputed, "clipped": clipped, "lo": lo, "hi": hi,
                      "outliers": prep["outliers"].get(c, 0)})

    quart = {c: float(df[c].quantile(0.25)) for c in features}
    sch = SCHEMAS[kind]
    reasons = [[] for _ in range(n)]
    reason_cols = [[] for _ in range(n)]
    for c in sch["low_concern"]:
        if c in df.columns:
            for i in np.where(df[c].values < quart[c])[0]:
                reasons[i].append(f"{label(c)} below class lower quartile ({fmt(df[c].iat[i])} vs {fmt(quart[c])})")
                reason_cols[i].append(c)
    for c in sch["high_concern"]:
        if c in df.columns:
            for i in np.where(df[c].values >= 1)[0]:
                reasons[i].append("Backlog / elevated concern recorded")
                reason_cols[i].append(c)
    df["Reasons"] = ["; ".join(r) if r else "No indicator below the class lower quartile" for r in reasons]
    df["_reason_cols"] = reason_cols
    df["_n_reasons"] = [len(r) for r in reasons]

    is_risk, is_f = df["cluster"] == "At-Risk", df["Grade"] == "F"
    df["Flag basis"] = np.select(
        [is_risk & is_f, is_risk, is_f], ["At-Risk tier + Grade F", "At-Risk tier only", "Grade F only"], "")
    df["In intervention list"] = is_risk | is_f
    df["Priority"] = np.select([is_risk & is_f, is_risk | is_f], [0, 1], 2)
    step(100, "Done.")

    return {
        "name": name, "n": n, "kind": kind, "id_col": id_col, "features": features,
        "score_col": "primary_score", "score_label": prep["score_label"],
        "df": df, "orig": orig, "metrics": metrics, "pca_variance": prep["pca_variance"],
        "X_scaled": prep["X_scaled"], "trail": trail, "quartiles": quart, "k_eval": None,
        "attendance_audit": prep.get("attendance_audit"),
        "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


# ----------------------------------------------------------------------------
# Authentication (accounts are created with make_user.py; there is no open sign-up)
# ----------------------------------------------------------------------------
HASH_SCHEME = "pbkdf2_sha256"
MAX_FAILED, LOCK_SECONDS = 5, 30
_DUMMY_HASH = f"{HASH_SCHEME}$600000${'00' * 16}${'00' * 32}"


def verify_password(password, stored):
    try:
        scheme, iters, salt_hex, hash_hex = str(stored).split("$")
        if scheme != HASH_SCHEME:
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(digest.hex(), hash_hex)
    except Exception:
        return False


def load_accounts():
    accounts = {}
    try:
        users = st.secrets["edulens"]["users"]
        for uname, rec in dict(users).items():
            rec = dict(rec)
            roles = [r for r in rec.get("roles", []) if r in ROLES]
            if rec.get("password_hash") and roles:
                accounts[str(uname).strip().lower()] = {
                    "name": str(rec.get("name") or uname), "roles": roles, "hash": str(rec["password_hash"]),
                    "student_id": rec.get("student_id")}
    except Exception:
        return {}
    return accounts


def authenticate(username, password, role=None):
    accounts = load_accounts()
    if not accounts:
        return None, "no_accounts"
    acct = accounts.get(username.strip().lower())
    ok = verify_password(password, acct["hash"] if acct else _DUMMY_HASH)
    if acct and ok and (role is None or role in acct["roles"]):
        chosen_role = role if (role and role in acct["roles"]) else acct["roles"][0]
        return {**acct, "assigned_role": chosen_role}, None
    return None, "Incorrect username or password."

SKIN_V2 = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--acc:#5B3FD1;--acc-soft:#EBE7FB;--ink:#1B1830;--ink2:#5D5A73;--ln:#E2DFF0;--bg2:#F5F4FA;--sf2:#EFEDF8;
 --shadow:0 1px 2px rgba(27,24,48,.06),0 6px 20px rgba(27,24,48,.05);}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--bg2)!important;}
.ph-title,.section-title,.kpi-value,.brand2-n,.stTabs [data-baseweb="tab"]{font-family:'Space Grotesk',Inter,sans-serif!important;}
.ph-title{font-size:1.7rem!important;font-weight:700!important;letter-spacing:-.015em!important;color:var(--ink)!important;}
.ph-sub{color:var(--ink2)!important;}
.section-title{font-size:1.02rem!important;font-weight:600!important;color:var(--ink)!important;}
/* sidebar: white, like the reference */
[data-testid="stSidebar"]{background:#FFFFFF!important;border-right:1px solid var(--ln)!important;}
[data-testid="stSidebar"] *{color:var(--ink)!important;}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] *{color:var(--ink2)!important;}
.brand2{display:grid!important;grid-template-columns:auto 1fr;column-gap:.65rem;text-align:left!important;align-items:center;
 border-bottom:0!important;padding:.2rem .3rem .9rem!important;margin-bottom:.1rem!important;}
.brand2-ic{grid-row:1/3;width:36px;height:36px;border-radius:10px;background:var(--acc);display:grid;place-items:center;
 font-size:1.15rem!important;line-height:1!important;}
.brand2-n{font-size:1.2rem!important;font-weight:700!important;color:var(--ink)!important;margin:0!important;align-self:end;letter-spacing:-.01em!important;}
.brand2-t{font-size:.7rem!important;color:var(--ink2)!important;margin:0!important;align-self:start;line-height:1.25!important;}
.side-nav-label{font-size:.68rem!important;font-weight:600!important;letter-spacing:.09em!important;text-transform:uppercase;color:var(--ink2)!important;margin:.5rem 0 .1rem .2rem!important;}
.side-sep{background:var(--ln)!important;margin:.5rem 0 .25rem!important;}
[data-testid="stSidebar"] .stButton>button{background:transparent!important;border:1px solid transparent!important;
 color:var(--ink2)!important;border-radius:10px!important;justify-content:flex-start!important;min-height:2.5rem;box-shadow:none!important;}
[data-testid="stSidebar"] .stButton>button p{color:var(--ink2)!important;font-weight:500!important;font-size:.87rem!important;}
[data-testid="stSidebar"] .stButton>button:hover{background:var(--sf2)!important;border-color:transparent!important;}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:var(--acc-soft)!important;border-color:var(--acc-soft)!important;}
[data-testid="stSidebar"] .stButton>button[kind="primary"] p,[data-testid="stSidebar"] .stButton>button[kind="primary"] span{color:var(--acc)!important;font-weight:600!important;}
section[data-testid="stSidebar"] div.stButton>button[kind="primary"],
section[data-testid="stSidebar"] div.stButton>button[kind="primary"]:hover,
section[data-testid="stSidebar"] div.stButton>button[kind="primary"]:focus{background:var(--acc-soft)!important;border-color:var(--acc-soft)!important;filter:none!important;color:var(--acc)!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn button,section[data-testid="stSidebar"] .st-key-run_analysis_btn button{
 background:#FFFFFF!important;border:1.5px dashed var(--acc)!important;justify-content:center!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn button p,section[data-testid="stSidebar"] .st-key-run_analysis_btn button p{color:var(--acc)!important;font-weight:600!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn button:hover,section[data-testid="stSidebar"] .st-key-run_analysis_btn button:hover{background:var(--acc-soft)!important;}
section[data-testid="stSidebar"] .st-key-logout_btn button{border:1px solid var(--ln)!important;background:#fff!important;justify-content:center!important;}
section[data-testid="stSidebar"] .st-key-logout_btn button:hover{border-color:var(--acc)!important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{background:var(--bg2)!important;border:1.5px dashed var(--ln)!important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{background:#fff!important;border:1px solid var(--ln)!important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button *{color:var(--acc)!important;font-weight:600;}
.status{background:var(--bg2)!important;border:1px solid var(--ln)!important;color:var(--ink2)!important;border-radius:10px!important;}
.status *{color:var(--ink2)!important;}
.user-card{display:flex;align-items:center;gap:.6rem;background:var(--acc-soft);border-radius:12px;padding:.6rem .7rem;margin:.35rem 0 .1rem;}
.user-card .av{width:34px;height:34px;border-radius:50%;background:var(--acc);display:grid;place-items:center;font-size:.78rem;font-weight:700;flex:none;}
.user-card .av{color:#fff!important;}
.user-card b{display:block;font-size:.88rem;line-height:1.2;}
.user-card small{display:block;font-size:.74rem;color:var(--ink2)!important;line-height:1.2;}
/* cards */
.kpi{background:#fff!important;border:1px solid var(--ln)!important;border-radius:14px!important;box-shadow:var(--shadow)!important;}
.kpi-label{color:var(--ink2)!important;font-weight:500!important;font-size:.8rem!important;}
.kpi-value{font-size:1.85rem!important;font-weight:700!important;color:var(--ink)!important;letter-spacing:-.01em;}
.kpi-sub{color:var(--ink2)!important;}
.stPlotlyChart{background:#fff;border:1px solid var(--ln);border-radius:14px;padding:.55rem .6rem .2rem;box-shadow:var(--shadow);}
[data-testid="stDataFrame"]{border-radius:14px!important;box-shadow:var(--shadow);}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--ln)!important;border-radius:14px!important;box-shadow:var(--shadow);}
.callout{border-radius:12px!important;}
/* inputs: white with a soft border */
[data-baseweb="select"]>div,.stTextInput input,.stNumberInput input,[data-baseweb="input"],[data-baseweb="base-input"]{
 background:#FFFFFF!important;border-color:var(--ln)!important;border-radius:9px!important;color:var(--ink)!important;}
[data-baseweb="select"]>div:focus-within,.stTextInput input:focus{border-color:var(--acc)!important;box-shadow:0 0 0 3px rgba(91,63,209,.14)!important;}
/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:.4rem;border-bottom:1px solid var(--ln);}
.stTabs [data-baseweb="tab"]{font-weight:600;color:var(--ink2);padding:.55rem .85rem;}
.stTabs [aria-selected="true"]{color:var(--acc)!important;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--acc)!important;height:3px;border-radius:3px;}
/* primary buttons in the page body */
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:var(--acc)!important;border-color:var(--acc)!important;color:#fff!important;border-radius:9px!important;}
.stButton>button[kind="primary"]:hover{filter:brightness(1.08);background:var(--acc)!important;}
.stButton>button:not([kind="primary"]),.stDownloadButton>button{border-radius:9px!important;border:1px solid var(--ln)!important;background:#fff!important;}
section[data-testid="stSidebar"] div.stButton>button:not([kind="primary"]){background:transparent!important;border:1px solid transparent!important;}
section[data-testid="stSidebar"] div.stButton>button:not([kind="primary"]):hover{background:var(--sf2)!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn div.stButton>button:not([kind="primary"]),
section[data-testid="stSidebar"] .st-key-run_analysis_btn div.stButton>button:not([kind="primary"]){background:#FFFFFF!important;border:1.5px dashed var(--acc)!important;}
section[data-testid="stSidebar"] .st-key-load_oulad_btn div.stButton>button:not([kind="primary"]):hover,
section[data-testid="stSidebar"] .st-key-run_analysis_btn div.stButton>button:not([kind="primary"]):hover{background:var(--acc-soft)!important;}
section[data-testid="stSidebar"] .st-key-logout_btn div.stButton>button:not([kind="primary"]){background:#fff!important;border:1px solid var(--ln)!important;}
</style>
"""

LOGIN_V2 = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&display=swap');
[data-testid="stMainBlockContainer"]{max-width:1240px!important;padding:1.4rem 1.6rem!important;}
/* remove the stacked boxes-inside-boxes: only the sign-in form is a card */
[data-testid="stVerticalBlockBorderWrapper"]{background:transparent!important;border:0!important;box-shadow:none!important;padding:0!important;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.login-panel-title):not(:has([data-testid="stVerticalBlockBorderWrapper"] .login-panel-title)){
 background:#fff!important;border:1px solid #E2DFF0!important;border-radius:18px!important;
 box-shadow:0 1px 2px rgba(27,24,48,.06),0 6px 20px rgba(27,24,48,.05)!important;padding:1.6rem 1.7rem!important;
 max-width:440px;margin:3.2rem auto 0;}
.login-hero{min-height:600px!important;border-radius:22px!important;padding:2.6rem 2.4rem!important;
 background:linear-gradient(160deg,#3A2799 0%,#5B3FD1 55%,#7B62E6 100%)!important;align-items:flex-start;gap:1.6rem;}
.login-brand{display:flex;align-items:center;gap:.7rem;text-align:left!important;margin:0!important;}
.login-logo{margin:0!important;width:40px!important;height:40px!important;border-radius:11px!important;font-size:1.25rem!important;background:#fff!important;border:0!important;}
.login-brand-name{font-family:'Space Grotesk',Inter,sans-serif;font-size:1.3rem!important;font-weight:700!important;}
.login-brand-tag{display:none;}
.login-h{font-family:'Space Grotesk',Inter,sans-serif;font-size:2.35rem;font-weight:700;line-height:1.12;letter-spacing:-.02em;max-width:15ch;margin:.4rem 0 0;color:#fff;}
.login-p{max-width:44ch;opacity:.92;margin:.6rem 0 0;line-height:1.55;color:#fff;}
.login-art{margin:auto 0 0!important;max-width:380px!important;}
.login-panel-title{font-family:'Space Grotesk',Inter,sans-serif;font-size:1.55rem!important;text-align:left!important;}
.login-panel-sub{text-align:left!important;}
[data-testid="stFormSubmitButton"]>button{background:#5B3FD1!important;border-color:#5B3FD1!important;border-radius:9px!important;}
[data-testid="stFormSubmitButton"]>button:hover{background:#3A2799!important;border-color:#3A2799!important;}
[data-testid="stForm"] input,[data-testid="stForm"] [data-baseweb="select"]>div{border-radius:9px!important;border-color:#E2DFF0!important;}
@media(max-width:900px){[data-testid="stVerticalBlockBorderWrapper"]:has(.login-panel-title):not(:has([data-testid="stVerticalBlockBorderWrapper"] .login-panel-title)){margin-top:1rem}.login-hero{min-height:unset!important}}
</style>
"""


def login_page():
    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        UI.hero()

    with right:
        with st.container(border=True):
            UI.theme_toggle()
            has_any_account = bool(load_accounts())
            st.markdown(
                '<div class="login-panel-title">Sign in</div>'
                '<div class="login-panel-sub">Use the account your administrator gave you.</div>',
                unsafe_allow_html=True,
            )
            login_as = st.radio("Sign in as", ["Faculty", "Student"], horizontal=True, key="login_as")
            with st.form("login_form"):
                user = st.text_input(f"{login_as} username", placeholder="Enter your username")
                pw = st.text_input("Password", type="password", placeholder="Enter your password")
                go_btn = st.form_submit_button("Sign in", type="primary", use_container_width=True,
                                               disabled=not has_any_account)
            if not has_any_account:
                st.info("No account is set up yet. Ask your administrator to run `python make_user.py` and add the "
                    "printed block to `.streamlit/secrets.toml`.")
            st.markdown(
                '<div class="login-footer-link">Accounts are created by your administrator.</div>',
                unsafe_allow_html=True,
            )
            if go_btn:
                wait = st.session_state.get("lock_until", 0) - time.time()
                if wait > 0:
                    st.error(f"Too many failed attempts. Try again in {int(wait) + 1} seconds.")
                    return
                if not user.strip() or not pw:
                    st.error("Enter both username and password.")
                    return
                acct, err = authenticate(user, pw, role=None)
                if acct is None:
                    fails = st.session_state.get("login_fails", 0) + 1
                    st.session_state["login_fails"] = fails
                    if fails >= MAX_FAILED:
                        st.session_state.update(login_fails=0, lock_until=time.time() + LOCK_SECONDS)
                        st.error(f"Too many failed attempts. Locked for {LOCK_SECONDS} seconds.")
                    else:
                        st.error(err)
                    return
                if (acct["assigned_role"] == "Student") != (login_as == "Student"):
                    other = "Student" if acct["assigned_role"] == "Student" else "Faculty"
                    st.error(f"This is a {other.lower()} account. Select {other} above and sign in again.")
                    return
                for k in ("login_fails", "lock_until"):
                    st.session_state.pop(k, None)
                st.session_state.update(
                    authenticated=True,
                    username=user.strip().lower(),
                    user=acct["name"],
                    role=acct["assigned_role"],
                    student_id=acct.get("student_id"),
                    page=DEFAULT_PAGE,
                )
                st.rerun()


# ----------------------------------------------------------------------------
# Session state, sidebar & shell
# ----------------------------------------------------------------------------
SIDEBAR_NAV = [
    ("Class Overview", ":material/home:"),
    ("Student Directory", ":material/groups:"),
    ("At-Risk Students", ":material/warning:"),
    ("Student Profile", ":material/person:"),
    ("Academic & Risk Lab", ":material/science:"),
    ("Advanced Cluster Analysis", ":material/hub:"),
    ("Learning Outcomes", ":material/school:"),
    ("My Profile", ":material/person:"),
]


def init_state():
    for k, v in {
        "authenticated": False,
        "upload": None,
        "analysis": None,
        "page": DEFAULT_PAGE,
        "file_sig": None,
        "run_status": None,
        "uploader_nonce": 0,
    }.items():
        st.session_state.setdefault(k, v)


def logout():
    for k in list(st.session_state.keys()):
        del st.session_state[k]


def get_analysis():
    return st.session_state.get("analysis")


def allowed_pages():
    return ROLES.get(st.session_state.get("role"), {}).get("pages", [])


def current_status():
    A, up, rs = get_analysis(), st.session_state.get("upload"), st.session_state.get("run_status")
    if A is not None:
        return "ok", f"Analysis complete: {A['n']:,} students from {A['name']}."
    if rs:
        return rs
    if up is not None and up.get("error"):
        return "err", f"Invalid dataset: {up['error']}"
    if up is not None and up.get("val") and up["val"]["errors"]:
        return "err", "Invalid dataset: " + up["val"]["errors"][0]
    if st.session_state.get("file_sig"):
        return "warn", "File ready. Press Run Analysis."
    return "", "No dataset uploaded."


def no_data_message():
    kind, msg = current_status()
    callout({"ok": "ok", "warn": "warn", "err": "err"}.get(kind, "note"),
            f"<b>{esc(msg)}</b> Use the sidebar to upload a CSV file and press Run Analysis.")


def require_data(title, sub):
    A = get_analysis()
    page_header(title, sub, A)
    if A is None:
        no_data_message()
        return None
    return A


def _clear_uploaded_file():
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state.update(
        file_sig=None,
        upload=None,
        analysis=None,
        run_status=None,
        page=DEFAULT_PAGE,
    )


def run_analysis(f):
    st.session_state["run_status"] = None
    if f is None:
        # keep whatever is already loaded (for example OULAD) instead of wiping it
        st.session_state["run_status"] = ("err", "Please choose a CSV file first. For the real OULAD data press "
                                                 "Load OULAD dataset instead.")
        return
    st.session_state["analysis"] = None
    raw, err = read_csv_bytes(f.getvalue())
    if err:
        st.session_state["upload"] = {"name": f.name, "raw": None, "error": err, "val": None}
        st.session_state["run_status"] = ("err", f"Invalid dataset: could not read {f.name}. {err}")
        return
    raw = raw.reset_index(drop=True)
    val = validate_upload(raw)
    st.session_state["upload"] = {"name": f.name, "raw": raw, "error": None, "val": val}
    if val["errors"]:
        st.session_state["run_status"] = ("err", "Invalid dataset: " + " ".join(val["errors"]))
        return
    bar = st.progress(0, text="Starting...")
    try:
        if val["kind"] == "uci":
            A = U.build_uci_analysis(f.name, raw, progress=lambda p, t: bar.progress(min(int(p), 100), text=t))
        else:
            A = build_analysis(f.name, raw, progress=lambda p, t: bar.progress(p, text=t))
    except Exception as exc:
        bar.empty()
        st.session_state["run_status"] = ("err", f"Analysis failed: {exc}")
        return
    bar.empty()
    st.session_state["analysis"] = A
    st.session_state["run_status"] = ("ok", f"Analysis complete: {A['n']:,} students from {A['name']}.")
    if A["kind"] == "uci":
        st.session_state["page"] = U.UCI_DEFAULT_PAGE
    elif A["kind"] == "synthetic":
        st.session_state["page"] = S.SYNTHETIC_DEFAULT_PAGE
    else:
        st.session_state["page"] = DEFAULT_PAGE
    st.rerun()


def load_oulad():
    """Load the small processed OULAD file (no upload, no raw-file processing)."""
    was_oulad = (st.session_state.get("analysis") or {}).get("kind") == "oulad"
    st.session_state["run_status"] = None
    bar = st.progress(0, text="Loading OULAD ...")
    try:
        A = O.build_oulad_analysis(progress=lambda p, t: bar.progress(min(int(p), 100), text=t))
    except Exception as exc:
        bar.empty()
        st.session_state["run_status"] = ("err", f"OULAD could not be loaded: {exc}")
        return
    bar.empty()
    st.session_state["analysis"] = A
    st.session_state["run_status"] = ("ok", f"Analysis complete: {A['n']:,} students from {A['name']}.")
    if not was_oulad:                      # reloading while already in OULAD keeps you on the same page
        st.session_state["page"] = (O.OULAD_STUDENT_DEFAULT_PAGE if st.session_state.get("role") == "Student"
                                    else O.OULAD_DEFAULT_PAGE)
    st.rerun()


def sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="brand2"><div class="brand2-ic">🎓</div><div class="brand2-n">EduLens</div>'
            '<div class="brand2-t">Student Performance &amp;<br>Dropout Analytics</div></div>',
            unsafe_allow_html=True,
        )

        avail = set(ui_pages(allowed_pages()))
        cur = st.session_state.get("page", DEFAULT_PAGE)
        for idx, (label_txt, icon_str) in enumerate(SIDEBAR_NAV):
            if label_txt in avail:
                st.button(
                    label_txt,
                    key=f"side_nav_{idx}",
                    icon=icon_str,
                    type="primary" if cur == label_txt else "secondary",
                    on_click=request_nav,
                    args=(label_txt,),
                    use_container_width=True,
                )

        is_student = st.session_state.get("role") == "Student"
        st.markdown('<div class="side-sep"></div>', unsafe_allow_html=True)
        st.markdown('<div class="side-nav-label">Real dataset (OULAD)</div>', unsafe_allow_html=True)
        if st.button("⟳ Load OULAD dataset" if not is_student else "⟳ Load my data", type="secondary",
                     use_container_width=True, key="load_oulad_btn",
                     ):
            load_oulad()
        if not is_student:
            st.markdown('<div class="side-sep"></div>', unsafe_allow_html=True)
            st.markdown('<div class="side-nav-label">Student data (CSV)</div>', unsafe_allow_html=True)

            nonce = st.session_state.get("uploader_nonce", 0)
            f = st.file_uploader(
                "Student data (CSV)",
                type=["csv"],
                key=f"uploader_{nonce}",
                label_visibility="collapsed",
            )
            sig = None if f is None else (getattr(f, "file_id", None) or (f.name, getattr(f, "size", 0)))
            if f is not None and sig != st.session_state.get("file_sig"):
                st.session_state.update(file_sig=sig, analysis=None, upload=None, run_status=None)
            elif f is None and st.session_state.get("file_sig") is not None:
                st.session_state["file_sig"] = None

            if f is not None:
                sz_kb = getattr(f, "size", 0) / 1024.0
                sz_txt = f"{sz_kb / 1024.0:.1f} MB" if sz_kb >= 1024 else f"{sz_kb:.1f} KB"
                c_chip, c_del = st.columns([3.5, 1.35])
                with c_chip:
                    st.markdown(
                        f'<div class="file-chip"><div class="file-chip-name">📄 {esc(f.name)}</div>'
                        f'<div class="file-chip-meta">{esc(sz_txt)}</div></div>',
                        unsafe_allow_html=True,
                    )
                with c_del:
                    if st.button("Remove", key="remove_file_btn", use_container_width=True, help="Remove file"):
                        _clear_uploaded_file()
                        st.rerun()

            if st.button("▶ Run Analysis (CSV)", type="secondary", use_container_width=True, key="run_analysis_btn"):
                run_analysis(f)

        kind, msg = current_status()
        st.markdown(f'<div class="status {kind}">{esc(msg)}</div>', unsafe_allow_html=True)

        _nm = str(st.session_state.get("user") or "")
        _rl = str(st.session_state.get("role") or "")
        _ini = "".join(w[0] for w in _nm.split()[:2]).upper() or "U"
        st.markdown(f'<div class="user-card"><span class="av">{esc(_ini)}</span><div><b>{esc(_nm)}</b>'
                    f'<small>{esc(_rl)}</small></div></div>', unsafe_allow_html=True)
        UI.theme_toggle()
        if st.button("Log out", key="logout_btn", use_container_width=True):
            logout()
            st.rerun()


# ----------------------------------------------------------------------------
# Non-UCI / Non-Synthetic fallback pages (MTech & xAPI)
# ----------------------------------------------------------------------------
def _paginate(df: pd.DataFrame, key: str, page_size: int = 15):
    total = len(df)
    pages = max(1, (total + page_size - 1) // page_size)
    cur = max(1, min(int(st.session_state.get(key, 1)), pages))
    st.session_state[key] = cur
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


def _open_non_uci_profile(row_idx: int):
    st.session_state["non_uci_student_idx"] = int(row_idx)
    st.session_state["page"] = "Student Profile"
    st.rerun()


def page_overview():
    A = require_data("Class Overview", "A quick snapshot of class performance and risk signals.")
    if A is None:
        return
    df, n = A["df"], A["n"]
    flagged = int(df["In intervention list"].sum())
    on_track = n - flagged
    mean_score = float(df[A["score_col"]].mean())
    f_cnt = int((df["Grade"] == "F").sum())

    kpis([
        ("👥", "Total Students", f"{n:,}", "In the uploaded file", "#5B41C4"),
        ("📊", "Avg Academic Score", f"{mean_score:.1f}", A["score_label"], "#6D4AD8"),
        ("✅", "On Track", pct(on_track, n), f"{on_track:,} of {n:,} students", "#1FA463"),
        ("⚠️", "Requiring Attention", f"{flagged:,}", f"({pct(flagged, n)})", "#E03E52"),
        ("📉", "Grade F Count", f"{f_cnt:,}", "below threshold", "#C4831A"),
    ], four_col=False)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True):
            section_title("Performance Tier Distribution")
            counts = df["cluster"].value_counts().reindex(TIERS).fillna(0).astype(int)
            fig = go.Figure(go.Pie(
                labels=list(counts.index),
                values=list(counts.values),
                hole=0.62,
                sort=False,
                marker=dict(colors=["#1FA463", "#C4831A", "#E03E52"]),
                textinfo="none",
                hovertemplate="%{label}: %{value} students<extra></extra>",
            ))
            fig.add_annotation(
                text=f"<b>{n:,}</b><br><span style='font-size:10px;color:#726C8C'>Students</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#19113D"),
            )
            plot(style_fig(fig, 240, legend=True), "non_uci_donut")

    with c_right:
        with st.container(border=True):
            section_title("Score Progression (Sample Cohort)")
            d_sc = pd.DataFrame({
                "Index": np.arange(1, min(n, 30) + 1),
                "Score": df[A["score_col"]].iloc[:min(n, 30)].astype(float).values,
            })
            fig_l = px.line(d_sc, x="Index", y="Score", markers=True)
            fig_l.update_traces(line_color="#5B41C4", marker=dict(size=6, color="#5B41C4"), fill="tozeroy", fillcolor="rgba(91,65,196,.10)")
            plot(style_fig(fig_l, 240, legend=False), "non_uci_line")

    with st.container(border=True):
        section_title("💡 Class Insights")
        st.markdown(
            f'<div class="insight-item"><span class="insight-ic">✔️</span><span><b>{flagged:,}</b> students require attention ({esc(pct(flagged, n))} of cohort).</span></div>'
            f'<div class="insight-item"><span class="insight-ic">✔️</span><span><b>{on_track:,}</b> students are currently on track ({esc(pct(on_track, n))}).</span></div>'
            f'<div class="insight-item"><span class="insight-ic">✔️</span><span>Average {esc(A["score_label"])} is <b>{mean_score:.1f}</b> with <b>{f_cnt:,}</b> Grade F records.</span></div>',
            unsafe_allow_html=True,
        )


def page_student_directory():
    A = require_data("Student Directory", "Search, filter, and inspect student records.")
    if A is None:
        return
    df, idc = A["df"], A["id_col"]
    n = len(df)
    flagged_n = int(df["In intervention list"].sum())
    ok_n = n - flagged_n

    kpis([
        ("👥", "Total Students", f"{n:,}", "In uploaded file", "#5B41C4"),
        ("✅", "On Track", f"{ok_n:,}", pct(ok_n, n) + " of students", "#1FA463"),
        ("⚠️", "Requiring Attention", f"{flagged_n:,}", pct(flagged_n, n) + " of students", "#E03E52"),
        ("📊", "Avg Score", f"{float(df[A['score_col']].mean()):.1f}", A["score_label"], "#4C6EF5"),
    ], four_col=True)

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1.5, 1.5])
        q = c1.text_input("Search student", placeholder="Search by Student ID...", key="dir_non_uci_q", label_visibility="collapsed")
        tier_opts = ["All Tiers"] + TIERS
        tier_sel = c2.selectbox("Risk Tier", tier_opts, key="dir_non_uci_tier", label_visibility="collapsed")
        grade_opts = ["All Grades"] + GRADES
        grade_sel = c3.selectbox("Grade", grade_opts, key="dir_non_uci_grade", label_visibility="collapsed")

    tiers = TIERS if tier_sel == "All Tiers" else [tier_sel]
    grades = GRADES if grade_sel == "All Grades" else [grade_sel]
    sub = df[df["cluster"].isin(tiers) & df["Grade"].isin(grades)].copy().reset_index()
    if q.strip():
        s_q = q.strip().lower().replace("student", "").strip()
        if s_q:
            mask = (
                sub[idc].astype(str).str.lower().str.contains(s_q, na=False, regex=False)
                | (sub["index"] + 1).astype(str).str.contains(s_q, na=False, regex=False)
            )
            sub = sub[mask].reset_index(drop=True)

    if sub.empty:
        callout("note", "No students match the selected search or filters.")
        return

    page_df, cur, pages, s, e = _paginate(sub, "dir_non_uci_page", page_size=15)
    rows_html = []
    for _, r in page_df.iterrows():
        badge_cls = "pill-red" if r["cluster"] == "At-Risk" else ("pill-amber" if r["cluster"] == "Moderate" else "pill-green")
        rows_html.append(
            f"<tr><td><b>{esc(r[idc])}</b></td>"
            f"<td><span class='pill {badge_cls}'>{esc(r['cluster'])}</span></td>"
            f"<td><b>{esc(r['Grade'])}</b></td>"
            f"<td>{float(r[A['score_col']]):.1f}</td>"
            f"<td>{'Yes' if r['In intervention list'] else 'No'}</td></tr>"
        )
    st.markdown(
        '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
        '<th>Student ID</th><th>Risk Tier</th><th>Grade</th><th>Score</th><th>Needs Review</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    _pagination_controls("dir_non_uci_page", cur, pages, s, e, len(sub))

    p_l, p_m, p_r = st.columns([2.2, 1.0, 1.2], gap="small")
    pick_pos = p_l.selectbox(
        "Open student profile",
        list(range(len(page_df))),
        format_func=lambda k: f"Student {page_df[idc].iat[k]} — {page_df['cluster'].iat[k]}",
        key="non_uci_dir_open",
        label_visibility="collapsed",
    )
    with p_m:
        if st.button("View Profile →", key="non_uci_dir_open_btn", type="primary", use_container_width=True):
            _open_non_uci_profile(int(page_df["index"].iat[int(pick_pos)]))
    with p_r:
        export_df = sub.drop(columns=["index", "_reason_cols", "_n_reasons", "pca_x", "pca_y"], errors="ignore")
        st.download_button(
            "Download CSV",
            data=to_csv_bytes(export_df),
            file_name="edulens_directory.csv",
            mime="text/csv",
            key="non_uci_dir_dl",
            use_container_width=True,
        )


def page_at_risk():
    A = require_data("At-Risk Students", "Students who need academic attention and recommended actions.")
    if A is None:
        return
    df, idc = A["df"], A["id_col"]
    fl = df[df["In intervention list"]].copy().reset_index()

    kpis([
        ("⚠️", "Requiring Attention", f"{len(fl):,}", f"of {A['n']:,} total students", "#E03E52"),
        ("📉", "Avg Score", f"{float(fl[A['score_col']].mean()):.1f}" if len(fl) else "—", A["score_label"], "#C4831A"),
        ("🔻", "Lowest Score", f"{float(fl[A['score_col']].min()):.1f}" if len(fl) else "—", "lowest in flagged cohort", "#5B41C4"),
        ("🎯", "Flag Basis", "Tier / Grade F", "academic & cluster signal", "#1FA463"),
    ], four_col=True)

    if fl.empty:
        callout("ok", "No students are currently flagged.")
        return

    page_df, cur, pages, s, e = _paginate(fl, "rk_non_uci_page", page_size=15)
    rows_html = []
    for _, r in page_df.iterrows():
        rows_html.append(
            f"<tr><td><b>{esc(r[idc])}</b></td>"
            f"<td>{float(r[A['score_col']]):.1f}</td>"
            f"<td><span class='pill pill-red'>{esc(r['risk_level'])}</span></td>"
            f"<td>{esc(r['Flag basis'])}</td>"
            f"<td>{esc(r['Reasons'])}</td></tr>"
        )
    st.markdown(
        '<div class="ui-table-wrap"><table class="ui-tbl"><thead><tr>'
        '<th>Student ID</th><th>Score</th><th>Risk Level</th><th>Flag Basis</th><th>Main Concern</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    _pagination_controls("rk_non_uci_page", cur, pages, s, e, len(fl))


def page_student_profile():
    A = get_analysis()
    if A is None:
        page_header("Student Profile", "Detailed academic performance and student record.", None)
        no_data_message()
        return

    df, orig, idc = A["df"], A["orig"], A["id_col"]
    n = len(df)
    idx = int(st.session_state.get("non_uci_student_idx", 0))
    if not (0 <= idx < n):
        idx = 0

    h1, h2 = st.columns([3.4, 1.1])
    with h1:
        st.markdown(
            '<div class="ph"><div><div class="ph-title">Student Profile</div>'
            '<div class="ph-sub">Detailed academic performance and student record.</div></div></div>',
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
        if st.button("← Back", key="back_dir_btn", use_container_width=True):
            request_nav("Student Directory")
            st.rerun()

    picked = int(st.selectbox(
        "Select Student",
        list(range(n)),
        index=idx,
        format_func=lambda j: f"Student {df[idc].iat[j]}",
        key="non_uci_profile_picker",
        label_visibility="collapsed",
    ))
    st.session_state["non_uci_student_idx"] = picked
    r = df.iloc[picked]

    st.markdown(
        '<div class="profile-grid">'
        f'<div class="p-stat"><div class="p-stat-k">STUDENT</div><div class="p-stat-v">#{esc(r[idc])}</div><div class="p-stat-s">Record {picked + 1} of {n:,}</div></div>'
        f'<div class="p-stat"><div class="p-stat-k">RISK TIER</div><div class="p-stat-v">{esc(r["cluster"])}</div><div class="p-stat-s">{esc(r["risk_level"])}</div></div>'
        f'<div class="p-stat"><div class="p-stat-k">GRADE</div><div class="p-stat-v">{esc(r["Grade"])}</div><div class="p-stat-s">{esc(A["score_label"])}: {float(r[A["score_col"]]):.1f}</div></div>'
        f'<div class="p-stat"><div class="p-stat-k">REVIEW STATUS</div><div class="p-stat-v">{"Flagged" if r["In intervention list"] else "On Track"}</div><div class="p-stat-s">{esc(r["Flag basis"] or "No flag")}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        section_title("Student Details")
        items = "".join(
            f'<div class="kv-item"><span class="kv-label">{esc(label(c))}</span>'
            f'<span class="kv-val">{esc(str(orig[c].iat[picked]) if pd.notna(orig[c].iat[picked]) else fmt(r[c]))}</span></div>'
            for c in A["features"]
        )
        st.markdown(f'<div class="detail-kv">{items}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Router & Entrypoint
# ----------------------------------------------------------------------------
ROUTES = {
    "Class Overview": page_overview,
    "Student Directory": page_student_directory,
    "At-Risk Students": page_at_risk,
    "Student Profile": page_student_profile,
    "Advanced Cluster Analysis": lambda: cluster_page.render(get_analysis(), page_header, plot, style_fig, show_df),
    "Learning Outcomes": lambda: outcomes_page.render(get_analysis(), page_header, plot, style_fig),
}


def _streamlit_compat():
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except ValueError:
        return
    if (major, minor) < (1, 50):
        return
    for name in ("button", "download_button", "form_submit_button", "plotly_chart", "dataframe"):
        fn = getattr(st, name)
        if getattr(fn, "_edulens_wrapped", False):
            continue

        def wrapped(*a, _fn=fn, **k):
            if k.pop("use_container_width", False):
                k["width"] = "stretch"
            return _fn(*a, **k)

        wrapped._edulens_wrapped = True
        setattr(st, name, wrapped)


def in_uci_mode():
    A = get_analysis()
    return A is not None and A.get("kind") == "uci"


def in_oulad_mode():
    A = get_analysis()
    return A is not None and A.get("kind") == "oulad"


def in_synthetic_mode():
    A = get_analysis()
    return A is not None and A.get("kind") == "synthetic"


def ui_pages(base):
    if not base:
        return []
    if in_oulad_mode():
        return [p for p in O.OULAD_PAGES if p in base]
    if st.session_state.get("role") == "Student":
        return []          # students can open only their own OULAD profile; other datasets are faculty-only
    if in_uci_mode():
        return [p for p in U.UCI_PAGES if p in base]
    if in_synthetic_mode():
        return [p for p in S.SYNTHETIC_PAGES if p in base]
    extra = ("Advanced Cluster Analysis", "Learning Outcomes")
    return [p for p in base if p in ROUTES and (p not in extra or get_analysis() is not None)]


def bind_sub_dashboards():
    helpers = dict(
        page_header=page_header,
        kpis=kpis,
        callout=callout,
        section_title=section_title,
        plot=plot,
        style_fig=style_fig,
        show_df=show_df,
        fit_h=fit_h,
        esc=esc,
        request_nav=request_nav,
        NAVY=NAVY,
        SAGE=SAGE,
        AMBER=AMBER,
        TERRA=TERRA,
        MUTED=MUTED,
        HEAT=HEAT,
    )
    U.bind(**helpers)
    S.bind(**helpers)
    O.bind(**helpers, can_export=lambda kind: kind in ROLES.get(st.session_state.get("role"), {}).get("exports", set()))


def main():
    st.set_page_config(
        page_title=f"{PRODUCT_NAME} | Student Analytics",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _streamlit_compat()
    init_state()
    inject_css(st.session_state["authenticated"])
    if not st.session_state["authenticated"]:
        login_page()
        return

    bind_sub_dashboards()
    is_student = st.session_state.get("role") == "Student"
    if is_student and get_analysis() is None and not st.session_state.get("oulad_autoload_tried"):
        st.session_state["oulad_autoload_tried"] = True
        if O.data_ready():
            load_oulad()          # students never upload files: their data is the prepared OULAD file
    allowed = ui_pages(allowed_pages())
    if st.session_state.get("page") not in allowed:
        st.session_state["page"] = allowed[0] if allowed else DEFAULT_PAGE
    sidebar()
    allowed = ui_pages(allowed_pages())
    if st.session_state.get("page") not in allowed:
        st.session_state["page"] = allowed[0] if allowed else DEFAULT_PAGE
    if not allowed:
        if is_student:
            page_header("My Profile", "Your own record", get_analysis())
            callout("note", "<b>Your profile is not loaded yet.</b> Press <b>Load my data</b> in the sidebar. If it "
                            "says the data file is missing, ask your administrator to run "
                            "<code>python oulad_prep.py</code>. Student accounts can open only their own profile.")
        else:
            st.error("Your role does not have access to any page.")
        return

    if in_oulad_mode():
        routes = O.ROUTES
    elif in_uci_mode():
        routes = U.ROUTES
    elif in_synthetic_mode():
        routes = S.ROUTES
    else:
        routes = ROUTES
    target_page = st.session_state["page"]
    if is_student and target_page not in O.OULAD_STUDENT_PAGES:
        st.error("Student accounts can open only their own profile.")
        return
    if get_analysis() is not None:
        UI.home(st.session_state.get("user", ""), target_page, allowed)
    routes.get(target_page, page_overview)()


if __name__ == "__main__":
    main()
