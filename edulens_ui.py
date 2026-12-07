"""Frontend only: landing panel and light/dark theme for EduLens."""
import base64
import streamlit as st

ICONS = {
    "chart": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
    "alert": '<path d="M12 3 2 21h20L12 3zM12 10v5M12 18v.5"/>',
    "group": '<circle cx="7" cy="8" r="3"/><circle cx="17" cy="9" r="3"/><circle cx="11" cy="17" r="3"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
}
FEATURES = [
    ("chart", "Class overview", "Cohort scores and risk spread"),
    ("user", "Student profiles", "Search and view indicators"),
    ("alert", "At-risk analysis", "Who may need attention"),
    ("group", "Performance groups", "K-Means clustering"),
    ("target", "Outcome prediction", "For supported labelled data"),
    ("upload", "Data upload", "CSV checks before analysis"),
]


def _icon(name):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="white" '
           f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}" alt="">'


def hero():
    cards = "".join(f'<div class="feat">{_icon(i)}<div><b>{t}</b><span>{d}</span></div></div>' for i, t, d in FEATURES)
    steps = "".join(f"<li>{s}</li>" for s in ("Sign in", "Load data", "Review students", "Plan support"))
    st.markdown(
        '<section class="login-hero"><div class="el-brand">EduLens</div>'
        '<div><div class="login-h">Student performance and dropout analytics</div>'
        '<div class="login-p">See how a class is doing and which students may need academic support.</div></div>'
        f'<div class="feats">{cards}</div><ol class="flow">{steps}</ol></section>', unsafe_allow_html=True)


def _save_theme():
    st.session_state["dark"] = st.session_state["_dark_w"]


def theme_toggle():
    if "_dark_w" not in st.session_state:
        st.session_state["_dark_w"] = st.session_state.get("dark", False)
    st.toggle("Dark mode", key="_dark_w", on_change=_save_theme)


def style_chart(fig):
    if (fig.layout.height or 0) < 360:
        fig.update_layout(height=360)
    if st.session_state.get("dark"):
        fig.update_layout(paper_bgcolor="#191823", plot_bgcolor="#191823", font_color="#EFEEF7",
                          title_font_color="#EFEEF7", legend_font_color="#EFEEF7")
        fig.update_xaxes(gridcolor="#2F2F3A", tickfont_color="#A3A0BD", title_font_color="#A3A0BD")
        fig.update_yaxes(gridcolor="#2F2F3A", tickfont_color="#A3A0BD", title_font_color="#A3A0BD")
    return fig


BASE = """
.welcome{background:linear-gradient(135deg,#3a2799,#5b3fd1);border-radius:14px;padding:16px 20px;}
.welcome b,.welcome span{display:block;color:#fff;} .welcome b{font:700 20px 'Space Grotesk',sans-serif;}
[class*="st-key-quick_"] button{min-height:46px;transition:transform .15s,border-color .15s;}
[class*="st-key-quick_"] button:hover{transform:translateY(-2px);}
@media(prefers-reduced-motion:reduce){[class*="st-key-quick_"] button{transition:none;}}
.el-brand{font:700 20px 'Space Grotesk',sans-serif;color:#fff;}
.login-hero .login-h{max-width:20ch;font-size:34px!important;color:#fff;}
.login-hero .login-p{color:#fff;opacity:.9;}
.feats{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;}
.feat{display:flex;gap:10px;align-items:center;background:rgba(255,255,255,.12);border-radius:12px;padding:11px 12px;}
.feat img{width:22px;height:22px;flex:none;}
.feat b,.feat span{display:block;color:#fff;line-height:1.35;} .feat b{font-size:13px;} .feat span{font-size:12px;opacity:.85;}
.flow{display:flex;flex-wrap:wrap;gap:6px 26px;margin:0;padding-left:16px;color:#fff;}
.stApp .flow li{color:#fff;font-size:13px;}
/* compact layout: less scrolling */
[data-testid="stMainBlockContainer"]{padding:12px 24px 32px!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.6rem;}
[data-testid="stMainBlockContainer"]:has(.login-hero){padding:0!important;}
html body .login-hero{padding:24px 28px!important;gap:14px;justify-content:center;}
html body .login-hero .login-h{font-size:26px!important;max-width:24ch;margin:0;}
.feats{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;} .feat{padding:8px 10px;}
[data-testid="stColumn"]:has(.login-panel-title){padding:8px 20px!important;}
[data-testid="stColumn"]:has(.login-panel-title) [data-testid="stVerticalBlock"]{gap:.35rem;}
[data-testid="stColumn"]:has(.login-panel-title) input{padding-block:6px;}
@media(max-height:650px){.feat span,.flow{display:none;}}
@media(max-width:800px){.feats{grid-template-columns:1fr;}}
.kpi{padding:10px 14px!important;} .kpi-value{font-size:26px!important;}
.callout{padding:8px 12px;}
.hello{font:600 15px 'Space Grotesk',sans-serif;line-height:38px;}
[class*="st-key-quick_"] button{min-height:36px!important;}
[data-testid="stSidebar"] .stButton>button{min-height:32px!important;padding:4px 10px!important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:2px!important;}
.brand2{padding-bottom:6px!important;} .side-sep{margin:4px 0!important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"]{display:none;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{min-height:0;padding:6px;justify-content:center;}
.user-card{padding:6px 8px!important;}
/* charts: at most two per row on laptop screens */
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]){flex-wrap:wrap!important;}
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"])>[data-testid="stColumn"]{
 flex:1 1 420px!important;min-width:min(100%,420px)!important;width:auto!important;}
/* a closed sidebar gives its space back */
html body [data-testid="stSidebar"][aria-expanded="false"]{
 width:0!important;min-width:0!important;max-width:0!important;flex-basis:0!important;border:0!important;overflow:hidden!important;}
"""

DARK = """
html body [data-testid="stVerticalBlockBorderWrapper"]:has(.login-panel-title):not(:has([data-testid="stVerticalBlockBorderWrapper"] .login-panel-title)){background:#191823!important;border-color:#2D2A42!important;}
html body section[data-testid="stSidebar"] .st-key-logout_btn div.stButton>button:not([kind="primary"]),
html body section[data-testid="stSidebar"] [class*="st-key-"] button:not([kind="primary"]),
html body section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{background:#222030!important;}
:root{--bg:#100F19;--bg2:#100F19;--card:#191823;--line:#2D2A42;--ln:#2D2A42;--sf2:#222030;--el-sf2:#222030;
 --text:#EFEEF7;--ink:#EFEEF7;--ink2:#A3A0BD;--muted:#A3A0BD;--el-ink:#EFEEF7;--el-ink2:#A3A0BD;--el-line:#2D2A42;
 --acc-soft:#2A2547;--purple-light:#2A2547;color-scheme:dark;}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:#100F19!important;}
.stApp p,.stApp label,.stApp li,.stApp label p,.ph-title,.section-title,.kpi-value,.login-panel-title,.brand2-n{color:#EFEEF7!important;}
.ph-sub,.kpi-label,.kpi-sub,.login-panel-sub,.login-footer-link,.brand2-t{color:#A3A0BD!important;}
[data-testid="stSidebar"],.kpi,.empty,.ph-file-pill,[data-testid="stPlotlyChart"],[data-testid="stExpander"] details{
 background:#191823!important;border-color:#2D2A42!important;}
[data-testid="stSidebar"] *{color:#EFEEF7!important;}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="input"] input,[data-baseweb="select"]>div,
[data-baseweb="popover"] ul,[data-testid="stFileUploaderDropzone"],.stApp .stButton>button:not([kind="primary"]),
section[data-testid="stSidebar"] .stButton>button:not([kind="primary"]){background:#222030!important;color:#EFEEF7!important;border-color:#2D2A42!important;}
[data-baseweb="select"] *,[data-baseweb="popover"] li{color:#EFEEF7!important;}
section[data-testid="stSidebar"] div.stButton>button[kind="primary"]{background:#2A2547!important;border-color:#2A2547!important;}
.callout.note{background:#2A2547!important;border-color:#2D2A42!important;color:#EFEEF7!important;}
.callout.note *{color:#EFEEF7!important;}
"""


def css():
    return f"<style>{BASE}{DARK if st.session_state.get('dark') else ''}</style>"


QUICK = [
    ("At-Risk Students", "Find who needs support", "Review at-risk students"),
    ("Student Directory", "Search and open a profile", "Search students"),
    ("Learning Outcomes", "Compare results across groups", "View outcomes"),
]


def _go(page):
    st.session_state["page"] = page


def home(name, page, allowed):
    """Welcome strip above the first page each role sees. Uses no data of its own."""
    if page not in ("Class Overview", "My Profile"):
        return
    import html
    items = [q for q in QUICK if q[0] in allowed] if page == "Class Overview" else []
    cols = st.columns([1.4] + [1] * len(items))
    cols[0].markdown(f'<div class="hello">Welcome, {html.escape(str(name))}</div>', unsafe_allow_html=True)
    for col, (target, note, label) in zip(cols[1:], items):
        col.button(label, key=f"quick_{target}", help=note, on_click=_go, args=(target,), use_container_width=True)
