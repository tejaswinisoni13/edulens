"""Visual-only styles from the EduLens HTML reference. No app logic here."""

THEME_CSS = """
<style>
:root{--el-acc:#5B3FD1;--el-ink:#1B1830;--el-ink2:#5D5A73;--el-line:#E2DFF0;--el-sf2:#EFEDF8;
 --el-shadow:0 1px 2px rgba(27,24,48,.06),0 6px 20px rgba(27,24,48,.05);}
.stApp{font-variant-numeric:tabular-nums;}
.kpi,.empty,[data-testid="stPlotlyChart"],[data-testid="stExpander"] details{
 background:#fff;border:1px solid var(--el-line)!important;border-radius:14px!important;box-shadow:var(--el-shadow);}
[data-testid="stPlotlyChart"]{overflow:hidden;}
[data-testid="stDataFrame"]{border:1px solid var(--el-line);border-radius:12px;overflow:hidden;}
[data-testid="stMain"] .stButton>button,[data-testid="stMain"] .stDownloadButton>button{
 border-radius:9px;border:1px solid var(--el-line);min-height:36px;font-weight:500;}
[data-testid="stMain"] .stButton>button:hover,[data-testid="stMain"] .stDownloadButton>button:hover{border-color:var(--el-acc);}
[data-testid="stMain"] button[kind="primary"],[data-testid="stMain"] button[kind="primaryFormSubmit"]{
 background:var(--el-acc)!important;border-color:var(--el-acc)!important;}
[data-testid="stMain"] button[kind="primary"] p,[data-testid="stMain"] button[kind="primaryFormSubmit"] p{color:#fff!important;}
[data-baseweb="input"],[data-baseweb="select"]>div{border-radius:9px!important;border-color:var(--el-line)!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--el-sf2);border-radius:11px;padding:4px;gap:4px;}
.stTabs [data-baseweb="tab"]{border-radius:8px;padding:0 14px;color:var(--el-ink2);}
.stTabs [aria-selected="true"]{background:#fff;color:var(--el-ink);box-shadow:var(--el-shadow);}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}
button:focus-visible{outline:2px solid var(--el-acc)!important;outline-offset:2px;}
/* login, as in the HTML reference */
.mini-risk{display:grid;gap:8px;max-width:360px;}
.mini-risk div{display:flex;align-items:center;gap:10px;background:rgba(255,255,255,.12);border-radius:10px;padding:9px 12px;font-size:.85rem;color:#fff;}
.mini-risk b{margin-left:auto;color:#fff;}
.mini-risk .dot{width:10px;height:10px;border-radius:50%;}
.login-panel-title,.login-panel-sub{text-align:left!important;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.login-panel-title){background:transparent!important;border:0!important;box-shadow:none!important;}
[data-testid="stForm"]{border:0;padding:0;}
/* compact KPI cards in one row */
.kpi-row,.kpi-row-4{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(145px,1fr))!important;gap:14px!important;}
.kpi{padding:14px 16px!important;min-height:0!important;}
.kpi-ic{display:none;}
.kpi-label{font-size:12px!important;color:var(--el-ink2)!important;}
.kpi-value{font-size:30px!important;margin-top:2px!important;}
.kpi-sub{font-size:12px!important;}
/* remove the empty space above the sidebar brand */
[data-testid="stSidebarHeader"]{height:2.5rem;padding:.5rem .75rem;margin:0;}
[data-testid="stSidebarUserContent"]{padding-top:0!important;}
/* exact sizes from the reference */
.ph-title{font-size:26px!important;} .ph-sub{font-size:14px!important;}
.section-title{font-size:16px!important;}
.stApp p,.stApp li{font-size:14px;}
[data-testid="stMainBlockContainer"]{padding:26px 24px 60px 28px;}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:250px!important;max-width:250px!important;}
[data-testid="stSidebar"] .stButton>button{min-height:38px!important;padding:9px 12px;border-radius:9px!important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:3px;}
.user-card{background:var(--el-sf2)!important;border-radius:11px!important;padding:10px!important;}
.kpi,[data-testid="stPlotlyChart"]{border-radius:14px!important;}
.callout{border-radius:11px;font-size:13px;}
/* login: full-height split screen */
[data-testid="stMainBlockContainer"]:has(.login-hero){max-width:100%!important;padding:0!important;}
[data-testid="stMainBlockContainer"]:has(.login-hero) [data-testid="stHorizontalBlock"]:has(.login-hero){gap:0!important;min-height:100vh;align-items:stretch;}
.login-hero{min-height:100vh!important;border-radius:0!important;padding:48px 32px!important;
 display:flex;flex-direction:column;justify-content:space-between;gap:32px;box-shadow:none!important;
 background:linear-gradient(160deg,#3a2799 0%,#5b3fd1 55%,#7b62e6 100%)!important;}
.login-h{font-size:38px!important;line-height:1.1!important;max-width:14ch;}
[data-testid="stColumn"]:has(.login-panel-title){display:flex;flex-direction:column;justify-content:center;align-items:center;padding:40px 20px;}
[data-testid="stColumn"]:has(.login-panel-title)>div{width:100%;max-width:400px;flex:0 0 auto;}
.login-panel-title{font-size:24px!important;}
@media(max-width:800px){.login-hero{min-height:0!important;} .mini-risk{display:none;}
 [data-testid="stMainBlockContainer"]:has(.login-hero) [data-testid="stHorizontalBlock"]{min-height:0;}}
</style>
"""
