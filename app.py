"""Streamlit dashboard for the customer churn analytics portfolio project."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data import generate_synthetic_data, load_dataset

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_churn_synthetic.csv"
OUTPUTS = ROOT / "outputs"
PREDICTIONS_PATH = OUTPUTS / "test_predictions.csv.gz"


# Branded Plotly template used by all analytical charts.
_modern_template = copy.deepcopy(pio.templates["plotly_white"])
_modern_template.layout.update(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font={"family": "DM Sans, Inter, sans-serif", "size": 12, "color": "#526176"},
    colorway=["#4B8FE8", "#1E3A5F", "#27A9C0", "#D8AC58", "#9278D6", "#5E9F84"],
    title={
        "font": {"family": "Manrope, DM Sans, sans-serif", "size": 16, "color": "#17243A"},
        "x": 0.025,
        "xanchor": "left",
    },
    xaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    yaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    legend={"bgcolor": "rgba(255,255,255,0)", "font": {"size": 11, "color": "#526176"}},
    hoverlabel={
        "bgcolor": "#14243A",
        "bordercolor": "#4B8FE8",
        "font": {"color": "#F8FAFC", "family": "DM Sans, sans-serif", "size": 12},
    },
    margin={"l": 48, "r": 24, "t": 62, "b": 46},
)
pio.templates["portfolio_modern"] = _modern_template
pio.templates.default = "portfolio_modern"

st.set_page_config(
    page_title="Customer Churn Intelligence | Analytics Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700&display=swap");

      :root { --ink:#17243a; --muted:#68778d; --line:#e5eaf1; --blue:#315b91; --teal:#138b88; --canvas:#f5f7fb; }
      .stApp { background:var(--canvas); }
      .block-container { max-width:1480px; padding-top:1.7rem; padding-bottom:3rem; }
      [data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
      .hero { padding:2rem 2.2rem; border-radius:22px; color:#fff; background:linear-gradient(118deg,#14243d 0%,#23456b 62%,#246f78 100%); margin-bottom:1.2rem; box-shadow:0 14px 34px rgba(25,48,78,.13); }
      .hero .eyebrow { color:#d7e7f7; letter-spacing:.13em; font-size:.72rem; font-weight:800; text-transform:uppercase; }
      .hero h1 { color:#fff; font-size:clamp(2rem,4vw,3.1rem); line-height:1.1; letter-spacing:-.04em; margin:.7rem 0; }
      .hero p { color:#dce8f4; max-width:820px; line-height:1.65; margin:0; }
      .section-kicker { color:var(--teal); font-size:.7rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin:.5rem 0 .2rem; }
      .section-title { color:var(--ink); font-size:1.4rem; font-weight:750; letter-spacing:-.025em; margin:0 0 .25rem; }
      .section-copy { color:var(--muted); font-size:.9rem; margin:0 0 1rem; }
      [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:15px 17px; box-shadow:0 4px 13px rgba(31,52,78,.035); }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:8px; }
      [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:7px; border-bottom:1px solid var(--line); }
      [data-testid="stTabs"] button[role="tab"] { border-radius:10px 10px 0 0; padding:.7rem 1rem; font-weight:650; }
      .notice { background:#eaf2f8; color:#2c4a67; border:1px solid #d7e5f0; border-radius:12px; padding:.85rem 1rem; margin:.8rem 0 1.1rem; font-size:.86rem; }
      .footer { border-top:1px solid var(--line); margin-top:2rem; padding-top:1rem; color:#748198; font-size:.78rem; }
    
      /* Responsive enterprise analytics refinements */
      [data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{transition:box-shadow .18s ease,border-color .18s ease,transform .18s ease}
      [data-testid="stMetric"]:hover,[data-testid="stPlotlyChart"]:hover{box-shadow:0 10px 26px rgba(31,52,78,.08);border-color:#cbd8e6}
      .stButton>button,.stDownloadButton>button{min-height:2.55rem;border-radius:10px;font-weight:650;transition:all .16s ease}
      .stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 7px 18px rgba(49,91,145,.13)}
      [data-testid="stTabs"] button[role="tab"]{transition:color .16s ease,background .16s ease}
      button:focus-visible,input:focus-visible{outline:3px solid rgba(19,139,136,.35)!important;outline-offset:2px}
      @media(max-width:900px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.5rem}}
      @media(max-width:600px){.block-container{padding-top:.8rem}.hero h1{font-size:1.9rem}.section-title{font-size:1.2rem}[data-testid="stMetric"]{padding:11px}}

/* Premium product-shell design system */
:root{
  --brand-accent:#4B8FE8;
  --brand-accent-rgb:75,143,232;
  --brand-dark:#101D35;
  --brand-mid:#214B76;
  --brand-deep:#087B7B;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:
    radial-gradient(ellipse at 92% 0%,rgba(75,143,232,.075),transparent 31%),
    linear-gradient(180deg,#f8faff 0%,#f2f5fa 100%)!important;
}
[data-testid="stHeader"]{background:rgba(248,250,255,.78)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1580px!important;padding-top:1.15rem!important;padding-bottom:3.2rem!important}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#101D35 0%,#214B76 58%,#087B7B 100%)!important;
  border-right:1px solid rgba(255,255,255,.08)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:transparent!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#d9e4f2!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong{color:#fff!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)!important}
.product-brand{
  display:flex;align-items:center;gap:12px;padding:13px 12px;margin:0 0 15px;
  border:1px solid rgba(255,255,255,.13);border-radius:16px;
  background:linear-gradient(135deg,rgba(255,255,255,.11),rgba(255,255,255,.035));
  box-shadow:0 12px 28px rgba(0,0,0,.12)
}
.product-mark{
  display:grid;place-items:center;flex:0 0 42px;height:42px;border-radius:13px;
  color:#fff;font-size:22px;font-weight:800;
  background:linear-gradient(145deg,var(--brand-accent),var(--brand-deep));
  box-shadow:0 7px 18px rgba(75,143,232,.25)
}
.product-copy{display:flex;flex:1;min-width:0;flex-direction:column;gap:3px}
.product-copy strong{font-size:.78rem;letter-spacing:.09em;line-height:1.2;color:#fff}
.product-copy span{font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#aebed1}
.product-index{font-size:.7rem;font-weight:800;color:#cbd8e8;border-left:1px solid rgba(255,255,255,.14);padding-left:10px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:6px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%;padding:9px 11px;border:1px solid transparent;border-radius:11px;
  background:rgba(255,255,255,.035);transition:all .16s ease
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:rgba(255,255,255,.09);border-color:rgba(255,255,255,.1)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:linear-gradient(100deg,rgba(75,143,232,.28),rgba(255,255,255,.075));
  border-color:rgba(75,143,232,.48);box-shadow:inset 3px 0 0 var(--brand-accent)
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-size:.84rem;font-weight:620;color:#dce8f5!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#fff!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:rgba(255,255,255,.09)!important;border-color:rgba(255,255,255,.18)!important;color:#fff!important
}
[data-testid="stSidebar"] [data-baseweb="select"] input{color:#fff!important}
[data-testid="stSidebar"] .stButton>button{
  border:1px solid rgba(255,255,255,.18)!important;border-radius:11px!important;
  background:rgba(255,255,255,.085)!important;color:#f7fbff!important;font-weight:680;
  transition:all .16s ease
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:rgba(75,143,232,.22)!important;border-color:rgba(75,143,232,.48)!important;
  transform:translateY(-1px)
}
.hero{
  position:relative;isolation:isolate;overflow:hidden;
  border:1px solid rgba(255,255,255,.12)!important;border-radius:25px!important;
  padding:2.35rem 2.55rem!important;
  background:
    radial-gradient(circle at 83% 22%,rgba(75,143,232,.34),transparent 27%),
    linear-gradient(118deg,#101D35 0%,#214B76 58%,#087B7B 100%)!important;
  box-shadow:0 22px 55px rgba(17,31,53,.18)!important;
}
.hero:before{
  content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;opacity:.18;
  background-image:linear-gradient(rgba(255,255,255,.22) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.22) 1px,transparent 1px);
  background-size:34px 34px;mask-image:linear-gradient(90deg,transparent 5%,#000 100%)
}
.hero:after{
  content:"";position:absolute;z-index:-1;width:310px;height:310px;right:-95px;top:-180px;
  border:1px solid rgba(255,255,255,.23);border-radius:50%;
  box-shadow:0 0 0 32px rgba(255,255,255,.045),0 0 0 70px rgba(255,255,255,.025)
}
.hero h1{font-size:clamp(2.25rem,4.5vw,3.55rem)!important;letter-spacing:-.055em!important;line-height:1.02!important;color:#fff!important}
.hero p{font-size:.98rem!important;max-width:900px!important;color:#e5eef8!important}
.hero .eyebrow{font-size:.68rem!important;letter-spacing:.19em!important;color:#c8dcf3!important}
.section-title{font-size:1.5rem!important;letter-spacing:-.04em!important;font-weight:790!important}
.section-copy{font-size:.92rem!important;line-height:1.55!important;color:#697b91!important}
.section-kicker{letter-spacing:.17em!important;font-size:.67rem!important;color:var(--brand-accent)!important}
[data-testid="stMetric"]{
  position:relative;overflow:hidden;background:linear-gradient(180deg,#fff 0%,#fbfcff 100%)!important;
  border:1px solid #e1e8f1!important;border-radius:17px!important;padding:17px 18px!important;
  box-shadow:0 8px 22px rgba(22,42,70,.055)!important;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease
}
[data-testid="stMetric"]:before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:linear-gradient(180deg,var(--brand-accent),var(--brand-deep))}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 15px 30px rgba(22,42,70,.1)!important;border-color:#cbd8e8!important}
[data-testid="stMetricLabel"] p{font-size:.76rem!important;font-weight:680!important;color:#708096!important}
[data-testid="stMetricValue"]{font-size:1.65rem!important;font-weight:790!important;letter-spacing:-.04em;color:#15263d!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{
  background:#fff!important;border:1px solid #e2e9f1!important;border-radius:17px!important;
  padding:9px!important;box-shadow:0 7px 20px rgba(22,42,70,.04)!important
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid #e3eaf2}
[data-testid="stTabs"] button[role="tab"]{border-radius:10px 10px 0 0;font-weight:680;padding:.75rem 1rem}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--brand-accent)!important;border-bottom-color:var(--brand-accent)!important}
div[data-testid="stExpander"]{background:#fff;border:1px solid #e2e9f1;border-radius:13px;overflow:hidden}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea{
  border-radius:10px!important;border-color:#dbe4ee!important;background:#fff!important
}
[data-baseweb="select"]>div{border-radius:10px!important;border-color:#dbe4ee!important}
.stButton>button,.stDownloadButton>button{
  min-height:2.65rem;border-radius:11px!important;font-weight:720!important;
  transition:transform .16s ease,box-shadow .16s ease,filter .16s ease
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,var(--brand-accent),var(--brand-deep))!important;
  color:#fff!important;border:0!important;box-shadow:0 7px 18px rgba(75,143,232,.2)!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  filter:brightness(1.06);transform:translateY(-1px);box-shadow:0 11px 24px rgba(75,143,232,.26)!important
}
.stDownloadButton>button{background:#fff!important;border:1px solid #d9e3ee!important;color:#304761!important}
.stDownloadButton>button:hover{border-color:var(--brand-accent)!important;transform:translateY(-1px)}
[data-testid="stAlert"]{border-radius:13px!important}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,var(--brand-accent),var(--brand-deep))!important}
.footer{border-top:1px solid #e0e7f0;margin-top:2.2rem;padding-top:1.15rem;color:#75849a;font-size:.78rem}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(75,143,232,.34)!important;outline-offset:2px}
@media(max-width:900px){.block-container{padding-left:1rem!important;padding-right:1rem!important}.hero{padding:1.65rem!important}}
@media(max-width:600px){.block-container{padding-top:.75rem!important}.hero{border-radius:17px!important;padding:1.35rem!important}.hero h1{font-size:2rem!important}.section-title{font-size:1.2rem!important}[data-testid="stMetric"]{padding:11px!important}}


/* Modern product refinement: typography, surfaces, motion and responsive spacing */
html,body,[class*="css"]{font-family:"DM Sans","Inter",system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important}
h1,h2,h3,h4,[data-testid="stMetricValue"]{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stMain"]{background-image:radial-gradient(ellipse at 5% 18%,rgba(75,143,232,.045),transparent 28%)}
.product-topbar{
  position:relative;display:flex;align-items:center;justify-content:space-between;gap:14px;
  overflow:hidden;padding:11px 15px;margin:0 0 15px;border:1px solid rgba(218,228,240,.92);
  border-radius:16px;background:rgba(255,255,255,.78);
  box-shadow:0 8px 24px rgba(18,38,63,.045);backdrop-filter:blur(18px)
}
.product-topbar:after{content:"";position:absolute;right:-45px;top:-85px;width:180px;height:180px;border-radius:50%;background:radial-gradient(circle,rgba(75,143,232,.12),transparent 68%);pointer-events:none}
.product-topbar__left{display:flex;align-items:center;gap:11px;min-width:0}
.product-topbar__mark{display:grid;place-items:center;width:34px;height:34px;flex:0 0 34px;border-radius:11px;color:#fff;font-size:18px;font-weight:800;background:linear-gradient(145deg,#4B8FE8,#4B8FE899);box-shadow:0 5px 14px rgba(75,143,232,.22)}
.product-topbar__identity{display:flex;flex-direction:column;gap:2px;min-width:0}
.product-topbar__identity strong{font-size:.72rem;letter-spacing:.1em;color:#182b43;line-height:1.2}
.product-topbar__identity small{font-size:.62rem;letter-spacing:.105em;text-transform:uppercase;color:#8290a3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.product-topbar__right{display:flex;align-items:center;gap:10px;z-index:1}
.product-topbar__tag{display:inline-flex;align-items:center;gap:7px;border:1px solid rgba(75,143,232,.2);border-radius:999px;padding:6px 10px;background:rgba(75,143,232,.07);font-size:.61rem;font-weight:800;letter-spacing:.1em;color:#3d526b;white-space:nowrap}
.product-topbar__dot{width:6px;height:6px;border-radius:50%;background:#4B8FE8;box-shadow:0 0 0 4px rgba(75,143,232,.12)}
.product-topbar__index{font-size:.62rem;font-weight:800;letter-spacing:.1em;color:#8a97a8;white-space:nowrap}
.hero{transition:box-shadow .22s ease,transform .22s ease}
.hero:hover{box-shadow:0 25px 62px rgba(17,31,53,.21)!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important}
.hero .chips span,.hero .hero-chip{backdrop-filter:blur(10px);transition:background .16s ease,border-color .16s ease,transform .16s ease}
.hero .chips span:hover,.hero .hero-chip:hover{background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.36);transform:translateY(-1px)}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:17px!important;border-color:#e1e8f1!important;background:rgba(255,255,255,.7)!important}
[data-testid="stForm"]{padding:16px 17px!important;border:1px solid #e2e9f1!important;border-radius:17px!important;background:rgba(255,255,255,.76)!important;box-shadow:0 7px 22px rgba(22,42,70,.035)!important}
[data-testid="stPlotlyChart"]{transition:transform .18s ease,box-shadow .18s ease}
[data-testid="stPlotlyChart"]:hover{transform:translateY(-1px);box-shadow:0 13px 28px rgba(22,42,70,.075)!important}
[data-testid="stDataFrame"]{overflow:hidden}
[data-testid="stDataFrame"] iframe{border-radius:11px}
[data-testid="stTabs"] button[role="tab"]{transition:color .16s ease,background .16s ease}
[data-testid="stTabs"] button[role="tab"]:hover{background:rgba(75,143,232,.055)}
[data-testid="stExpander"] summary{font-weight:650}
.stButton>button,.stDownloadButton>button{letter-spacing:.005em}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(1px) scale(.995)}
[data-testid="stFileUploader"] section{border-radius:14px;border-color:#d7e2ed;background:rgba(255,255,255,.72)}
[data-testid="stAlert"]{box-shadow:0 4px 14px rgba(22,42,70,.035)}
[data-testid="stCaptionContainer"] p{letter-spacing:.005em}
@media(max-width:760px){
 .product-topbar{align-items:flex-start;padding:10px 11px}
 .product-topbar__right{flex-direction:column;align-items:flex-end;gap:5px}
 .product-topbar__index{font-size:.55rem}
 .product-topbar__tag{font-size:.55rem;padding:5px 8px}
 .product-topbar__identity small{max-width:180px}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* GradeHelperAI-inspired premium product experience */
:root{
  --gh-navy:#123B70;
  --gh-blue:#2878D0;
  --gh-blue-deep:#1E5FA8;
  --gh-gold:#F4A62A;
  --gh-ink:#26384D;
  --gh-muted:#697B90;
  --gh-line:#E3EBF4;
  --gh-canvas:#F4F7FB;
}
html,body,[class*="css"]{font-family:"DM Sans",Inter,Arial,sans-serif!important}
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{font-family:"Manrope","DM Sans",sans-serif!important;letter-spacing:-.025em}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:radial-gradient(ellipse at 92% 0%,rgba(40,120,208,.055),transparent 30%),linear-gradient(180deg,#F8FBFF 0%,var(--gh-canvas) 100%)!important;
  color:var(--gh-ink)!important;
}
[data-testid="stHeader"]{background:rgba(248,251,255,.88)!important;border-bottom:1px solid rgba(227,235,244,.72)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1560px!important;padding:1.25rem clamp(1rem,2.2vw,2.15rem) 3.2rem!important}
[data-testid="stSidebar"]{
  background:#FFFFFF!important;
  border-right:1px solid var(--gh-line)!important;
  box-shadow:8px 0 24px rgba(18,59,112,.035)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#FFFFFF!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li{
  color:var(--gh-ink)!important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:var(--gh-muted)!important}
[data-testid="stSidebar"] hr{border-color:var(--gh-line)!important}
[data-testid="stSidebar"] .product-brand{
  background:linear-gradient(135deg,#FFFFFF 0%,#F4F8FD 100%)!important;
  border:1px solid var(--gh-line)!important;
  border-radius:16px!important;
  box-shadow:0 8px 22px rgba(18,59,112,.055)!important;
}
[data-testid="stSidebar"] .product-mark{
  background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;
  color:#FFFFFF!important;
  box-shadow:0 7px 18px rgba(40,120,208,.22)!important;
}
[data-testid="stSidebar"] .product-copy strong{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stSidebar"] .product-copy span{color:var(--gh-muted)!important}
[data-testid="stSidebar"] .product-index{color:var(--gh-blue)!important;border-left-color:var(--gh-line)!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:5px!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%!important;
  padding:9px 11px!important;
  margin:1px 0!important;
  border:1px solid transparent!important;
  border-radius:11px!important;
  background:transparent!important;
  transition:background .16s ease,border-color .16s ease,transform .16s ease!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:#F4F8FD!important;border-color:#E5EEF8!important;transform:translateX(1px)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:#EAF3FF!important;
  border-color:#D7E8FA!important;
  box-shadow:inset 3px 0 0 var(--gh-blue)!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#52677F!important;font-size:.84rem!important;font-weight:620!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:var(--gh-navy)!important;font-weight:760!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#FFFFFF!important;border:1px solid #DCE6F0!important;border-radius:10px!important;color:var(--gh-ink)!important
}
[data-testid="stSidebar"] .stButton>button,
[data-testid="stSidebar"] .stDownloadButton>button{
  background:#F1F6FC!important;color:var(--gh-navy)!important;border:1px solid #D7E5F4!important;border-radius:11px!important;font-weight:700!important
}
[data-testid="stSidebar"] .stButton>button:hover,
[data-testid="stSidebar"] .stDownloadButton>button:hover{
  background:#E6F1FD!important;border-color:#BFD7F1!important;box-shadow:0 6px 16px rgba(40,120,208,.10)!important
}
.hero{
  position:relative!important;isolation:isolate!important;overflow:hidden!important;
  border:1px solid rgba(255,255,255,.22)!important;border-radius:24px!important;
  padding:2.15rem 2.35rem!important;margin-bottom:1.15rem!important;
  background:radial-gradient(circle at 88% 18%,rgba(244,166,42,.22),transparent 24%),linear-gradient(118deg,#123B70 0%,#1D5794 66%,#2878D0 115%)!important;
  box-shadow:0 18px 42px rgba(18,59,112,.15)!important;
}
.hero .eyebrow{color:#F8D99F!important;font-weight:800!important;letter-spacing:.16em!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important;color:#FFFFFF!important;letter-spacing:-.045em!important;line-height:1.08!important}
.hero p{color:#E5EFFA!important;line-height:1.68!important}
.hero .chips span,.hero .hero-chip{border-color:rgba(255,255,255,.25)!important;background:rgba(255,255,255,.09)!important;backdrop-filter:blur(10px)}
.product-topbar{
  background:rgba(255,255,255,.94)!important;border:1px solid var(--gh-line)!important;border-radius:15px!important;
  box-shadow:0 7px 20px rgba(18,59,112,.045)!important;
}
.product-topbar__mark{background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;color:#FFFFFF!important}
.product-topbar__identity strong{color:var(--gh-navy)!important}
.product-topbar__identity small{color:var(--gh-muted)!important}
.section-kicker,.kicker{color:var(--gh-blue)!important;letter-spacing:.14em!important}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important;color:var(--gh-navy)!important}
.section-copy{color:var(--gh-muted)!important}
[data-testid="stMetric"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:17px!important;
  padding:15px 17px!important;box-shadow:0 5px 17px rgba(18,59,112,.045)!important;
  transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease!important;
}
[data-testid="stMetric"]:hover{
  transform:translateY(-2px);border-color:#C9DDF2!important;box-shadow:0 12px 26px rgba(18,59,112,.085)!important
}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p{color:var(--gh-muted)!important;font-weight:650!important}
[data-testid="stMetricValue"]{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important;font-weight:800!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:16px!important;
  box-shadow:0 5px 18px rgba(18,59,112,.035)!important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{
  gap:6px!important;padding:5px!important;background:#EAF1F8!important;border:0!important;border-radius:13px!important
}
[data-testid="stTabs"] button[role="tab"]{
  border:0!important;border-radius:9px!important;padding:.62rem .95rem!important;
  color:#60758C!important;font-weight:680!important;transition:background .16s ease,color .16s ease!important
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  background:#FFFFFF!important;color:var(--gh-navy)!important;box-shadow:0 2px 8px rgba(18,59,112,.09)!important
}
.stButton>button,.stDownloadButton>button{
  min-height:2.55rem!important;border-radius:11px!important;font-weight:700!important;
  border:1px solid #D5E4F3!important;background:#F1F6FC!important;color:var(--gh-navy)!important;
  transition:transform .16s ease,box-shadow .16s ease,background .16s ease!important
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,#2878D0,#1F5FA8)!important;color:#FFFFFF!important;border:0!important;
  box-shadow:0 7px 18px rgba(40,120,208,.19)!important
}
.stButton>button:hover,.stDownloadButton>button:hover{
  transform:translateY(-1px)!important;box-shadow:0 8px 19px rgba(18,59,112,.12)!important;border-color:#BFD6EE!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1F6CBF,#174F91)!important;color:#FFFFFF!important
}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,[data-baseweb="select"]>div{
  border-radius:10px!important;border-color:#D9E4EF!important;background:#FFFFFF!important
}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus,[data-testid="stNumberInput"] input:focus{
  border-color:var(--gh-blue)!important;box-shadow:0 0 0 3px rgba(40,120,208,.12)!important
}
div[data-testid="stExpander"],[data-testid="stForm"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:14px!important
}
.notice,.callout{
  border:1px solid #D7E7F7!important;background:#EEF6FF!important;color:#31516F!important;border-radius:13px!important
}
.footer{border-top:1px solid var(--gh-line)!important;color:var(--gh-muted)!important}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(40,120,208,.30)!important;outline-offset:2px}
@media(max-width:900px){
  .block-container{padding-left:1rem!important;padding-right:1rem!important}
  .hero{padding:1.55rem!important;border-radius:18px!important}
}
@media(max-width:600px){
  .block-container{padding-top:.8rem!important}
  .hero h1{font-size:1.95rem!important}
  .section-title{font-size:1.2rem!important}
  [data-testid="stMetric"]{padding:11px!important}
  [data-testid="stTabs"] [data-baseweb="tab-list"]{overflow-x:auto!important}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* Accessibility contrast repair: keep every label readable on the light workspace. */
:root{
  --gh-ink:#1f2f43;
  --gh-muted:#53657a;
  --gh-subtle:#5d6f83;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  color:#26384d!important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{
  color:#53657a!important;
  opacity:1!important;
  filter:none!important;
}
[data-testid="stSidebar"]{
  background:#ffffff!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stNumberInput"] label,
[data-testid="stSidebar"] [data-testid="stSelectbox"] label,
[data-testid="stSidebar"] [data-testid="stTextInput"] label{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-copy strong{
  color:#123b70!important;
}
[data-testid="stSidebar"] .product-copy span{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-index{
  color:#2878d0!important;
}
[data-testid="stSidebar"] .product-mark{
  color:#ffffff!important;
}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#ffffff!important;
  border-color:#d6e1ec!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *{
  color:#26384d!important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
}
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] textarea::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
/* Primary actions always use white text on a saturated blue surface. */
.stButton>button[kind="primary"],
.stButton>button[data-testid*="primary"],
.stFormSubmitButton>button[kind="primary"],
.stFormSubmitButton>button[data-testid*="primary"],
[data-testid="stBaseButton-primary"],
button[data-testid*="BaseButton-primary"],
[data-testid="stSidebar"] .stButton>button[kind="primary"],
[data-testid="stSidebar"] .stButton>button[data-testid*="primary"]{
  background:linear-gradient(110deg,#2878d0,#174f91)!important;
  color:#ffffff!important;
  -webkit-text-fill-color:#ffffff!important;
  border:1px solid transparent!important;
  font-weight:750!important;
}
.stButton>button[kind="primary"] *,
.stButton>button[data-testid*="primary"] *,
.stFormSubmitButton>button[kind="primary"] *,
[data-testid="stBaseButton-primary"] *,
button[data-testid*="BaseButton-primary"] *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
.stButton>button[kind="primary"]:hover,
.stButton>button[data-testid*="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1f6bbd,#123f78)!important;
  color:#ffffff!important;
}
/* Secondary buttons remain pale with dark, readable labels. */
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]),
.stDownloadButton>button,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]){
  color:#23466b!important;
  -webkit-text-fill-color:#23466b!important;
}
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]) *,
.stDownloadButton>button *,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]) *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
/* Form values, placeholders, dropdowns, radios and checkboxes. */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-baseweb="select"]>div{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
  opacity:1!important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stNumberInput"] input::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label,
[data-testid="stSlider"] label,
[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,
[data-testid="stTextArea"] label{
  color:#33465c!important;
  opacity:1!important;
}
/* Tables and dataframe cells use dark text on light surfaces. */
[data-testid="stDataFrame"],
[data-testid="stTable"]{
  color:#26384d!important;
  --gdg-text-dark:#26384d;
  --gdg-text-medium:#53657a;
  --gdg-bg-cell:#ffffff;
  --gdg-bg-header:#edf3f9;
  --gdg-accent-color:#2878d0;
}
/* Alerts, expanders and code blocks have explicit foreground colours. */
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *{
  color:#26384d!important;
}
[data-testid="stCode"] pre,
[data-testid="stCode"] code{
  color:#e7eff8!important;
}
[data-testid="stMarkdownContainer"] a{
  color:#1f65ad!important;
  text-decoration-color:rgba(31,101,173,.45);
}
[data-testid="stMarkdownContainer"] a:hover{
  color:#12477f!important;
}
[data-testid="stTabs"] button[role="tab"]{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  color:#123b70!important;
}


/* Final portfolio accessibility layer: explicit light-surface contrast for Streamlit widgets. */
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { color: #26384D !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] blockquote,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] *,
[data-testid="stMain"] label { color: #33465C !important; opacity: 1 !important; }
[data-testid="stMain"] .hero h1,
[data-testid="stMain"] .hero h2,
[data-testid="stMain"] .hero h3,
[data-testid="stMain"] .hero p,
[data-testid="stMain"] .hero span,
[data-testid="stMain"] .hero strong,
[data-testid="stMain"] .hero small,
[data-testid="stMain"] .hero li { color: #FFFFFF !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #FFFFFF !important; color: #26384D !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: #33465C !important; opacity: 1 !important; }
[data-baseweb="select"] > div { background: #FFFFFF !important; color: #26384D !important; border-color: #D6E1EC !important; }
[data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"],
[data-baseweb="select"] span,
[data-baseweb="select"] div { color: #26384D !important; -webkit-text-fill-color: #26384D !important; opacity: 1 !important; }
[data-baseweb="select"] svg { fill: #53657A !important; color: #53657A !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"] {
  background: #FFFFFF !important; color: #26384D !important;
}
[role="option"], [role="listbox"] [role="option"] {
  background: #FFFFFF !important; color: #26384D !important;
  -webkit-text-fill-color: #26384D !important; opacity: 1 !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"], [role="option"][data-highlighted="true"] {
  background: #EAF3FF !important; color: #123B70 !important; -webkit-text-fill-color: #123B70 !important;
}
[role="option"] * { color: inherit !important; -webkit-text-fill-color: inherit !important; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input {
  background: #FFFFFF !important; color: #26384D !important;
  -webkit-text-fill-color: #26384D !important; border-color: #D6E1EC !important;
}
[data-testid="stTextInput"] input::placeholder, [data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
  color: #718096 !important; -webkit-text-fill-color: #718096 !important; opacity: 1 !important;
}
[data-testid="stAlert"], [data-testid="stAlert"] > div {
  background: #EEF6FF !important; color: #24425E !important; border-color: #CFE0F2 !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] p, [data-testid="stAlert"] span {
  color: #24425E !important; -webkit-text-fill-color: #24425E !important; opacity: 1 !important;
}
.notice, .callout { background: #EEF6FF !important; color: #31516F !important; border: 1px solid #D7E7F7 !important; }
.notice *, .callout * { color: #31516F !important; opacity: 1 !important; }
[data-testid="stExpander"], [data-testid="stExpander"] details, [data-testid="stForm"] {
  background: #FFFFFF !important; color: #26384D !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #26384D !important; opacity: 1 !important; }
.stButton > button[kind="primary"], .stButton > button[data-testid*="primary"],
.stFormSubmitButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: #2878D0 !important; color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important; border-color: #2878D0 !important;
}
.stButton > button:not([kind="primary"]), .stDownloadButton > button,
.stFormSubmitButton > button:not([kind="primary"]) {
  background: #F1F6FC !important; color: #23466B !important;
  -webkit-text-fill-color: #23466B !important; border-color: #D5E4F3 !important;
}
.stButton > button:disabled, .stDownloadButton > button:disabled {
  background: #F1F4F7 !important; color: #718096 !important; -webkit-text-fill-color: #718096 !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  --gdg-text-dark: #26384D; --gdg-text-medium: #53657A; --gdg-bg-cell: #FFFFFF;
  --gdg-bg-header: #EDF3F9; --gdg-accent-color: #2878D0;
}


/* Portfolio-wide accessibility repair: explicit contrast for Streamlit and BaseWeb widgets. */
:root {
  color-scheme: light;
  --portfolio-ink: #26384D;
  --portfolio-muted: #53657A;
  --portfolio-surface: #FFFFFF;
  --portfolio-border: #D9E4EF;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .stApp {
  color: var(--portfolio-ink) !important;
}
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
label {
  color: var(--portfolio-ink) !important;
  opacity: 1 !important;
}
/* Branded hero panels intentionally retain white text on dark gradients. */
.hero, .hero * { color: #FFFFFF; }
.hero p { color: #E5EFFA !important; }
.hero .eyebrow { color: #F8D99F !important; }
/* Light sidebar: readable labels, captions, radio items and controls. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: var(--portfolio-ink) !important;
  opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: var(--portfolio-muted) !important;
}
[data-testid="stSidebar"] .product-copy strong { color: #123B70 !important; }
[data-testid="stSidebar"] .product-copy span { color: #53657A !important; }
[data-testid="stSidebar"] .product-index { color: #2878D0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #33465C !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: #123B70 !important; }
/* Select boxes: selected value, placeholder, clear icon and dropdown options. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
  border-color: var(--portfolio-border) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] *,
[data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"] {
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
ul[role="listbox"] {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
}
[data-baseweb="popover"] *,
[data-baseweb="menu"] *,
[role="listbox"] *,
[role="option"] {
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background: #EAF3FF !important;
  color: #123B70 !important;
}
/* Text inputs, numeric inputs, text areas and placeholders. */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
  border-color: var(--portfolio-border) !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
  color: #718096 !important;
  -webkit-text-fill-color: #718096 !important;
  opacity: 1 !important;
}
/* Native Streamlit alerts: light backgrounds with readable text. */
[data-testid="stAlert"] {
  background: #EEF6FF !important;
  border: 1px solid #CFE0F2 !important;
  color: #294967 !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
  color: #294967 !important;
  -webkit-text-fill-color: #294967 !important;
  opacity: 1 !important;
}
/* Explicit light notice/callout surfaces. */
.notice, .callout {
  background: #EEF6FF !important;
  color: #294967 !important;
  border: 1px solid #CFE0F2 !important;
}
.notice *, .callout * { color: #294967 !important; }
/* Buttons pair a defined surface with a readable foreground. */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
  background: #F1F6FC !important;
  color: #123B70 !important;
  -webkit-text-fill-color: #123B70 !important;
  border: 1px solid #D5E4F3 !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid*="primary"],
.stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: #2878D0 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border-color: #2878D0 !important;
}
.stButton > button:disabled,
.stDownloadButton > button:disabled {
  background: #F1F4F7 !important;
  color: #7A8796 !important;
  -webkit-text-fill-color: #7A8796 !important;
}
/* Expanders and tabs remain legible in every state. */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stTabs"] button[role="tab"] {
  color: #33465C !important;
  opacity: 1 !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: #123B70 !important;
}
/* Data grids use the light palette. */
[data-testid="stDataFrame"], [data-testid="stTable"] {
  --gdg-text-dark: #26384D;
  --gdg-text-medium: #53657A;
  --gdg-bg-cell: #FFFFFF;
  --gdg-bg-header: #EDF3F9;
  --gdg-accent-color: #2878D0;
}
/* Code remains intentionally dark, with light text. */
[data-testid="stCode"] pre, [data-testid="stCode"] code {
  background: #14243A !important;
  color: #E7EFF8 !important;
}

</style>
    """,
    unsafe_allow_html=True,
)


def section(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',
        unsafe_allow_html=True,
    )


def style_chart(fig, height: int = 360):
    fig.update_layout(
        template="portfolio_modern",
        height=height,
        margin=dict(l=12, r=12, t=54, b=12),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif", color="#53647a", size=12),
        title=dict(font=dict(size=14, color="#1d2c43"), x=.02, xanchor="left"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e6ebf2")
    fig.update_yaxes(gridcolor="#edf1f6", zeroline=False)
    return fig


@st.cache_data
def load_artifacts():
    # Keep the public demo lightweight: the full synthetic dataset is reproducibly
    # generated in memory when the raw CSV is not committed to the repository.
    data = load_dataset(DATA_PATH) if DATA_PATH.exists() else generate_synthetic_data(8_000, seed=42)
    predictions_path = PREDICTIONS_PATH if PREDICTIONS_PATH.exists() else OUTPUTS / "test_predictions.csv"
    predictions = pd.read_csv(predictions_path)
    comparison = pd.read_csv(OUTPUTS / "model_comparison.csv")
    importance = pd.read_csv(OUTPUTS / "permutation_importance.csv")
    inference = pd.read_csv(OUTPUTS / "adjusted_logistic_regression.csv")
    fairness = pd.read_csv(OUTPUTS / "subgroup_performance.csv")
    summary = json.loads((OUTPUTS / "run_summary.json").read_text(encoding="utf-8"))
    return data, predictions, comparison, importance, inference, fairness, summary


required_outputs = [
    OUTPUTS / "run_summary.json",
    OUTPUTS / "model_comparison.csv",
    OUTPUTS / "permutation_importance.csv",
    OUTPUTS / "adjusted_logistic_regression.csv",
    OUTPUTS / "subgroup_performance.csv",
]
if not all(path.exists() for path in required_outputs) or not (
    PREDICTIONS_PATH.exists() or (OUTPUTS / "test_predictions.csv").exists()
):
    st.error("Project outputs are missing. Run `python -m src.run_pipeline` from the repository root first.")
    st.stop()

data, predictions, comparison, importance, inference, fairness, summary = load_artifacts()

with st.sidebar:
    st.markdown(
        """<div class="product-brand"><div class="product-mark">◉</div><div class="product-copy"><strong>ANALYTICS LAB</strong><span>PREDICTIVE INTELLIGENCE</span></div><div class="product-index">02</div></div>""",
        unsafe_allow_html=True,
    )
    st.caption("Customer retention intelligence")
    st.divider()
    st.markdown("**RISK EXPLORER**")
    selected_model_name = summary["best_model_selected_on_validation_pr_auc"]
    selected_threshold = float(
        comparison.loc[comparison["model"] == selected_model_name, "decision_threshold"].iloc[0]
    )
    threshold = st.slider("Churn probability threshold", 0.05, 0.80, selected_threshold, 0.01)
    st.caption("Adjust the threshold to explore the trade-off between catching churners and raising false alerts.")
    st.divider()
    st.divider()
    st.markdown("### WORKSPACE NAVIGATION")
    page = st.radio(
        "Navigate",
        ["Executive overview", "Model performance", "Churn drivers", "Risk explorer", "Fairness audit", "Research & exports"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("MODEL CONTEXT")
    st.markdown(f"**{selected_model_name}**")
    st.caption(f"Validation-selected threshold · {selected_threshold:.1%}")
    st.progress(float(min(max(threshold, 0.05), 0.80) / 0.80), text=f"Exploratory threshold · {threshold:.0%}")
    st.divider()
    st.markdown("**PROJECT RESOURCES**")
    st.markdown("[GitHub repository ↗](https://github.com/trevorsixey-svg/data-analytics-predictive-modelling)")
    st.markdown("[Technical documentation ↗](https://github.com/trevorsixey-svg/data-analytics-predictive-modelling/tree/main/docs)")

predictions = predictions.merge(
    data.drop(columns=["churn_90d"]),
    on="customer_id",
    how="left",
    validate="one_to_one",
)
predictions["risk_at_selected_threshold"] = (predictions["predicted_probability"] >= threshold).astype(int)

st.markdown(
    """<div class="product-topbar">
      <div class="product-topbar__left">
        <span class="product-topbar__mark">◉</span>
        <span class="product-topbar__identity">
          <strong>ANALYTICS LAB</strong>
          <small>PREDICTIVE INTELLIGENCE</small>
        </span>
      </div>
      <div class="product-topbar__right">
        <span class="product-topbar__tag"><span class="product-topbar__dot"></span> INTERACTIVE WORKSPACE</span>
        <span class="product-topbar__index">PORTFOLIO / 02 OF 10</span>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">ADVANCED DATA ANALYTICS · PORTFOLIO CASE STUDY</div>
      <h1>Customer Churn<br>Predictive Intelligence</h1>
      <p>An end-to-end analytical workflow combining exploratory analysis, adjusted statistical inference,
      temporal machine learning, model diagnostics and actionable risk exploration.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-kicker">PORTFOLIO SNAPSHOT</div><div class="section-title">Business and model overview</div><div class="section-copy">Synthetic subscription customer data · 90-day churn outcome · chronological holdout evaluation</div>',
    unsafe_allow_html=True,
)

selected_model_name = summary["best_model_selected_on_validation_pr_auc"]
selected_row = comparison[comparison["model"] == selected_model_name].iloc[0]
metrics = st.columns(4)
metrics[0].metric("Customers", f"{len(data):,}")
metrics[1].metric("Churn rate", f"{data['churn_90d'].mean():.1%}")
metrics[2].metric("Test PR-AUC", f"{selected_row['test_pr_auc']:.3f}")
metrics[3].metric("Test ROC-AUC", f"{selected_row['test_roc_auc']:.3f}")
st.caption(f"Validation-selected model: **{selected_model_name}**")

st.markdown(
    '<div class="notice"><strong>Responsible-use note:</strong> This is a synthetic portfolio demonstration. Predictive associations are not causal effects. A probability score is not a decision; any real retention intervention requires validation, fairness assessment and human oversight.</div>',
    unsafe_allow_html=True,
)

if page == "Executive overview":
    section("01 / EXPLORE", "Customer and churn patterns", "Understand the composition of the synthetic customer population and how churn varies across observable groups.")
    left, right = st.columns(2)
    with left:
        contract = data.groupby("contract_type", as_index=False)["churn_90d"].agg(churn_rate="mean", customers="count")
        fig = px.bar(contract, x="contract_type", y="churn_rate", text=contract["churn_rate"].map(lambda x: f"{x:.1%}"), color="contract_type", title="Observed 90-day churn by contract", color_discrete_sequence=["#315b91", "#16877f", "#d79b3b"])
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%", xaxis_title="Contract type", yaxis_title="Churn rate")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with right:
        monthly = data.assign(snapshot_month=data["snapshot_date"].dt.to_period("M").astype(str)).groupby("snapshot_month", as_index=False)["churn_90d"].mean()
        fig = px.line(monthly, x="snapshot_month", y="churn_90d", markers=True, title="Monthly churn pattern", color_discrete_sequence=["#16877f"])
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Snapshot month", yaxis_title="Churn rate")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    segment = data.groupby("customer_segment", as_index=False)["churn_90d"].agg(churn_rate="mean", customers="count")
    fig = px.bar(segment, x="customer_segment", y="churn_rate", color="customer_segment", title="Churn by customer segment", color_discrete_sequence=["#315b91", "#16877f", "#d79b3b"])
    fig.update_layout(showlegend=False, yaxis_tickformat=".0%", xaxis_title="Customer segment", yaxis_title="Churn rate")
    st.plotly_chart(style_chart(fig, 320), use_container_width=True)

elif page == "Model performance":
    section("02 / VALIDATE", "Predictive model performance", "Models are trained on earlier snapshots, selected on a later validation period and evaluated on the final future holdout.")
    st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    with left:
        fig = px.bar(comparison, x="model", y="test_pr_auc", color="model", title="Test precision–recall performance", color_discrete_sequence=["#315b91", "#16877f", "#d79b3b"])
        fig.update_layout(showlegend=False, xaxis_title="Model", yaxis_title="Average precision")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with right:
        fig = px.bar(comparison, x="model", y="test_roc_auc", color="model", title="Test ROC-AUC", color_discrete_sequence=["#315b91", "#16877f", "#d79b3b"])
        fig.update_layout(showlegend=False, xaxis_title="Model", yaxis_title="ROC-AUC")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    st.markdown("#### Selected-model diagnostics on the final temporal test partition")
    selected_model_name = summary["best_model_selected_on_validation_pr_auc"]
    probability = predictions["predicted_probability"]
    fpr, tpr, _ = roc_curve(predictions["churn_90d"], probability)
    precision, recall, _ = precision_recall_curve(predictions["churn_90d"], probability)
    observed, predicted = calibration_curve(
        predictions["churn_90d"], probability, n_bins=10, strategy="quantile"
    )

    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines", name=selected_model_name,
        line=dict(color="#315b91", width=3),
    ))
    roc_fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
        line=dict(dash="dash", color="#8b9bb0"),
    ))
    roc_fig.update_layout(
        title="ROC curve", xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )

    pr_fig = go.Figure()
    pr_fig.add_trace(go.Scatter(
        x=recall, y=precision, mode="lines", name=selected_model_name,
        line=dict(color="#16877f", width=3),
    ))
    pr_fig.update_layout(
        title="Precision–recall curve", xaxis_title="Recall",
        yaxis_title="Precision",
    )

    calibration_fig = go.Figure()
    calibration_fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Ideal calibration",
        line=dict(dash="dash", color="#8b9bb0"),
    ))
    calibration_fig.add_trace(go.Scatter(
        x=predicted, y=observed, mode="lines+markers",
        name=selected_model_name, line=dict(color="#d79b3b", width=3),
    ))
    calibration_fig.update_layout(
        title="Calibration curve", xaxis_title="Mean predicted probability",
        yaxis_title="Observed event rate",
    )

    curve_columns = st.columns(3)
    curve_columns[0].plotly_chart(style_chart(roc_fig, 330), use_container_width=True)
    curve_columns[1].plotly_chart(style_chart(pr_fig, 330), use_container_width=True)
    curve_columns[2].plotly_chart(style_chart(calibration_fig, 330), use_container_width=True)

elif page == "Churn drivers":
    section("03 / EXPLAIN", "Adjusted churn associations", "Binomial GLM with explanatory variables and prespecified customer, account and acquisition controls. HC3 robust standard errors.")
    display = inference.copy()
    group = st.selectbox("Show terms", ["Explanatory variable", "Control", "All terms"], index=0)
    if group != "All terms":
        display = display[display["term_type"] == group]
    st.dataframe(display[["term", "term_type", "odds_ratio", "ci_lower_odds_ratio", "ci_upper_odds_ratio", "p_value", "significance"]].round(4), use_container_width=True, hide_index=True)
    importance_plot = importance.sort_values("importance_mean", ascending=True)
    importance_fig = px.bar(
        importance_plot,
        x="importance_mean",
        y="feature",
        error_x="importance_std",
        orientation="h",
        title="Validation-set permutation importance (average precision)",
        color_discrete_sequence=["#315b91"],
    )
    importance_fig.update_layout(xaxis_title="Mean decrease in average precision", yaxis_title="Feature")
    st.plotly_chart(style_chart(importance_fig, 460), use_container_width=True)
    st.caption("Odds ratios are adjusted associations in synthetic data, not causal effects. Permutation importance describes predictive contribution and is not a causal ranking.")

elif page == "Risk explorer":
    section(
        "04 / PRIORITISE",
        "Customer risk investigation workspace",
        "Filter the held-out cohort, inspect threshold performance and simulate a constrained review queue without refitting or changing the validation-selected model.",
    )
    filter_columns = st.columns(3)
    with filter_columns[0]:
        contract_filter = st.multiselect(
            "Contract type",
            sorted(predictions["contract_type"].dropna().unique().tolist()),
            placeholder="All contract types",
        )
    with filter_columns[1]:
        segment_filter = st.multiselect(
            "Customer segment",
            sorted(predictions["customer_segment"].dropna().unique().tolist()),
            placeholder="All customer segments",
        )
    with filter_columns[2]:
        region_filter = st.multiselect(
            "Region",
            sorted(predictions["region"].dropna().unique().tolist()),
            placeholder="All regions",
        )
    customer_search = st.text_input("Customer ID search", placeholder="Enter all or part of a customer ID")

    cohort = predictions.copy()
    if contract_filter:
        cohort = cohort[cohort["contract_type"].isin(contract_filter)]
    if segment_filter:
        cohort = cohort[cohort["customer_segment"].isin(segment_filter)]
    if region_filter:
        cohort = cohort[cohort["region"].isin(region_filter)]
    if customer_search.strip():
        cohort = cohort[
            cohort["customer_id"].astype(str).str.contains(customer_search.strip(), case=False, na=False)
        ]

    if cohort.empty:
        st.info("No test-set customers match the selected filters. Broaden the cohort filters to continue.")
    else:
        flagged = cohort[cohort["risk_at_selected_threshold"] == 1].sort_values(
            "predicted_probability", ascending=False
        )
        y_true = cohort["churn_90d"].astype(int)
        y_pred = cohort["risk_at_selected_threshold"].astype(int)
        true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
        false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
        true_negative = int(((y_true == 0) & (y_pred == 0)).sum())
        false_negative = int(((y_true == 1) & (y_pred == 0)).sum())
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        specificity = true_negative / max(true_negative + false_positive, 1)

        risk_metrics = st.columns(6)
        risk_metrics[0].metric("Cohort size", f"{len(cohort):,}")
        risk_metrics[1].metric("Customers flagged", f"{len(flagged):,}")
        risk_metrics[2].metric("Flagged share", f"{len(flagged) / len(cohort):.1%}")
        risk_metrics[3].metric("Precision", f"{precision:.1%}")
        risk_metrics[4].metric("Recall", f"{recall:.1%}")
        risk_metrics[5].metric("Specificity", f"{specificity:.1%}")

        st.caption(
            f"Exploratory threshold: {threshold:.1%} · TP {true_positive:,} · FP {false_positive:,} · "
            f"TN {true_negative:,} · FN {false_negative:,}. These are held-out synthetic test results."
        )

        diagnostic_left, diagnostic_right = st.columns([1.15, 0.85])
        with diagnostic_left:
            probability_chart = px.histogram(
                cohort,
                x="predicted_probability",
                color="churn_90d",
                nbins=24,
                barmode="overlay",
                opacity=0.72,
                color_discrete_map={0: "#315b91", 1: "#d79b3b"},
                title="Predicted risk distribution by observed outcome",
                labels={"predicted_probability": "Predicted churn probability", "churn_90d": "Observed 90-day churn"},
            )
            probability_chart.add_vline(
                x=threshold,
                line_dash="dash",
                line_color="#16877f",
                annotation_text=f"Threshold {threshold:.0%}",
            )
            probability_chart.update_layout(xaxis_tickformat=".0%", xaxis_title="Predicted probability")
            st.plotly_chart(style_chart(probability_chart, 340), use_container_width=True)
        with diagnostic_right:
            confusion = pd.DataFrame(
                [[true_negative, false_positive], [false_negative, true_positive]],
                index=["Observed retained", "Observed churned"],
                columns=["Predicted not flagged", "Predicted flagged"],
            )
            st.markdown("#### Threshold confusion matrix")
            st.dataframe(confusion, use_container_width=True)
            st.caption("A flagged customer is a candidate for review, not a confirmed churn outcome.")

        st.markdown("### Review-capacity simulator")
        max_capacity = max(1, min(500, len(cohort)))
        default_capacity = min(100, max_capacity)
        capacity = st.slider(
            "Maximum customers available for a retention review",
            min_value=1,
            max_value=max_capacity,
            value=default_capacity,
            step=1 if max_capacity < 25 else 5,
        )
        capacity_queue = cohort.nlargest(capacity, "predicted_probability").copy()
        capacity_true_positives = int(capacity_queue["churn_90d"].sum())
        capacity_precision = float(capacity_queue["churn_90d"].mean())
        total_churners = int(cohort["churn_90d"].sum())
        capacity_recall = capacity_true_positives / max(total_churners, 1)
        capacity_metrics = st.columns(4)
        capacity_metrics[0].metric("Review slots", f"{capacity:,}")
        capacity_metrics[1].metric("Churners captured", f"{capacity_true_positives:,}")
        capacity_metrics[2].metric("Precision at capacity", f"{capacity_precision:.1%}")
        capacity_metrics[3].metric("Share of churners captured", f"{capacity_recall:.1%}")
        st.caption(
            "Capacity-based ranking selects the highest model probabilities within the filtered cohort. "
            "It is a workload scenario, not an intervention-effect estimate."
        )

        st.markdown("### Highest-priority customers")
        display_columns = [
            "customer_id", "snapshot_date", "contract_type", "customer_segment", "region",
            "tenure_months", "monthly_charges", "predicted_probability",
            "risk_at_selected_threshold", "churn_90d",
        ]
        st.dataframe(
            flagged[display_columns].head(100).round(3),
            use_container_width=True,
            hide_index=True,
        )
        export_left, export_right = st.columns(2)
        export_left.download_button(
            "Download filtered cohort scores (CSV)",
            cohort.to_csv(index=False).encode("utf-8-sig"),
            "customer_churn_filtered_test_scores.csv",
            "text/csv",
            use_container_width=True,
        )
        export_right.download_button(
            "Download capacity-based review queue (CSV)",
            capacity_queue[display_columns].to_csv(index=False).encode("utf-8-sig"),
            "customer_churn_capacity_review_queue.csv",
            "text/csv",
            use_container_width=True,
        )
        st.markdown(
            '<div class="notice"><strong>Responsible-use boundary:</strong> These predictions are evaluated on a synthetic future holdout. '
            "They do not establish why a customer may churn or whether a retention intervention will work. "
            "Use validated customer context and human review before taking action.</div>",
            unsafe_allow_html=True,
        )


elif page == "Fairness audit":
    section("05 / AUDIT", "Subgroup performance screening", "Compare selected-model performance across synthetic age bands, regions, customer segments and contract types.")
    st.warning("These are descriptive screening metrics, not a fairness certification. Interpret differences with sample sizes, uncertainty, base rates and the synthetic data-generating process in mind.")
    dimension = st.selectbox("Subgroup dimension", sorted(fairness["group_dimension"].unique()))
    subgroup = fairness[fairness["group_dimension"] == dimension].copy()
    st.dataframe(subgroup.round(3), use_container_width=True, hide_index=True)
    fig = px.bar(subgroup, x="group", y="recall", color="group", title=f"Recall by {dimension}", color_discrete_sequence=["#315b91", "#16877f", "#d79b3b", "#8b9bb0"])
    fig.update_layout(showlegend=False, xaxis_title=dimension.replace("_", " ").title(), yaxis_title="Recall")
    st.plotly_chart(style_chart(fig, 320), use_container_width=True)
    st.download_button("Download subgroup screening metrics", fairness.to_csv(index=False).encode("utf-8-sig"), "subgroup_performance.csv", "text/csv")

else:
    section("06 / DOCUMENT", "Reproducibility and responsible use", "Review the split strategy, model selection process, limitations and generated analysis report.")
    split = summary["temporal_splits"]
    split_frame = pd.DataFrame([
        {"partition": name.title(), "rows": values["rows"], "start": values["start"], "end": values["end"], "churn_rate": values["churn_rate"]}
        for name, values in split.items()
    ])
    st.dataframe(split_frame, use_container_width=True, hide_index=True)
    report_text = (OUTPUTS / "analysis_report.md").read_text(encoding="utf-8")
    st.markdown(report_text)
    st.download_button("Download generated analysis report", report_text, "analysis_report.md", "text/markdown")
    st.download_button("Download adjusted regression results", (OUTPUTS / "adjusted_logistic_regression.csv").read_bytes(), "adjusted_logistic_regression.csv", "text/csv")

st.markdown(
    '<div class="footer"><strong>Customer Churn Predictive Intelligence</strong> · Portfolio project v1.0.0<br>Synthetic data only · Temporal holdout evaluation · Associations are not causal effects</div>',
    unsafe_allow_html=True,
)
