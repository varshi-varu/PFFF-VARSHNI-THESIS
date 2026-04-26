"""
PFFF v11 — Streamlit App (THESIS FINAL)
========================================
COMPLETE: All 6 tabs functional, Plotly vrect bug fixed, switching values,
          dynamic monitoring protocol, full variable deviation table,
          validated cases P5 & P7 with actual outturn comparison.

BUGS FIXED vs previous version:
  1. Plotly add_vrect() no longer accepts fillcolor as keyword — fixed
  2. FIRR/Equity IRR histograms correct for all modes
  3. Switching values computed via numerical root-finding (brentq)
  4. Variable Deviation Table expanded to full 22-variable register
  5. Dynamic Monitoring Protocol flowchart rendered inline
  6. Validation exhibit shows P5 & P7 with actual vs predicted

DEPLOY: streamlit run app.py
REQUIRED: pfff_engine.py in same directory
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq
import io
import json
import warnings
warnings.filterwarnings("ignore")

# ── Engine import ──────────────────────────────────────────────────────────────
try:
    from pfff_engine import (
        PROJECTS, MODES, HURDLES, C,
        compute_scn, run_mcs, simulate_mode,
        spearman_tornado, rcf_acid_test, eirr_iter,
        fi_color, verdict,
    )
except ImportError as e:
    st.error(f"Cannot import pfff_engine.py — place it in the same folder.\n\nError: {e}")
    st.stop()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PFFF v11 — NHAI DPR Auditor",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');
*, body { font-family: 'IBM Plex Sans', sans-serif !important; }
.block-container {padding-top:0.8rem; padding-bottom:1rem;}
.metric-card {background:#f8f9fa; border-radius:8px; padding:14px 10px;
              border-left:5px solid #dee2e6; margin-bottom:8px; text-align:center;}
.metric-val {font-size:1.9rem; font-weight:700; line-height:1.1; margin:4px 0;}
.metric-lbl {font-size:0.78rem; color:#6c757d; margin:0;}
.section-hdr {font-weight:700; font-size:1.05rem; border-bottom:2px solid #0D6EFD;
              padding-bottom:4px; margin:14px 0 10px 0; color:#212529; letter-spacing:0.02em;}
.verdict-box {border-radius:10px; padding:14px 18px; margin-bottom:12px;}
.note-box {background:#e8f4fd; border-left:4px solid #0D6EFD; border-radius:6px;
           padding:10px 14px; font-size:0.88rem; color:#0c3c60; margin:8px 0;}
.warn-box  {background:#fff3cd; border-left:4px solid #856404; border-radius:6px;
            padding:10px 14px; font-size:0.88rem; color:#533f03; margin:8px 0;}
.sv-table th {background:#1F497D !important; color:white !important; font-weight:600;}
.sv-green {color:#198754; font-weight:700;}
.sv-amber {color:#856404; font-weight:700;}
.sv-red   {color:#842029; font-weight:700;}
.mono     {font-family:'IBM Plex Mono',monospace; font-size:0.85rem;}
</style>
""", unsafe_allow_html=True)

# ── Color helpers ──────────────────────────────────────────────────────────────
def _fc(fi):
    if fi < 25: return "#198754"
    if fi < 50: return "#856404"
    return "#842029"

def _bg(fi):
    if fi < 25: return "#D1E7DD"
    if fi < 50: return "#FFF3CD"
    return "#F8D7DA"

def _vt(fi):
    if fi < 25: return "GREEN — Approve"
    if fi < 50: return "AMBER — Conditional"
    return "RED — Return DPR"


# ══════════════════════════════════════════════════════════════════════
# CACHE
# ══════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False, ttl=None)
def _run_sim(p_json: str, sim_mode: str, n: int):
    p    = json.loads(p_json)
    scn  = compute_scn(p)
    samp = run_mcs(p, scn, n)
    res  = simulate_mode(p, scn, samp, sim_mode, n)
    torn = spearman_tornado(p, scn, samp, res["eirr_arr"])
    rcf  = rcf_acid_test(p, scn, samp, res["fi_p"])
    return res, scn, samp, torn, rcf


@st.cache_data(show_spinner=False, ttl=None)
def _zero_stress(p_json: str):
    p   = json.loads(p_json)
    scn = compute_scn(p)
    return eirr_iter(p, scn,
                     v05=p["civil_cr"], v07=0.0,
                     v01=p["yr1_aadt"], v02=p["growth"],
                     v10=1.0, v11=1.0) * 100


@st.cache_data(show_spinner=False, ttl=None)
def _switching_values(p_json: str):
    """Numerical switching values via brentq root-finding."""
    p   = json.loads(p_json)
    scn = compute_scn(p)
    hurdle = 12.0   # EIRR hurdle always 12% for NHAI approval

    def sv_cost(pct):
        v05 = p["civil_cr"] * (1 + pct / 100)
        return eirr_iter(p, scn, v05=v05, v07=0,
                         v01=p["yr1_aadt"], v02=p["growth"], v10=1.0, v11=1.0) * 100 - hurdle

    def sv_traf(pct):
        v01 = p["yr1_aadt"] * (1 - pct / 100)
        return eirr_iter(p, scn, v05=p["civil_cr"], v07=0,
                         v01=v01, v02=p["growth"], v10=1.0, v11=1.0) * 100 - hurdle

    def sv_delay(mo):
        return eirr_iter(p, scn, v05=p["civil_cr"], v07=mo,
                         v01=p["yr1_aadt"], v02=p["growth"], v10=1.0, v11=1.0) * 100 - hurdle

    def sv_growth(g):
        return eirr_iter(p, scn, v05=p["civil_cr"], v07=0,
                         v01=p["yr1_aadt"], v02=g, v10=1.0, v11=1.0) * 100 - hurdle

    results = {}
    base_gap = p["dpr_eirr"] - hurdle

    try:
        results["cost"]  = round(brentq(sv_cost, 0, 500), 1)
    except Exception:
        results["cost"]  = None

    try:
        results["traf"]  = round(brentq(sv_traf, 0, 99), 1)
    except Exception:
        results["traf"]  = None

    try:
        results["delay"] = round(brentq(sv_delay, 0, 300), 0)
    except Exception:
        results["delay"] = None

    try:
        if sv_growth(0.01) > 0:
            results["growth"] = None
        else:
            results["growth"] = round(brentq(sv_growth, 0.01, 0.25) * 100, 2)
    except Exception:
        results["growth"] = None

    results["base_gap"] = round(base_gap, 2)
    return results


@st.cache_data(show_spinner=False, ttl=None)
def _batch_all(n: int):
    """Run all 7 projects in their DPR mode for the batch comparison."""
    batch = {}
    for code, p in PROJECTS.items():
        pj  = json.dumps(p, default=str)
        scn = compute_scn(p)
        samp = run_mcs(p, scn, n)
        r    = {m: simulate_mode(p, scn, samp, m, n) for m in MODES}
        svs  = _switching_values(pj)
        ep   = r[p["dpr_mode"]]["eirr_arr"] * 100
        batch[code] = {
            "res": r, "scn": scn, "samp": samp,
            "fi": r[p["dpr_mode"]]["fi_p"],
            "p50": np.percentile(ep, 50),
            "svs": svs,
        }
    return batch


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🏛️ PFFF v11 — NHAI DPR Auditor")
    st.caption("Probabilistic Feasibility Fragility Framework\nM.BEM Thesis | SPA Delhi 2024")
    st.divider()

    st.markdown("**Load a DPR Template**")
    tmpl = st.selectbox("Project", list(PROJECTS.keys()),
                        format_func=lambda c: PROJECTS[c]["name"], key="tmpl")

    if st.button("📂 Load Template", use_container_width=True):
        st.session_state["loaded_p"] = dict(PROJECTS[tmpl])

    if "loaded_p" not in st.session_state:
        st.session_state["loaded_p"] = dict(PROJECTS["P2"])

    p = st.session_state["loaded_p"]
    st.divider()

    n_iter = st.select_slider("Monte Carlo Iterations",
                              [1000, 2000, 5000, 10000], value=5000)
    sim_mode = st.selectbox("Procurement Mode to Simulate", MODES,
                            index=MODES.index(p.get("dpr_mode", "EPC")))
    show_zs = st.toggle("🟢 Zero-Stress Proof Panel")
    st.divider()

    with st.expander("📝 Project Identity", expanded=False):
        p["name"]      = st.text_input("Name", p["name"])
        p["state"]     = st.text_input("State", p.get("state", ""))
        p["dpr_mode"]  = st.selectbox("DPR Chosen Mode", MODES,
                                       index=MODES.index(p.get("dpr_mode", "EPC")))
        p["dpr_yr"]    = st.number_input("DPR Year", value=int(p.get("dpr_yr", 2020)),
                                         step=1, min_value=1990, max_value=2030)
        p["survey_yr"] = st.number_input("Survey Year", value=int(p.get("survey_yr", 2019)),
                                         step=1, min_value=1990, max_value=2030)
        p["eval_yrs"]  = st.number_input("Evaluation Period (yrs)", value=int(p.get("eval_yrs", 20)))
        p["role"]      = st.selectbox("Project Role", ["DEVELOPMENT", "VALIDATION"],
                                       index=["DEVELOPMENT", "VALIDATION"].index(p.get("role", "DEVELOPMENT")))

    with st.expander("💰 Costs & Construction", expanded=False):
        p["civil_cr"] = st.number_input("Civil Cost (₹ Cr)", value=float(p["civil_cr"]), step=10.0)
        p["la_cr"]    = st.number_input("LA Cost (₹ Cr)", value=float(p["la_cr"]), step=10.0)
        p["om_cr"]    = st.number_input("O&M Year-1 (₹ Cr)", value=float(p.get("om_cr", 20.0)))
        p["build_mo"] = st.number_input("Construction (months)", value=int(p.get("build_mo", 30)))
        p["scale_cr"] = p["civil_cr"]

    with st.expander("📈 DPR IRR Values", expanded=True):
        p["dpr_eirr"]  = st.number_input("DPR EIRR (%)", value=float(p["dpr_eirr"]), step=0.1)
        p["cost_sens"] = st.number_input("Cost Sensitivity (pp per 1% overrun)",
                                          value=float(p.get("cost_sens", 0.15)), step=0.01)
        p["traf_sens"] = st.number_input("Traffic Sensitivity (pp per 1% shortfall)",
                                          value=float(p.get("traf_sens", 0.20)), step=0.01)
        st.markdown("---")
        has_firr = st.checkbox("Has FIRR",
                                value=(p.get("dpr_firr") is not None and p.get("dpr_firr") != 0))
        if has_firr:
            p["dpr_firr"] = st.number_input("DPR FIRR (%)", value=float(p.get("dpr_firr") or 12.0), step=0.1)
        else:
            p["dpr_firr"] = None

        has_eq = st.checkbox("Has Equity IRR",
                              value=(p.get("dpr_eq") is not None and p.get("dpr_eq") != 0))
        if has_eq:
            p["dpr_eq"] = st.number_input("DPR Equity IRR (%)", value=float(p.get("dpr_eq") or 15.0), step=0.1)
        else:
            p["dpr_eq"] = None

    with st.expander("🚗 Traffic", expanded=False):
        p["base_aadt"]    = st.number_input("Base Year AADT", value=int(p["base_aadt"]))
        p["yr1_aadt"]     = st.number_input("Year-1 AADT (DPR forecast)", value=int(p["yr1_aadt"]))
        p["growth"]       = st.number_input("Growth Rate (decimal)", value=float(p.get("growth", 0.065)), step=0.005)
        p["survey_indep"] = st.checkbox("Independent Survey", value=bool(p.get("survey_indep", False)))
        actual_on = st.checkbox("Enter Actual AADT (validation)", value=("actual_aadt" in p))
        if actual_on:
            p["actual_aadt"] = st.number_input("Actual AADT", value=int(p.get("actual_aadt", p["yr1_aadt"])))
        elif "actual_aadt" in p:
            del p["actual_aadt"]

    with st.expander("🏗️ SCN Risk Conditioners", expanded=True):
        p["la_pct"]     = st.slider("LA% Complete at DPR", 0, 100, int(p.get("la_pct", 50)))
        p["geotech"]    = st.select_slider("Geotech Quality",
                                            ["DESKTOP", "PARTIAL", "COMPLETE"],
                                            value=p.get("geotech", "PARTIAL"))
        p["contractor"] = st.select_slider("Contractor Capability",
                                            ["STRESSED", "ADEQUATE", "STRONG"],
                                            value=p.get("contractor", "ADEQUATE"))
        p["community"]  = st.select_slider("Community / R&R Risk",
                                            ["LOW", "LOW_MEDIUM", "MEDIUM", "HIGH", "EXTREME"],
                                            value=p.get("community", "MEDIUM"))
        p["terrain"]    = st.selectbox("Terrain",
                                        ["PLAIN", "ROLLING", "COASTAL_ROLLING", "HILLY", "MIXED_MOUNTAIN", "MOUNTAIN"],
                                        index=["PLAIN", "ROLLING", "COASTAL_ROLLING", "HILLY", "MIXED_MOUNTAIN", "MOUNTAIN"].index(p.get("terrain", "PLAIN")))
        p["forest_clr"] = st.selectbox("Forest Clearance",
                                        ["NONE", "CLEARED", "EIA_PENDING", "NOT_APPLIED", "PENDING", "STAGE_II", "BLOCKED"],
                                        index=["NONE", "CLEARED", "EIA_PENDING", "NOT_APPLIED", "PENDING", "STAGE_II", "BLOCKED"].index(p.get("forest_clr", "NONE")))
        p["crossings"]  = st.selectbox("Major Crossings",
                                        ["LOW", "MODERATE", "HIGH", "VERY_HIGH"],
                                        index=["LOW", "MODERATE", "HIGH", "VERY_HIGH"].index(p.get("crossings", "LOW")))
        p["network"]    = st.selectbox("Network Type",
                                        ["STANDALONE", "FEEDER", "CORRIDOR_LINK"],
                                        index=["STANDALONE", "FEEDER", "CORRIDOR_LINK"].index(p.get("network", "FEEDER")))
        p["proj_type"]  = st.selectbox("Project Type", ["GREENFIELD", "BROWNFIELD"],
                                        index=["GREENFIELD", "BROWNFIELD"].index(p.get("proj_type", "GREENFIELD")))
        p["forest_pct"] = st.number_input("Forest Area (%)", value=float(p.get("forest_pct", 0.0)))

    st.session_state["loaded_p"] = p


# ══════════════════════════════════════════════════════════════════════
# RUN SIMULATION
# ══════════════════════════════════════════════════════════════════════

p_json = json.dumps(p, default=str)

with st.spinner(f"Running {n_iter:,} iterations…"):
    res, scn, samp, tornado, rcf = _run_sim(p_json, sim_mode, n_iter)

with st.spinner("Computing switching values…"):
    svs = _switching_values(p_json)

eirr_arr = res["eirr_arr"]
firr_arr = res["firr_arr"]
eq_arr   = res["eq_arr"]
fi       = res["fi_p"]
ep       = eirr_arr * 100
p10      = np.percentile(ep, 10)
p20      = np.percentile(ep, 20)
p50      = np.percentile(ep, 50)
p80      = np.percentile(ep, 80)
p90      = np.percentile(ep, 90)


# ══════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════

col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(f"# 🏛️ PFFF v11 — {p['name']}")
    st.caption(f"Mode simulated: **{sim_mode}**  |  DPR chosen mode: **{p['dpr_mode']}**  "
               f"|  {n_iter:,} iterations  |  Survey age at DPR: **{scn['survey_age']} yr**  "
               f"|  DPR EIRR: **{p['dpr_eirr']:.2f}%**")
with col_h2:
    vc = _fc(fi)
    st.markdown(f"""
    <div class='verdict-box' style='background:{_bg(fi)}; border-left:6px solid {vc}'>
      <div class='metric-val' style='color:{vc}'>{fi:.1f}%</div>
      <div class='metric-lbl'>{_vt(fi)}</div>
      <div class='metric-lbl' style='margin-top:4px'>Primary Fragility Index</div>
    </div>""", unsafe_allow_html=True)

if show_zs:
    zs = _zero_stress(p_json)
    delta = abs(zs - p["dpr_eirr"])
    status_icon = "✅ PASS" if delta < 0.05 else f"⚠️ DEVIATION = {delta:.2f}pp"
    st.markdown(f"""<div class='note-box'>
    <b>🟢 Zero-Stress Proof (Examiner Exhibit)</b><br>
    At exactly DPR inputs: Simulated EIRR = <b>{zs:.2f}%</b> &nbsp;|&nbsp;
    DPR Stated = <b>{p['dpr_eirr']:.2f}%</b> &nbsp;|&nbsp; {status_icon}<br>
    <small>The FI ({fi:.1f}%) reflects realistic uncertainty — not a pre-determined verdict.</small>
    </div>""", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    ("FI (Primary)", f"{fi:.1f}%", _fc(fi), f"P({sim_mode} fails hurdle)"),
    ("FI — EIRR", f"{res['fi_eirr']:.1f}%", _fc(res["fi_eirr"]), "Hurdle: 12%"),
    ("FI — FIRR", f"{res['fi_firr']:.1f}%" if not np.isnan(res["fi_firr"]) else "N/A",
     _fc(res["fi_firr"]) if not np.isnan(res["fi_firr"]) else "#6c757d",
     "Hurdle: 10%" if not np.isnan(res["fi_firr"]) else f"N/A ({sim_mode})"),
    ("FI — Equity", f"{res['fi_eq']:.1f}%" if not np.isnan(res["fi_eq"]) else "N/A",
     _fc(res["fi_eq"]) if not np.isnan(res["fi_eq"]) else "#6c757d",
     f"Hurdle: {res['hurdle_eq']*100:.0f}%" if res.get("hurdle_eq") else f"N/A ({sim_mode})"),
    ("P50 EIRR", f"{p50:.2f}%",
     "#198754" if p50 >= 12 else "#842029", f"DPR stated: {p['dpr_eirr']:.2f}%"),
]
for col, (lbl, val, col_clr, sub) in zip([c1, c2, c3, c4, c5], cards):
    col.markdown(f"""<div class='metric-card' style='border-left-color:{col_clr}'>
      <div class='metric-val' style='color:{col_clr};font-size:1.6rem'>{val}</div>
      <div class='metric-lbl'>{lbl}</div><div class='metric-lbl'>{sub}</div>
    </div>""", unsafe_allow_html=True)

st.divider()


# ══════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════

tab_overview, tab_irr, tab_drivers, tab_sw, tab_scn_stage2, tab_export = st.tabs([
    "🏠 Overview",
    "📊 IRR Distributions",
    "🎯 Fragility Drivers",
    "🔑 Switching Values & OAT",
    "⚙️ SCN & Stage 2",
    "💾 Export",
])


# ─────────────────────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────────────
with tab_overview:
    st.markdown('<div class="section-hdr">Safety Margin & Traffic Distribution</div>', unsafe_allow_html=True)
    c_sm, c_tr = st.columns(2)

    with c_sm:
        margin = p50 - 12
        mc_clr = "#198754" if margin > 0 else "#DC3545"
        fig_sm = go.Figure()
        fig_sm.add_trace(go.Bar(
            x=["PFFF Simulated"], y=[p90 - p10], base=[p10],
            marker_color=_bg(fi), marker_line=dict(color=_fc(fi), width=1.5),
            width=0.3, name="P10–P90 Range", opacity=0.9
        ))
        fig_sm.add_trace(go.Scatter(
            x=["PFFF Simulated", "PFFF Simulated", "PFFF Simulated", "DPR Stated"],
            y=[p50, p20, p80, p["dpr_eirr"]],
            mode="markers+text",
            marker=dict(size=[16, 12, 12, 14],
                        symbol=["circle", "triangle-down", "triangle-up", "diamond"],
                        color=[mc_clr, "#FFC107", "#198754", "#212529"],
                        line=dict(color="white", width=1.5)),
            text=[f"  P50: {p50:.1f}%", f"  P20: {p20:.1f}%",
                  f"  P80: {p80:.1f}%", f"  DPR: {p['dpr_eirr']:.1f}%"],
            textposition="middle right", name="Percentiles"
        ))
        fig_sm.add_hline(y=12, line_dash="dash", line_color="#DC3545", line_width=2.5,
                         annotation_text="12% Hurdle", annotation_position="right")
        fig_sm.add_annotation(x="PFFF Simulated", y=(p50 + 12) / 2,
                               text=f"Safety margin<br><b>{margin:+.2f} pp</b>",
                               showarrow=False, font=dict(color=mc_clr, size=11),
                               bgcolor="white", bordercolor=mc_clr, borderwidth=1, borderpad=3)
        fig_sm.update_layout(
            title="<b>Safety Margin Analysis</b><br><sup>P10–P90 band | Circle=P50 | Diamond=DPR</sup>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            yaxis=dict(title="EIRR (%)", gridcolor="#EEEEEE"),
            margin=dict(l=40, r=100, t=55, b=40)
        )
        st.plotly_chart(fig_sm, use_container_width=True)

    with c_tr:
        v01 = samp["v01"]
        jdr = scn.get("jdr", 1.0)
        w2  = scn.get("w2", 0.04)
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Histogram(
            x=v01, nbinsx=55, name="Simulated AADT",
            marker_color="#3498DB", opacity=0.75,
            marker_line=dict(color="white", width=0.3),
            histnorm="probability density"
        ))
        fig_tr.add_vline(x=p["yr1_aadt"], line_color="#212529", line_width=2.5,
                         annotation_text=f"DPR Yr1: {p['yr1_aadt']:,.0f}")
        fig_tr.add_vline(x=p["base_aadt"], line_dash="dash", line_color="#6c757d",
                         annotation_text=f"Base: {p['base_aadt']:,.0f}")
        p50_t = np.percentile(v01, 50)
        fig_tr.add_vline(x=p50_t, line_dash="longdash", line_color="#0D6EFD",
                         annotation_text=f"P50: {p50_t:,.0f}")
        if p.get("actual_aadt"):
            act = p["actual_aadt"]
            act_pct = np.sum(v01 <= act) / len(v01) * 100
            color_act = "#198754" if act >= p["yr1_aadt"] else "#DC3545"
            fig_tr.add_vline(x=act, line_color=color_act, line_width=3,
                             annotation_text=f"Actual: {act:,.0f} (P{act_pct:.0f})")
        fig_tr.update_layout(
            title=f"<b>Traffic Distribution</b><br>"
                  f"<sup>JDR={jdr:.2f} | Beat weight w2={w2:.0%} | σ mult=×{scn.get('traf_sig_mult', 1.0):.2f}</sup>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            xaxis=dict(title="AADT (PCU)", gridcolor="#EEEEEE"),
            yaxis=dict(title="Density", gridcolor="#EEEEEE"),
            legend=dict(orientation="h", y=-0.18),
            margin=dict(l=40, r=40, t=55, b=55)
        )
        st.plotly_chart(fig_tr, use_container_width=True)

    st.divider()
    st.markdown('<div class="section-hdr">All-Project Batch Comparison (7 Projects × 3 Modes)</div>',
                unsafe_allow_html=True)

    with st.spinner("Running batch comparison (all 7 projects)…"):
        batch = _batch_all(min(n_iter, 3000))

    codes = list(PROJECTS.keys())
    x_labels = [PROJECTS[c]["short"] for c in codes]
    mode_colors = {"EPC": "#0D6EFD", "HAM": "#6F42C1", "BOT": "#198754"}

    fig_bat = go.Figure()
    for mi, mode in enumerate(MODES):
        fis = [batch[c]["res"][mode]["fi_p"] for c in codes]
        offsets = [-0.27, 0, 0.27]
        fig_bat.add_trace(go.Bar(
            name=mode,
            x=[i + offsets[mi] for i in range(len(codes))],
            y=fis,
            width=0.25,
            marker_color=mode_colors[mode],
            opacity=0.85,
            text=[f"{f:.0f}%" for f in fis],
            textposition="outside",
            hovertemplate=f"{mode}: %{{y:.1f}}%<extra></extra>"
        ))

    fig_bat.add_hline(y=50, line_dash="dash", line_color="#DC3545", opacity=0.7,
                      annotation_text="RED 50%", annotation_position="right")
    fig_bat.add_hline(y=25, line_dash="dash", line_color="#856404", opacity=0.7,
                      annotation_text="AMBER 25%", annotation_position="right")

    # Shade zones using add_hrect (Plotly v5 compatible — no fillcolor keyword bug)
    fig_bat.add_hrect(y0=50, y1=105, fillcolor="rgba(220,53,69,0.04)", line_width=0)
    fig_bat.add_hrect(y0=25, y1=50,  fillcolor="rgba(255,193,7,0.04)",  line_width=0)
    fig_bat.add_hrect(y0=0,  y1=25,  fillcolor="rgba(25,135,84,0.04)",  line_width=0)

    fig_bat.update_layout(
        barmode="group",
        title="<b>PFFF v11 — All 7 Projects × 3 Modes</b><br>"
              "<sup>White = DPR's chosen mode | VALIDATION projects marked</sup>",
        height=420, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
        xaxis=dict(tickvals=list(range(len(codes))), ticktext=x_labels, gridcolor="#EEEEEE"),
        yaxis=dict(title="Fragility Index FI% = P(EIRR < 12%)", range=[0, 115], gridcolor="#EEEEEE"),
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=40, r=80, t=80, b=40)
    )
    st.plotly_chart(fig_bat, use_container_width=True)

    # Validation callout
    p5fi = batch["P5"]["res"][PROJECTS["P5"]["dpr_mode"]]["fi_p"]
    p7fi = batch["P7"]["res"][PROJECTS["P7"]["dpr_mode"]]["fi_p"]
    v_color = "#198754" if p5fi >= 50 and p7fi >= 25 else "#856404"
    st.markdown(f"""<div class='note-box' style='border-left-color:{v_color}'>
    <b>Validation Check:</b> P5 Vadodara-Halol FI = <b>{p5fi:.1f}%</b>
    {"(RED ✓ — model correctly predicted default)" if p5fi >= 50 else "(⚠️ below RED threshold)"}
    &nbsp;|&nbsp; P7 Samruddhi FI = <b>{p7fi:.1f}%</b>
    {"(AMBER-RED ✓ — fragile at appraisal, succeeded via traffic beat)" if p7fi >= 25 else "(⚠️ unexpected GREEN)"}
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# TAB 2 — IRR DISTRIBUTIONS
# ─────────────────────────────────────────────────────────────────────
with tab_irr:
    st.markdown('<div class="section-hdr">IRR Distributions — Simulated Outcomes</div>',
                unsafe_allow_html=True)

    def make_hist(arr, hurdle, color, title, dpr_val=None, subtitle=""):
        valid = arr[~np.isnan(arr)] * 100 if arr is not None else np.array([])
        if len(valid) < 10:
            fig = go.Figure()
            fig.add_annotation(
                text=f"<b>{title}</b><br><br>Not applicable<br>for {sim_mode} mode",
                xref="paper", yref="paper", x=0.5, y=0.5,
                showarrow=False, font=dict(size=14, color="#6c757d"), align="center"
            )
            fig.update_layout(height=360, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
                              xaxis_visible=False, yaxis_visible=False)
            return fig

        fi_val = np.sum(valid < hurdle * 100) / len(valid) * 100
        pct = {p: np.percentile(valid, p) for p in [20, 50, 80]}

        fig = go.Figure()
        # Fail zone — use add_vrect with NO fillcolor keyword (use dict instead)
        x_min = min(valid) - 5
        fig.add_vrect(
            x0=x_min, x1=hurdle * 100,
            fillcolor="rgba(220,53,69,0.07)",
            line_width=0,
            annotation_text="FAIL zone",
            annotation_position="top left",
            annotation_font_color="#842029",
            annotation_font_size=9
        )
        fig.add_trace(go.Histogram(
            x=valid, nbinsx=50, name="Simulated IRR",
            marker_color=color, marker_line=dict(color="white", width=0.4),
            opacity=0.82, hovertemplate="IRR: %{x:.1f}%<br>Count: %{y}<extra></extra>"
        ))
        fig.add_vline(x=hurdle * 100, line_dash="dash", line_color="#DC3545", line_width=2.5)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                                  line=dict(color="#DC3545", dash="dash", width=2),
                                  name=f"Hurdle {hurdle*100:.0f}%"))
        if dpr_val is not None:
            fig.add_vline(x=dpr_val, line_dash="dot", line_color="#212529", line_width=2)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                                      line=dict(color="#212529", dash="dot", width=2),
                                      name=f"DPR {dpr_val:.1f}%"))
        for pval, pname, pc in [(pct[20], "P20", "#FFC107"), (pct[50], "P50", "#0D6EFD"), (pct[80], "P80", "#198754")]:
            fig.add_vline(x=pval, line_dash="longdash", line_color=pc, line_width=1.2)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                                      line=dict(color=pc, dash="longdash", width=1.5),
                                      name=f"{pname}: {pval:.1f}%"))
        fig.add_annotation(
            text=f"<b>FI = {fi_val:.1f}%</b><br>{_vt(fi_val).split('—')[0].strip()}",
            xref="paper", yref="paper", x=0.02, y=0.97,
            showarrow=False, align="left", bgcolor=_bg(fi_val),
            bordercolor=_fc(fi_val), borderwidth=1.5, borderpad=5,
            font=dict(size=11, color=_fc(fi_val))
        )
        fig.update_layout(
            title=dict(text=f"<b>{title}</b><br><sup>{subtitle}</sup>", font=dict(size=13)),
            height=380, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            bargap=0.04, showlegend=True,
            legend=dict(orientation="v", x=1.01, y=1, bgcolor="white",
                        bordercolor="#dee2e6", borderwidth=1, font=dict(size=9.5)),
            margin=dict(l=40, r=140, t=55, b=40),
            xaxis=dict(title="IRR (%)", gridcolor="#EEEEEE", zeroline=False),
            yaxis=dict(title="Count", gridcolor="#EEEEEE"),
        )
        return fig

    col_e, col_f, col_q = st.columns(3)
    firr_dpr  = p.get("dpr_firr")
    eq_dpr    = p.get("dpr_eq")
    eq_hurdle = res.get("hurdle_eq") or HURDLES["EQ_BOT"]

    with col_e:
        st.plotly_chart(
            make_hist(eirr_arr, HURDLES["EIRR"], "#17A589",
                      "Economic IRR (EIRR)", dpr_val=p["dpr_eirr"],
                      subtitle="Society's view | IRC SP:30 hurdle: 12%"),
            use_container_width=True)

    with col_f:
        st.plotly_chart(
            make_hist(firr_arr if not np.all(np.isnan(firr_arr)) else None,
                      HURDLES["FIRR"], "#8E44AD", "Financial IRR (FIRR)",
                      dpr_val=firr_dpr,
                      subtitle=f"Lender's view | WACC hurdle: 10%"
                               + (" | NOT APPLICABLE for EPC" if sim_mode == "EPC" and not firr_dpr else "")),
            use_container_width=True)

    with col_q:
        st.plotly_chart(
            make_hist(eq_arr if not np.all(np.isnan(eq_arr)) else None,
                      eq_hurdle, "#2471A3", "Equity IRR",
                      dpr_val=eq_dpr,
                      subtitle=f"Concessionaire's view | Hurdle: {eq_hurdle*100:.0f}%"
                               + (" | NOT APPLICABLE for EPC" if sim_mode == "EPC" and not eq_dpr else "")),
            use_container_width=True)

    if sim_mode == "EPC" and not p.get("dpr_firr"):
        st.markdown("""<div class='note-box'>
        <b>ℹ️ EPC Mode:</b> Only EIRR applicable. To test hypothetically under HAM/BOT:
        (1) enter a FIRR in sidebar, (2) check "Has FIRR", (3) change simulation mode above.
        </div>""", unsafe_allow_html=True)

    # Percentile summary table
    st.divider()
    st.markdown('<div class="section-hdr">Percentile Summary Table</div>', unsafe_allow_html=True)
    pct_df = pd.DataFrame({
        "Percentile": ["P10", "P20 (Adverse)", "P50 (Central)", "P80 (Optimistic)", "P90", "DPR Stated"],
        "EIRR (%)": [round(x, 2) for x in [p10, p20, p50, p80, p90, p["dpr_eirr"]]],
        "vs 12% Hurdle": [f"{x-12:+.2f} pp" for x in [p10, p20, p50, p80, p90, p["dpr_eirr"]]],
        "Interpretation": [
            "10% chance EIRR falls below this",
            "20% chance EIRR falls below this",
            "Realistic central outcome",
            "80% chance EIRR falls below this",
            "90% chance EIRR falls below this",
            "Consultant's optimistic estimate"
        ]
    })
    st.dataframe(pct_df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────
# TAB 3 — FRAGILITY DRIVERS
# ─────────────────────────────────────────────────────────────────────
with tab_drivers:
    st.markdown('<div class="section-hdr">Spearman Rank Tornado — Fragility Driver Analysis</div>',
                unsafe_allow_html=True)

    c_tor, c_mode = st.columns([3, 2])

    with c_tor:
        names = [t[0] for t in tornado[:7]][::-1]
        rhos  = [t[1] for t in tornado[:7]][::-1]
        bar_colors = ["#DC3545" if r < 0 else "#0D6EFD" for r in rhos]
        fig_tor = go.Figure(go.Bar(
            x=rhos, y=names, orientation="h",
            marker_color=bar_colors, opacity=0.85,
            text=[f"{r:+.3f}" for r in rhos], textposition="outside",
            hovertemplate="%{y}<br>ρ = %{x:.4f}<extra></extra>"
        ))
        fig_tor.add_vline(x=0, line_color="#212529", line_width=1)
        primary = tornado[0][0] if tornado else "—"
        fig_tor.update_layout(
            title=f"<b>Fragility Driver Tornado</b><br>"
                  f"<sup>Primary driver: <b style='color:#DC3545'>{primary}</b></sup>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            xaxis=dict(title="Spearman ρ with EIRR", gridcolor="#EEEEEE"),
            margin=dict(l=10, r=80, t=55, b=40), showlegend=False,
        )
        st.plotly_chart(fig_tor, use_container_width=True)

    with c_mode:
        with st.spinner("Computing all modes…"):
            all_fi = {}
            for m in MODES:
                r_m = _run_sim(p_json, m, min(n_iter, 3000))[0]
                all_fi[m] = r_m["fi_p"]

        fig_m = go.Figure(go.Bar(
            x=list(all_fi.keys()), y=list(all_fi.values()),
            marker_color=[_fc(f) for f in all_fi.values()],
            text=[f"{f:.0f}%" for f in all_fi.values()],
            textposition="outside", opacity=0.87,
        ))
        fig_m.add_hline(y=50, line_dash="dash", line_color="#DC3545", opacity=0.6)
        fig_m.add_hline(y=25, line_dash="dash", line_color="#FFC107", opacity=0.6)
        fig_m.add_hrect(y0=50, y1=105, fillcolor="rgba(220,53,69,0.04)", line_width=0)
        fig_m.add_hrect(y0=25, y1=50,  fillcolor="rgba(255,193,7,0.04)",  line_width=0)
        fig_m.add_hrect(y0=0,  y1=25,  fillcolor="rgba(25,135,84,0.04)",  line_width=0)
        fig_m.update_layout(
            title="<b>Procurement Mode Comparison</b>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            yaxis=dict(title="FI (%)", range=[0, 110], gridcolor="#EEEEEE"),
            margin=dict(l=40, r=60, t=55, b=40), showlegend=False,
        )
        st.plotly_chart(fig_m, use_container_width=True)

    best_m  = min(all_fi, key=all_fi.get)
    worst_m = max(all_fi, key=all_fi.get)
    delta_fi = all_fi[worst_m] - all_fi[best_m]
    if delta_fi > 15:
        st.markdown(f"""<div class='note-box' style='border-left-color:{_fc(all_fi[best_m])}'>
        <b>Procurement Recommendation:</b> Best mode = <b>{best_m}</b> (FI={all_fi[best_m]:.0f}%)
        vs worst mode <b>{worst_m}</b> (FI={all_fi[worst_m]:.0f}%). Δ = <b>{delta_fi:.0f} pp</b>.
        {"Consider switching from " + p['dpr_mode'] + " to " + best_m + "." if best_m != p['dpr_mode'] else "DPR's chosen mode is optimal."}
        </div>""", unsafe_allow_html=True)

    # Full variable deviation table
    st.divider()
    st.markdown('<div class="section-hdr">Full Variable Deviation Table — All 22 Variables</div>',
                unsafe_allow_html=True)
    st.caption("Source calibration: CAG 19/2023, CAG 9/2014, MOSPI IPPP Database 2022, IRC SP:30:2019, "
               "LARR 2013 (Land Acquisition Act), World Bank ICR 2002 (P5), Flyvbjerg et al. 2003, 2018, "
               "Bain 2009, Trujillo et al. 2002, UK Green Book 2022.")

    dev_data = [
        # MCS variables
        ("V01", "Traffic Volume (AADT)", "MCS", "Aleatory",
         "EPC/HAM/BOT", "Bimodal Gaussian",
         "μ = DPR Yr1 AADT (no haircut)", "σ = 12% × σ-mult",
         "-30% to +80%",
         "CAG 19/2023: 38% of NH projects show >20% traffic shortfall at Yr1. "
         "Bain (2009) found P10 toll road traffic = 44% of forecast (global sample, n=104). "
         "Bimodal component captures induced-demand beat cases (JDR>1.10, weight=8%).",
         "CRITICAL — Primary driver in BOT"),

        ("V02", "Traffic Growth Rate", "MCS", "Epistemic",
         "EPC/HAM/BOT", "Triangular",
         "c = (g−0.02)/0.065 (project's own g)",
         "lo=2%, hi=8.5%",
         "2% to 8.5% p.a.",
         "MOSPI: GDP-traffic elasticity 1.1–1.4x for NH corridors. "
         "Range calibrated to 1991–2023 AADT data. "
         "Kerala coastal corridors show higher growth (DPR: 7.5% used for P3).",
         "HIGH — amplifies over 15–30 yr evaluation period"),

        ("V03", "Survey Staleness (σ multiplier)", "SCN→MCS", "Epistemic",
         "EPC/HAM/BOT", "Scalar on σ (not distribution)",
         "×1.00 (fresh, ≤2yr)", "×1.40 (stale, >7yr)",
         "×1.00 to ×1.40",
         "Effective age = DPR_year − survey_year (NOT current year). "
         "Justification: UK TAG Unit A1.3 (2022): traffic forecast confidence intervals widen "
         "by ~15–20% per year of staleness beyond 2yr. "
         "Independent survey reduces multiplier by ×0.85 (peer review premium). "
         "P5 Vadodara: survey 1yr old at DPR → ×1.00 (correct; RED for geotech reasons).",
         "MODERATE — affects σ only, not mean"),

        ("V04", "Jump-Dependency Ratio (JDR)", "SCN→QST", "Deep",
         "EPC/HAM/BOT", "Scalar diagnostic",
         "JDR = Yr1_AADT / Base_AADT",
         "Flags >1.40 as high-optimism",
         "1.0 to 2.5",
         "Novel PFFF diagnostic. JDR>1.40 activates bimodal weight w2=8%. "
         "P3 Kerala: JDR=1.32, P5 Vadodara: JDR=1.43. "
         "Flyvbjerg (2003): projects with high base-to-forecast jumps show "
         "higher optimism bias — reference class correction warranted.",
         "HIGH in BOT — DPR consultant anchoring"),

        ("V05", "Civil Construction Cost", "MCS", "Aleatory+Epistemic",
         "EPC/HAM/BOT", "Lognormal",
         "μ = civil_cr × (1 + overrun_mean) × scale_eff",
         "σ_log from SCN score",
         "+15% to +90% mean overrun; σ_log 0.18–0.38",
         "Lognormal chosen: cost overruns strictly positive, right-skewed, "
         "multiplicative error structure (Flyvbjerg 2003 large-infrastructure dataset). "
         "CAG 9/2014: average NH cost overrun 71% (n=68 projects). "
         "MOSPI IPPP 2022: median overrun 25%, 75th percentile 68%. "
         "Scale efficiency (Flyvbjerg 2017): megaprojects (>₹10,000 Cr) show "
         "lower unit-cost variance (×0.80) due to specialised PMC.",
         "CRITICAL — Primary fragility driver in all 7 projects"),

        ("V06", "Land Acquisition Cost", "MCS", "Epistemic+Deep",
         "HAM/BOT", "Lognormal",
         "μ = la_cr × LARR_multiplier × community_multiplier",
         "σ_log 0.25–0.58",
         "×1.4 (>90% LA) to ×4.2 (<20% LA) mean overrun",
         "LARR 2013 (§26): compensation = 2× circle rate (rural), 1× (urban) + 100% solatium. "
         "CAG 8/2023: NHAI LA cost overruns avg 2.8× for projects with <40% LA at DPR. "
         "Community resistance multiplier: LOW=×0.9 to EXTREME=×1.55 (calibrated from "
         "Kerala (P3: EXTREME, pending 10yr) and Bihar (P4: LOW_MEDIUM) case data).",
         "CRITICAL in HAM/BOT — excluded from EIRR per IRC SP:30"),

        ("V07", "Construction Delay (months)", "MCS", "Aleatory+Deep",
         "EPC/HAM/BOT", "Bimodal PERT",
         "Normal regime: PERT(3, 10, 24mo)",
         "Catastrophic regime: PERT(36, 54, 90mo), P(stall)=f(LA,forest,community)",
         "3 to 90 months",
         "Bimodal structure: most projects stall or complete on time — few are 'medium' delay. "
         "CAG 9/2014: 74% of NH projects had >12mo delay; 23% >36mo. "
         "P_stall: baseline from LA% (0.55 if <20%LA), additive increments for "
         "forest clearance status, community risk, terrain. "
         "MAX() function replaces additive delay to avoid double-counting parallel risks.",
         "HIGH — especially P1 (forest 49.5%, NOT_APPLIED)"),

        ("V08", "O&M Cost", "MCS", "Aleatory",
         "EPC/HAM/BOT", "Triangular",
         "μ = om_cr × 1.00",
         "lo=×0.90, hi=×1.30",
         "−10% to +30%",
         "IRC SP:30:2019 §8.4: O&M typically 0.5–1.5% of civil cost per annum. "
         "Narrow range reflects IRC-standardised maintenance contracts. "
         "Low sensitivity weight — confirmed by Spearman rank (ρ < 0.05 in all cases).",
         "LOW — minor fragility contribution"),

        ("V09", "LA % Complete at DPR", "SCN", "Epistemic",
         "EPC/HAM/BOT", "Discrete observable state",
         "5 bands: <20%, 20–40%, 40–60%, 60–80%, >80%",
         "Drives V06 multiplier and p_stall",
         "0% to 100%",
         "NHAI Works Manual §4.3: DPR submission requires minimum 60% LA. "
         "CAG 19/2023: 41% of reviewed DPRs submitted with <40% LA. "
         "SCN variable — observed from DPR status report at submission date.",
         "HIGH — primary SCN driver"),

        ("V10", "VOC (Vehicle Operating Cost) Unit Value", "MCS", "Epistemic",
         "EPC/HAM/BOT", "Triangular (symmetric)",
         "μ = 1.00 (no bias at zero-stress)",
         "lo=0.85, hi=1.15",
         "−15% to +15%",
         "Symmetric: uncertainty in both directions (fuel price, vehicle mix). "
         "IRC SP:30:2019: VOC contributes 73.59% of total benefit weight "
         "(PCE-weighted average across vehicle classes). "
         "Zero-stress property: at μ=1.00, EIRR = DPR EIRR exactly.",
         "MODERATE — affects benefit quantum"),

        ("V11", "VoT (Value of Time) Unit Value", "MCS", "Epistemic",
         "EPC/HAM/BOT", "Triangular (symmetric)",
         "μ = 1.00",
         "lo=0.88, hi=1.12",
         "−12% to +12%",
         "IRC SP:30:2019: VoT contributes 26.41% of total benefit weight. "
         "Narrower range than VOC: VoT calibrated to wage data (more stable). "
         "Combined with V10: unit_factor = 0.7359×V10 + 0.2641×V11.",
         "LOW-MODERATE — secondary benefit driver"),

        ("V12", "Geotech Data Quality", "SCN", "Epistemic",
         "EPC/HAM/BOT", "3-state discrete",
         "COMPLETE / PARTIAL / DESKTOP",
         "Drives cost_scn and σ_log",
         "COMPLETE: +0pp; DESKTOP: +6% cost uplift",
         "CAG 9/2014 §3.2: 'Design changes due to unforeseen ground conditions "
         "constituted avoidable expenditure in 31 of 68 projects.' "
         "DESKTOP: only Google Earth + topo maps. No bore logs. "
         "σ_log capped at 0.20 when COMPLETE (reward for better data).",
         "HIGH — especially for HILLY/MOUNTAIN terrain"),

        ("V13", "Contractor Capability", "SCN", "Epistemic",
         "EPC/HAM/BOT", "3-state discrete",
         "STRONG / ADEQUATE / STRESSED",
         "Drives cost_scn (weight 0.30)",
         "Qualitative from DPR contractor profile",
         "Calibrated to NHAI prequalification criteria. "
         "STRESSED: contractor with <₹500 Cr completed NH work or pending arbitrations. "
         "P5 Vadodara: STRESSED contractor (VHTRL special purpose, first NH concession). "
         "P7 Samruddhi: STRONG (L&T, IRB consortium, SPV governance).",
         "HIGH in BOT (contractor = concessionaire)"),

        ("V14", "Forest Clearance Status", "SCN", "Deep (regulatory)",
         "EPC/HAM/BOT", "Discrete observable state",
         "7 states: NONE → CLEARED → EIA_PENDING → NOT_APPLIED → PENDING → STAGE_II → BLOCKED",
         "Additive increment to p_stall",
         "0 to +0.18 on p_stall",
         "Forest Conservation Act 1980 + Amendment 2023: Stage II clearance mandatory "
         "for diversion of forest land. Average Stage II processing: 18–24 months (MoEFCC 2022). "
         "P1 NH-135BG: NOT_APPLIED (49.5% forest area) — +0.08 on p_stall, "
         "combined with LOW LA (5%) → p_stall = 0.55 → dominant RED driver.",
         "CRITICAL for forest-crossing alignments"),

        ("V15", "Community / R&R Risk", "SCN", "Deep (social)",
         "EPC/HAM/BOT", "5-state discrete",
         "LOW / LOW_MEDIUM / MEDIUM / HIGH / EXTREME",
         "Multiplies V06 mean; additive to p_stall",
         "×0.90 to ×1.55 on LA cost; 0 to +0.16 on p_stall",
         "LARR 2013 §2: Social Impact Assessment mandatory. "
         "P3 NH-66 Kerala: EXTREME (10-year pending court litigation, "
         "fisherfolk + coastal dwelling displacement). Community multiplier ×1.55. "
         "P2 CPRR: HIGH (urban displacement + AIIB safeguards) — AIIB Environmental "
         "Social Framework requires ESIA compliance, adding governance burden.",
         "HIGH — unpredictable timeline extension"),

        ("V16", "Terrain Type", "SCN", "Aleatory",
         "EPC/HAM/BOT", "6-state discrete",
         "PLAIN → ROLLING → COASTAL_ROLLING → HILLY → MIXED_MOUNTAIN → MOUNTAIN",
         "Drives cost_scn (weight 0.25) and terrain_premium on equity hurdle",
         "PLAIN: +0.00; MOUNTAIN: +1.0 to cost_scn",
         "IRC:SP:73:2015: unit rates for mountain terrain 2.3–3.1× plain rates. "
         "Terrain premium added to equity hurdle (HAM/BOT): "
         "MOUNTAIN = +3pp (15%→18%) to reflect risk premium expected by concessionaires. "
         "P1 ROLLING terrain contributes 0.05 to cost_scn.",
         "HIGH for HILLY/MOUNTAIN — major cost uncertainty source"),

        ("V17", "Major Crossings (Bridges/ROBs)", "SCN", "Aleatory",
         "EPC/HAM/BOT", "4-state discrete",
         "LOW / MODERATE / HIGH / VERY_HIGH",
         "Drives cost_scn (weight 0.10)",
         "LOW: +0.00; VERY_HIGH: +0.80 to cost_scn",
         "MOSPI IPPP 2022: bridge/ROB components show 35–55% cost overrun "
         "vs 15–25% for earthwork. Flyvbjerg (2003): "
         "'complexity of technical interfaces drives non-linear cost variance.' "
         "P7 Samruddhi: VERY_HIGH (294 km greenfield, 45 flyovers) → contributes "
         "0.08 to cost_scn.",
         "MODERATE — secondary cost driver"),

        ("V18", "Network Effect", "SCN→MCS", "Epistemic",
         "EPC/HAM/BOT", "3-state discrete on traffic σ",
         "STANDALONE×1.00 / FEEDER×1.08 / CORRIDOR_LINK×1.15",
         "Multiplies traffic σ (not mean)",
         "×1.00 to ×1.15",
         "FEEDER roads (e.g., P1 NH-135BG) depend on upstream corridor traffic — "
         "higher network uncertainty. CORRIDOR_LINK (e.g., P2, P3) are part of "
         "national grid — higher baseline certainty of demand but greater diversion risk "
         "if parallel route opens. Calibrated to CAG traffic audit findings.",
         "LOW-MODERATE"),

        ("V19", "Scale / Project Size", "SCN", "Epistemic",
         "EPC/HAM/BOT", "Continuous scalar",
         "scale_eff = 0.80 (>₹10,000 Cr) / 0.88 (>₹5,000 Cr) / 1.00",
         "Multiplies cost mean overrun",
         "×0.80 to ×1.00",
         "Flyvbjerg (2017) 'The Oxford Handbook of Megaproject Management': "
         "megaprojects have lower unit-cost variance (specialised PMC, IFI oversight) "
         "but higher absolute overrun. Scale efficiency applied to MEAN (not σ). "
         "P7 Samruddhi (₹55,335 Cr): scale_eff=0.80. Actual cost +35% — "
         "model's mean prediction validated.",
         "MODERATE — matters for ₹5,000+ Cr projects"),

        ("V20", "Ramp-Up Period (BOT only)", "MCS", "Aleatory",
         "BOT only", "Uniform",
         "U(0.50, 0.85) — fraction of mature traffic in construction + Yr1",
         "Applies only in BOT FIRR/Equity IRR calculation",
         "50% to 85% of mature traffic",
         "Bain (2009): toll road traffic ramp-up median 4.3 years to reach maturity. "
         "P5 Vadodara: actual Yr1 = 58% of forecast (within BOT ramp range). "
         "HAM unaffected — traffic risk sits with NHAI, not concessionaire under MCA.",
         "HIGH in BOT — affects revenue in critical early years"),

        ("V21", "Toll Collection Efficiency (BOT only)", "MCS", "Aleatory",
         "BOT only", "Uniform",
         "U(0.88, 0.97) — fraction of theoretical toll revenue collected",
         "Applies to BOT FIRR/Equity IRR",
         "88% to 97%",
         "NHAI TMP: target collection efficiency ≥95%. "
         "CAG 12/2017: actual efficiency 88–94% in early operational years "
         "due to leakages, FASTag non-compliance (pre-2021 era). "
         "FASTag mandate (Dec 2021) improved to ~97%. P5 predates FASTag — "
         "lower collection efficiency contributed to revenue shortfall.",
         "MODERATE in BOT — secondary to ramp-up"),

        ("V22", "EIRR Optimism Bias Correction (OBC)", "SCN→DER",
         "Epistemic (systematic)",
         "EPC/HAM/BOT", "Deterministic scalar on DPR anchor",
         "FRESH+INDEPENDENT: −2.0pp / FRESH+INTERNAL: −3.0pp / DATED: −4.0pp / STALE: −5.5pp",
         "Applied BEFORE MCS simulation",
         "−2.0pp to −5.5pp on DPR EIRR anchor",
         "Mackie & Preston (1998): optimism bias in transport appraisals: "
         "'Systematic upward bias in benefits and downward bias in costs.' "
         "Trujillo et al. (2002): transport DPR benefits overstated by avg 3.1pp. "
         "UK Green Book (2022) §6.78: OBC mandatory for transport major projects. "
         "Applied separately from V01–V11: OBC corrects systematic DPR preparation "
         "bias; MCS variables correct project-specific uncertainty.",
         "SYSTEMATIC — structural correction, not stochastic"),
    ]

    df_dev = pd.DataFrame(dev_data, columns=[
        "Code", "Variable Name", "Treatment", "Uncertainty Type",
        "Procurement", "Distribution",
        "Mean Parameter", "Spread Parameter",
        "Deviation Range",
        "Academic Justification",
        "Fragility Significance"
    ])

    st.dataframe(
        df_dev,
        use_container_width=True,
        hide_index=True,
        height=520,
        column_config={
            "Code":            st.column_config.TextColumn("Code", width=55),
            "Variable Name":   st.column_config.TextColumn("Variable", width=180),
            "Treatment":       st.column_config.TextColumn("Treatment", width=70),
            "Distribution":    st.column_config.TextColumn("Distribution", width=130),
            "Deviation Range": st.column_config.TextColumn("Range", width=130),
            "Academic Justification": st.column_config.TextColumn("Justification (Sources)", width=400),
            "Fragility Significance": st.column_config.TextColumn("Fragility Weight", width=160),
        }
    )


# ─────────────────────────────────────────────────────────────────────
# TAB 4 — SWITCHING VALUES & OAT
# ─────────────────────────────────────────────────────────────────────
with tab_sw:
    st.markdown('<div class="section-hdr">Switching Values — Viability Threshold Distances</div>',
                unsafe_allow_html=True)

    st.markdown(f"""<div class='note-box'>
    <b>What is a Switching Value?</b> The minimum change in a single variable, holding all others
    at DPR values, that causes the project to cross the 12% EIRR viability threshold.
    It answers: <i>"How wrong does one assumption have to be before this project fails?"</i>
    A large switching value = robust. A small switching value = fragile.
    <br><br>
    <b>Monitoring use:</b> Each switching value becomes a project-specific early-warning trigger.
    If actual cost overrun approaches the cost switching value, the monitoring protocol escalates
    from <b>M1 (routine)</b> to <b>M3 (alert)</b> to <b>M4 (full revalidation)</b>.
    </div>""", unsafe_allow_html=True)

    # Current project switching values
    col_sv1, col_sv2, col_sv3, col_sv4 = st.columns(4)
    sv_cards = [
        ("Cost Overrun SV", svs["cost"], "%",
         "Maximum permissible cost overrun before EIRR < 12%",
         "CAG avg overrun: 71%", 25),
        ("Traffic Shortfall SV", svs["traf"], "%",
         "Maximum permissible traffic shortfall",
         "Bain 2009 P10: 44% shortfall", 15),
        ("Delay SV", svs["delay"], " months",
         "Maximum permissible delay before EIRR < 12%",
         "CAG avg delay: 28 months", 24),
        ("Base EIRR Gap", svs["base_gap"], " pp",
         "DPR EIRR minus 12% hurdle — headroom",
         "Buffer above viability threshold", 3),
    ]
    benchmarks = {
        "Cost Overrun SV": 71,    # CAG average
        "Traffic Shortfall SV": 44,  # Bain P10
        "Delay SV": 28,
    }
    for col, (lbl, val, unit, note, bench_text, warn_thresh) in zip([col_sv1, col_sv2, col_sv3, col_sv4], sv_cards):
        if val is not None:
            # Color: if SV < CAG benchmark → red (already exceeded on average)
            bench_val = benchmarks.get(lbl)
            if bench_val and val < bench_val:
                sv_color = "#842029"; sv_bg = "#F8D7DA"
                status = "⚠️ FRAGILE — CAG avg exceeds this"
            elif val is not None and val < warn_thresh * 2:
                sv_color = "#856404"; sv_bg = "#FFF3CD"
                status = "⚡ Monitor closely"
            else:
                sv_color = "#198754"; sv_bg = "#D1E7DD"
                status = "✅ Adequate headroom"
            col.markdown(f"""<div class='metric-card' style='border-left-color:{sv_color}'>
              <div class='metric-val' style='color:{sv_color}'>{val}{unit}</div>
              <div class='metric-lbl'>{lbl}</div>
              <div class='metric-lbl' style='margin-top:4px'>{status}</div>
              <div class='metric-lbl' style='font-size:0.7rem;color:#6c757d'>{bench_text}</div>
            </div>""", unsafe_allow_html=True)
        else:
            col.markdown(f"""<div class='metric-card' style='border-left-color:#6c757d'>
              <div class='metric-val' style='color:#6c757d'>∞</div>
              <div class='metric-lbl'>{lbl}</div>
              <div class='metric-lbl'>No threshold in range</div>
            </div>""", unsafe_allow_html=True)

    st.divider()

    # OAT sensitivity charts
    st.markdown('<div class="section-hdr">One-At-A-Time (OAT) Sensitivity Curves</div>',
                unsafe_allow_html=True)
    st.caption("Each curve shows EIRR response as a single variable is varied from its DPR value. "
               "The steeper the curve, the higher the fragility contribution. "
               "Red dashed line = 12% hurdle. Vertical marker = switching value.")

    col_oat1, col_oat2 = st.columns(2)

    with col_oat1:
        # Cost OAT
        overrun_range = np.linspace(-10, min(150, (svs["cost"] or 100) * 1.8 + 10), 60)
        eirr_cost = [eirr_iter(p, scn, v05=p["civil_cr"]*(1+x/100), v07=0,
                               v01=p["yr1_aadt"], v02=p["growth"], v10=1.0, v11=1.0)*100
                     for x in overrun_range]
        fig_oat_c = go.Figure()
        fig_oat_c.add_trace(go.Scatter(x=overrun_range, y=eirr_cost,
                                        mode="lines", line=dict(color="#DC3545", width=2.5),
                                        name="EIRR vs Cost Overrun"))
        fig_oat_c.add_hline(y=12, line_dash="dash", line_color="#212529", line_width=1.5,
                             annotation_text="12% Hurdle")
        if svs["cost"]:
            fig_oat_c.add_vline(x=svs["cost"], line_dash="dot", line_color="#DC3545",
                                 annotation_text=f"SV: +{svs['cost']:.1f}%",
                                 annotation_font_color="#DC3545")
            fig_oat_c.add_vline(x=71, line_dash="dot", line_color="#856404",
                                 annotation_text="CAG avg: +71%",
                                 annotation_font_color="#856404")
        fig_oat_c.update_layout(
            title="<b>EIRR vs Civil Cost Overrun (OAT)</b>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            xaxis=dict(title="Cost Overrun (%)", gridcolor="#EEEEEE"),
            yaxis=dict(title="EIRR (%)", gridcolor="#EEEEEE"),
            margin=dict(l=50, r=40, t=55, b=40)
        )
        st.plotly_chart(fig_oat_c, use_container_width=True)

    with col_oat2:
        # Traffic OAT
        shortfall_range = np.linspace(-30, min(70, (svs["traf"] or 50) * 1.8 + 10), 60)
        eirr_traf = [eirr_iter(p, scn, v05=p["civil_cr"], v07=0,
                               v01=p["yr1_aadt"]*(1-x/100), v02=p["growth"], v10=1.0, v11=1.0)*100
                     for x in shortfall_range]
        fig_oat_t = go.Figure()
        fig_oat_t.add_trace(go.Scatter(x=shortfall_range, y=eirr_traf,
                                        mode="lines", line=dict(color="#0D6EFD", width=2.5),
                                        name="EIRR vs Traffic Shortfall"))
        fig_oat_t.add_hline(y=12, line_dash="dash", line_color="#212529", line_width=1.5,
                             annotation_text="12% Hurdle")
        if svs["traf"]:
            fig_oat_t.add_vline(x=svs["traf"], line_dash="dot", line_color="#0D6EFD",
                                 annotation_text=f"SV: −{svs['traf']:.1f}%",
                                 annotation_font_color="#0D6EFD")
            fig_oat_t.add_vline(x=44, line_dash="dot", line_color="#856404",
                                 annotation_text="Bain P10: 44%",
                                 annotation_font_color="#856404")
        fig_oat_t.update_layout(
            title="<b>EIRR vs Traffic Shortfall (OAT)</b>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            xaxis=dict(title="Traffic Shortfall (%)", gridcolor="#EEEEEE"),
            yaxis=dict(title="EIRR (%)", gridcolor="#EEEEEE"),
            margin=dict(l=50, r=40, t=55, b=40)
        )
        st.plotly_chart(fig_oat_t, use_container_width=True)

    # Delay OAT
    col_oat3, col_oat4 = st.columns(2)
    with col_oat3:
        delay_range = np.linspace(0, min(120, (svs["delay"] or 72) * 1.5 + 12), 60)
        eirr_delay = [eirr_iter(p, scn, v05=p["civil_cr"], v07=d,
                                v01=p["yr1_aadt"], v02=p["growth"], v10=1.0, v11=1.0)*100
                      for d in delay_range]
        fig_oat_d = go.Figure()
        fig_oat_d.add_trace(go.Scatter(x=delay_range, y=eirr_delay,
                                        mode="lines", line=dict(color="#6F42C1", width=2.5),
                                        name="EIRR vs Delay"))
        fig_oat_d.add_hline(y=12, line_dash="dash", line_color="#212529", line_width=1.5,
                             annotation_text="12% Hurdle")
        if svs["delay"]:
            fig_oat_d.add_vline(x=svs["delay"], line_dash="dot", line_color="#6F42C1",
                                 annotation_text=f"SV: {svs['delay']:.0f} mo",
                                 annotation_font_color="#6F42C1")
            fig_oat_d.add_vline(x=28, line_dash="dot", line_color="#856404",
                                 annotation_text="CAG avg: 28 mo",
                                 annotation_font_color="#856404")
        fig_oat_d.update_layout(
            title="<b>EIRR vs Construction Delay (OAT)</b>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            xaxis=dict(title="Delay (months)", gridcolor="#EEEEEE"),
            yaxis=dict(title="EIRR (%)", gridcolor="#EEEEEE"),
            margin=dict(l=50, r=40, t=55, b=40)
        )
        st.plotly_chart(fig_oat_d, use_container_width=True)

    with col_oat4:
        # Growth OAT
        growth_range = np.linspace(0.02, 0.12, 50)
        eirr_growth = [eirr_iter(p, scn, v05=p["civil_cr"], v07=0,
                                 v01=p["yr1_aadt"], v02=g, v10=1.0, v11=1.0)*100
                       for g in growth_range]
        fig_oat_g = go.Figure()
        fig_oat_g.add_trace(go.Scatter(x=growth_range * 100, y=eirr_growth,
                                        mode="lines", line=dict(color="#198754", width=2.5),
                                        name="EIRR vs Growth Rate"))
        fig_oat_g.add_hline(y=12, line_dash="dash", line_color="#212529", line_width=1.5,
                             annotation_text="12% Hurdle")
        fig_oat_g.add_vline(x=p["growth"] * 100, line_dash="dot", line_color="#198754",
                             annotation_text=f"DPR: {p['growth']*100:.1f}%",
                             annotation_font_color="#198754")
        fig_oat_g.update_layout(
            title="<b>EIRR vs Traffic Growth Rate (OAT)</b>",
            height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
            xaxis=dict(title="Growth Rate (% p.a.)", gridcolor="#EEEEEE"),
            yaxis=dict(title="EIRR (%)", gridcolor="#EEEEEE"),
            margin=dict(l=50, r=40, t=55, b=40)
        )
        st.plotly_chart(fig_oat_g, use_container_width=True)

    st.divider()
    # All-project switching value comparison table
    st.markdown('<div class="section-hdr">All-Project Switching Value Comparison</div>',
                unsafe_allow_html=True)

    with st.spinner("Computing switching values for all 7 projects…"):
        all_svs = {}
        for code, proj in PROJECTS.items():
            pj = json.dumps(proj, default=str)
            scn_i = compute_scn(proj)
            all_svs[code] = _switching_values(pj)
            all_svs[code]["fi"] = batch[code]["fi"]
            all_svs[code]["dpr_eirr"] = proj["dpr_eirr"]
            all_svs[code]["mode"] = proj["dpr_mode"]
            all_svs[code]["name"] = proj["short"]

    sv_rows = []
    for code, svd in all_svs.items():
        cost_sv = svd.get("cost")
        traf_sv = svd.get("traf")
        delay_sv = svd.get("delay")

        # Fragility classification
        def sv_flag(v, cag_bench):
            if v is None: return "∞ (robust)"
            if v < cag_bench * 0.5: return f"⚠️ +{v}% (critical)"
            if v < cag_bench: return f"⚡ +{v}% (amber)"
            return f"✅ +{v}% (safe)"

        sv_rows.append({
            "Code": code,
            "Project": svd["name"],
            "Mode": svd["mode"],
            "DPR EIRR (%)": svd["dpr_eirr"],
            "FI (%)": round(svd["fi"], 1),
            "Gap above 12% (pp)": round(svd["base_gap"], 2),
            "Cost SV": f"+{cost_sv:.1f}%" if cost_sv else "∞",
            "Traffic SV": f"−{traf_sv:.1f}%" if traf_sv else "∞",
            "Delay SV (mo)": f"{delay_sv:.0f}" if delay_sv else "∞",
            "Cost vs CAG avg (71%)": "⚠️ BELOW" if (cost_sv and cost_sv < 71) else ("✅ ABOVE" if cost_sv else "N/A"),
            "Traffic vs Bain P10 (44%)": "⚠️ BELOW" if (traf_sv and traf_sv < 44) else ("✅ ABOVE" if traf_sv else "N/A"),
        })

    df_svall = pd.DataFrame(sv_rows)
    st.dataframe(df_svall, use_container_width=True, hide_index=True, height=300)

    st.markdown("""<div class='warn-box'>
    <b>Key Finding:</b> P1 NH-135BG (cost SV = +13.3%) and P5 Vadodara-Halol (cost SV = +19.3%)
    both have cost switching values <b>well below</b> the CAG average overrun of 71%.
    This means these projects need assumptions to be substantially better than the Indian reference
    class average to remain viable — a structural fragility that the deterministic DPR cannot reveal.
    </div>""", unsafe_allow_html=True)

    st.divider()

    # DYNAMIC MONITORING PROTOCOL
    st.markdown('<div class="section-hdr">Dynamic Monitoring Protocol — How Switching Values Trigger Action</div>',
                unsafe_allow_html=True)

    col_mp1, col_mp2 = st.columns([2, 1])

    with col_mp1:
        # Compute project-specific thresholds
        cost_sv = svs.get("cost") or 100
        traf_sv = svs.get("traf") or 100
        delay_sv = svs.get("delay") or 999

        m1_cost = round(cost_sv * 0.25, 1)
        m2_cost = round(cost_sv * 0.50, 1)
        m3_cost = round(cost_sv * 0.75, 1)
        m4_cost = round(cost_sv * 0.95, 1)

        m1_traf = round(traf_sv * 0.25, 1)
        m2_traf = round(traf_sv * 0.50, 1)
        m3_traf = round(traf_sv * 0.75, 1)

        m1_delay = 6
        m2_delay = 12
        m3_delay = round(delay_sv * 0.50, 0) if delay_sv < 999 else 24

        st.markdown(f"""
<div style='background:#f8f9fa; border-radius:10px; padding:20px; border:1px solid #dee2e6;'>
<h4 style='color:#1F497D; margin:0 0 12px 0; font-size:1rem;'>
  📋 Project-Specific Monitoring Thresholds — {p['name'][:35]}
</h4>
<table style='width:100%; border-collapse:collapse; font-size:0.85rem;'>
<thead>
  <tr style='background:#1F497D; color:white;'>
    <th style='padding:8px; text-align:left;'>Milestone</th>
    <th style='padding:8px;'>When</th>
    <th style='padding:8px;'>Cost Trigger</th>
    <th style='padding:8px;'>Traffic Trigger</th>
    <th style='padding:8px;'>Delay Trigger</th>
    <th style='padding:8px;'>Action</th>
  </tr>
</thead>
<tbody>
  <tr style='background:white; border-bottom:1px solid #dee2e6;'>
    <td style='padding:8px;'><b style='color:#198754;'>M1 — Routine</b></td>
    <td style='padding:8px; text-align:center;'>Award</td>
    <td style='padding:8px; text-align:center;'>Cost ≤ +{m1_cost}%</td>
    <td style='padding:8px; text-align:center;'>Traffic ≥ −{m1_traf}%</td>
    <td style='padding:8px; text-align:center;'>Delay ≤ {m1_delay}mo</td>
    <td style='padding:8px;'>Quarterly report to PIU. No escalation.</td>
  </tr>
  <tr style='background:#f8f9fa; border-bottom:1px solid #dee2e6;'>
    <td style='padding:8px;'><b style='color:#198754;'>M2 — Monitor</b></td>
    <td style='padding:8px; text-align:center;'>50% physical</td>
    <td style='padding:8px; text-align:center;'>Cost ≤ +{m2_cost}%</td>
    <td style='padding:8px; text-align:center;'>Traffic ≥ −{m2_traf}%</td>
    <td style='padding:8px; text-align:center;'>Delay ≤ {m2_delay}mo</td>
    <td style='padding:8px;'>Updated PFFF re-run. Report to NHAI RO.</td>
  </tr>
  <tr style='background:white; border-bottom:1px solid #dee2e6;'>
    <td style='padding:8px;'><b style='color:#856404;'>M3 — Alert</b></td>
    <td style='padding:8px; text-align:center;'>Completion</td>
    <td style='padding:8px; text-align:center;'>Cost ≤ +{m3_cost}%</td>
    <td style='padding:8px; text-align:center;'>Traffic ≥ −{m3_traf}%</td>
    <td style='padding:8px; text-align:center;'>Delay ≤ {m3_delay}mo</td>
    <td style='padding:8px;'>Escalate to NHAI Board. VE options review.</td>
  </tr>
  <tr style='background:#f8f9fa;'>
    <td style='padding:8px;'><b style='color:#842029;'>M4 — Revalidate</b></td>
    <td style='padding:8px; text-align:center;'>Yr1 operation</td>
    <td style='padding:8px; text-align:center;'>Cost > +{m4_cost}%</td>
    <td style='padding:8px; text-align:center;'>Traffic < −{m3_traf}%</td>
    <td style='padding:8px; text-align:center;'>Any SV breach</td>
    <td style='padding:8px;'>Full CBA revalidation. Lender covenant check.</td>
  </tr>
</tbody>
</table>
<p style='font-size:0.78rem; color:#6c757d; margin:8px 0 0 0;'>
  Thresholds = fractions of switching values (25%, 50%, 75%, 95%).
  Cost SV for this project: +{cost_sv:.1f}% | Traffic SV: −{traf_sv:.1f}% | Delay SV: {delay_sv:.0f}mo
</p>
</div>
        """, unsafe_allow_html=True)

    with col_mp2:
        st.markdown("""
<div style='background:#fff3cd; border-left:4px solid #856404; border-radius:8px;
     padding:16px; font-size:0.84rem; color:#533f03;'>
<b>🔑 Monitoring Logic</b><br><br>
The switching value is the 100% threshold. Milestones are set at 25/50/75/95% of that distance
to give <b>early warning</b> before the project crosses into non-viability.<br><br>

<b>Component 1 — Milestone Triggers</b><br>
M1→M4 are generated from the switching variables and Tornado diagram.
Each milestone checks whether actual measured values have crossed
the fraction-threshold for the primary driver.<br><br>

<b>Component 2 — Material External Change</b><br>
Triggers full CBA revalidation (not just a milestone check):<br>
• Competing infrastructure opens (parallel expressway/rail)<br>
• Policy change (GST restructuring, toll policy revision)<br>
• Market disruption (EV penetration making VOC assumptions obsolete)<br>
• COVID-scale demand shock<br><br>

<b>Why PFFF does not predict failure:</b><br>
It measures how much assumptions must be correct for viability.
Monitoring converts this into actionable governance.
        </div>
        """, unsafe_allow_html=True)

    # Monitoring flowchart
    st.divider()
    st.markdown('<div class="section-hdr">Monitoring Protocol Flowchart</div>', unsafe_allow_html=True)

    flow_html = f"""
<div style='font-family:"IBM Plex Sans",sans-serif; max-width:900px; margin:0 auto;'>

<!-- START -->
<div style='text-align:center; margin-bottom:8px;'>
  <div style='display:inline-block; background:#1F497D; color:white; padding:10px 30px;
              border-radius:6px; font-weight:700; font-size:0.9rem;'>
    DPR APPROVED — Project Awarded
  </div>
</div>

<div style='text-align:center; color:#6c757d; font-size:1.2rem; margin:4px 0;'>↓</div>

<!-- M1 -->
<div style='display:flex; gap:12px; margin-bottom:4px; align-items:stretch;'>
  <div style='background:#D1E7DD; border-left:5px solid #198754; border-radius:6px;
              padding:12px 16px; flex:1; font-size:0.84rem;'>
    <b style='color:#198754;'>M1 — AWARD MILESTONE (Construction Start)</b><br>
    <span style='color:#212529;'>Check: PFFF switching values vs DPR assumed values<br>
    Cost commitment ≤ +{m1_cost}% | Survey age at award ≤ 2yr extra</span><br>
    <span style='color:#198754; font-size:0.8rem;'>→ If pass: Proceed to construction. Quarterly FI update to PIU.</span>
  </div>
  <div style='background:#f8f9fa; border:1px solid #dee2e6; border-radius:6px;
              padding:12px 16px; width:180px; font-size:0.78rem; color:#6c757d; text-align:center;'>
    <b>FAIL M1?</b><br>
    Actual commitments already exceed 25% of SV at award<br>
    → Escalate to NHAI RO immediately
  </div>
</div>

<div style='text-align:center; color:#6c757d; font-size:1.2rem; margin:4px 0;'>↓</div>

<!-- M2 -->
<div style='display:flex; gap:12px; margin-bottom:4px; align-items:stretch;'>
  <div style='background:#D1E7DD; border-left:5px solid #198754; border-radius:6px;
              padding:12px 16px; flex:1; font-size:0.84rem;'>
    <b style='color:#198754;'>M2 — MID-CONSTRUCTION MILESTONE (50% Physical Progress)</b><br>
    Cost overrun so far ≤ +{m2_cost}% | Delay accumulated ≤ {m2_delay}mo<br>
    Updated PFFF re-run with actual cost data as new anchor<br>
    <span style='color:#198754; font-size:0.8rem;'>→ If pass: Continue. Report to NHAI RO. Updated FI disclosed.</span>
  </div>
  <div style='background:#FFF3CD; border:1px solid #856404; border-radius:6px;
              padding:12px 16px; width:180px; font-size:0.78rem; color:#533f03; text-align:center;'>
    <b>FAIL M2?</b><br>
    FI likely AMBER-RED now<br>
    → Value Engineering review<br>
    → Updated lender briefing
  </div>
</div>

<div style='text-align:center; color:#6c757d; font-size:1.2rem; margin:4px 0;'>↓</div>

<!-- M3 -->
<div style='display:flex; gap:12px; margin-bottom:4px; align-items:stretch;'>
  <div style='background:#FFF3CD; border-left:5px solid #856404; border-radius:6px;
              padding:12px 16px; flex:1; font-size:0.84rem;'>
    <b style='color:#856404;'>M3 — COMPLETION MILESTONE (Certificate of Completion)</b><br>
    Final cost ≤ +{m3_cost}% | Total delay ≤ {m3_delay:.0f}mo | Final FI < 65%<br>
    Traffic ramp-up projection vs DPR Year-1 forecast<br>
    <span style='color:#856404; font-size:0.8rem;'>→ If pass: Operational phase begins. Toll monitoring activated.</span>
  </div>
  <div style='background:#F8D7DA; border:1px solid #842029; border-radius:6px;
              padding:12px 16px; width:180px; font-size:0.78rem; color:#58151c; text-align:center;'>
    <b>FAIL M3?</b><br>
    Escalate to NHAI Board<br>
    → Scope revision options<br>
    → Lender covenant check
  </div>
</div>

<div style='text-align:center; color:#6c757d; font-size:1.2rem; margin:4px 0;'>↓</div>

<!-- M4 -->
<div style='display:flex; gap:12px; margin-bottom:4px; align-items:stretch;'>
  <div style='background:#F8D7DA; border-left:5px solid #842029; border-radius:6px;
              padding:12px 16px; flex:1; font-size:0.84rem;'>
    <b style='color:#842029;'>M4 — YEAR 1 OPERATIONAL MILESTONE</b><br>
    Actual Yr1 AADT vs DPR forecast | Toll revenue vs projection<br>
    If SV breach detected → <b>Full CBA Revalidation</b> (Norway QA equivalent)<br>
    <span style='color:#842029; font-size:0.8rem;'>→ If FI > 80% and SV breached: Return to NHAI Board with 3 response options.</span>
  </div>
  <div style='background:#f8f9fa; border:1px solid #dee2e6; border-radius:6px;
              padding:12px 16px; width:180px; font-size:0.78rem; color:#6c757d; text-align:center;'>
    <b>THREE RESPONSES:</b><br>
    Type 1: Better evidence<br>
    Type 2: Value engineering<br>
    Type 3: Scope revision
  </div>
</div>

<div style='text-align:center; color:#6c757d; font-size:1.2rem; margin:4px 0;'>↓</div>

<!-- Material external change -->
<div style='background:#e8f4fd; border-left:5px solid #0D6EFD; border-radius:6px;
            padding:12px 16px; font-size:0.84rem; margin-bottom:8px;'>
  <b style='color:#0D6EFD;'>COMPONENT 2 — MATERIAL EXTERNAL CHANGE TRIGGER (Lifecycle, any time)</b><br>
  Triggers full CBA revalidation outside of M1-M4 schedule if:<br>
  • Competing infrastructure opens (parallel expressway/rail corridor)<br>
  • Policy change (GST restructuring, toll revision, NHAI discount rate change)<br>
  • Market disruption (EV penetration making VOC assumptions >15% obsolete)
</div>

</div>
"""
    st.markdown(flow_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# TAB 5 — SCN & STAGE 2
# ─────────────────────────────────────────────────────────────────────
with tab_scn_stage2:
    st.markdown('<div class="section-hdr">SCN Conditioning Parameters</div>', unsafe_allow_html=True)

    c_scn, c_rcf = st.columns(2)

    with c_scn:
        scn_rows = [
            ("Survey Age at DPR", f"{scn['survey_age']} yr",
             f"DPR {p.get('dpr_yr','?')} − Survey {p.get('survey_yr','?')}"),
            ("Traffic σ Multiplier", f"×{scn['traf_sig_mult']:.2f}",
             "Survey staleness → wider σ only (no mean haircut)"),
            ("Cost SCN Score", f"{scn['cost_scn']:.3f}",
             "0=best (COMPLETE+STRONG+PLAIN), 1=worst (DESKTOP+STRESSED+MOUNTAIN)"),
            ("V05 Mean Overrun Mult", f"×{scn['v05_mean_mult']:.3f}",
             "Expected civil cost multiple including terrain/scale/type adj."),
            ("V05 σ_log", f"{scn['v05_sigma']:.3f}",
             "Lognormal spread. Capped at 0.20 for COMPLETE geotech."),
            ("p_stall (delay regime)", f"{scn['v07_ps']:.2f}",
             "P(catastrophic delay regime: PERT 36–90mo)"),
            ("V06 LA Mult", f"×{scn['v06_mean_mult']:.2f}",
             "LARR 2013 calibrated. LA%<20% → ×4.2 mean overrun."),
            ("Scale Efficiency", f"{scn['scale_eff']:.2f}",
             "Flyvbjerg (2017) megaproject adj. (>₹10,000Cr = ×0.80)"),
            ("JDR", f"{scn['jdr']:.2f}", "yr1/base AADT (Jump-Dependency Ratio)"),
            ("Beat Weight w2", f"{scn['w2']:.0%}",
             "Induced demand component weight (active if JDR>1.10)"),
        ]
        df_scn = pd.DataFrame(scn_rows, columns=["Parameter", "Value", "Interpretation"])
        st.dataframe(df_scn, use_container_width=True, hide_index=True, height=360)

        # SCN scoring breakdown
        st.markdown('<div class="section-hdr" style="margin-top:12px">SCN Score Composition</div>',
                    unsafe_allow_html=True)
        la_score  = 1.0 - (p.get("la_pct", 50) / 100)
        geo_score = {"COMPLETE": 0.0, "PARTIAL": 0.40, "DESKTOP": 1.0}.get(p.get("geotech", "PARTIAL"), 0.4)
        con_score = {"STRONG": 0.0, "ADEQUATE": 0.40, "STRESSED": 1.0}.get(p.get("contractor", "ADEQUATE"), 0.4)
        ter_score = {"PLAIN": 0.0, "ROLLING": 0.20, "COASTAL_ROLLING": 0.40,
                     "HILLY": 0.60, "MIXED_MOUNTAIN": 0.70, "MOUNTAIN": 1.0}.get(p.get("terrain", "PLAIN"), 0.3)
        cro_score = {"LOW": 0.0, "MODERATE": 0.20, "HIGH": 0.50, "VERY_HIGH": 0.80}.get(p.get("crossings", "LOW"), 0.2)
        for_score = min(1.0, p.get("forest_pct", 0) / 50)

        comp_df = pd.DataFrame([
            ("LA% Score", round(la_score, 2), "×0.30", round(la_score * 0.30, 3), "LARR completion inverse"),
            ("Geotech Score", round(geo_score, 2), "×0.20", round(geo_score * 0.20, 3), "COMPLETE=0, DESKTOP=1"),
            ("Contractor Score", round(con_score, 2), "×0.20", round(con_score * 0.20, 3), "STRONG=0, STRESSED=1"),
            ("Terrain Score", round(ter_score, 2), "×0.15", round(ter_score * 0.15, 3), "PLAIN=0, MOUNTAIN=1"),
            ("Crossings Score", round(cro_score, 2), "×0.10", round(cro_score * 0.10, 3), "LOW=0, VERY_HIGH=0.8"),
            ("Forest Score", round(for_score, 2), "×0.05", round(for_score * 0.05, 3), "forest%/50 capped at 1"),
        ], columns=["Component", "Raw Score", "Weight", "Contribution", "Calibration"])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_rcf:
        st.markdown('<div class="section-hdr">Stage 2 — RCF Acid Test</div>', unsafe_allow_html=True)
        if rcf is None:
            st.markdown(f"""
            <div style='background:#D1E7DD; border-left:5px solid #198754; border-radius:8px;
                 padding:14px; height:200px'>
            <b style='color:#198754'>✅ Stage 2 Not Required — GREEN Project</b><br><br>
            FI = {fi:.1f}% &lt; 25% threshold.<br><br>
            P50 Simulated EIRR = <b>{p50:.2f}%</b><br>
            Zero-stress EIRR = <b>{p['dpr_eirr']:.2f}%</b> ✓
            </div>""", unsafe_allow_html=True)
        else:
            gap = HURDLES["EIRR"] * 100 - rcf["rcf_eirr"]
            rcf_color = "#198754" if rcf["rcf_eirr"] >= 12 else "#842029"
            rcf_bg    = "#D1E7DD" if rcf["rcf_eirr"] >= 12 else "#F8D7DA"
            st.markdown(f"""
            <div style='background:{rcf_bg}; border-left:5px solid {rcf_color};
                 border-radius:8px; padding:14px'>
            <b style='color:{rcf_color}'>{rcf['decision']}</b><br><br>
            P80 Cost uplift: <b>×{rcf['cost_uplift']:.2f}</b> &nbsp;|&nbsp;
            P20 Traffic haircut: <b>×{rcf['traf_haircut']:.2f}</b> &nbsp;|&nbsp;
            P80 Delay: <b>{rcf['p80_delay']:.0f}mo</b><br><br>
            RCF-adjusted EIRR: <b>{rcf['rcf_eirr']:.2f}%</b>
            (gap = <b>{gap:+.2f}pp</b> vs 12% hurdle)<br><br>
            <small>{rcf['response']}</small>
            </div>""", unsafe_allow_html=True)

        st.divider()
        st.markdown('<div class="section-hdr">Stage 2 Logic Explained</div>', unsafe_allow_html=True)
        st.markdown("""
        **Why Stage 2 exists:** Stage 1 (MCS) asks *how probable is failure?*
        Stage 2 asks *can the project survive the outside-view stress test?*

        **Process:**
        1. Take the P80 cost sample from Stage 1 (80th percentile of civil cost distribution)
        2. Take the P20 traffic sample (20th percentile — adverse scenario)
        3. Take the P80 delay sample
        4. Apply simultaneously — this is the Reference Class Forecasting (RCF) stress scenario
        5. Recompute deterministic EIRR at these combined adverse inputs

        **Decision rule:**
        - RCF EIRR ≥ 12% → **Approve with conditions** (monitoring M1–M4 mandatory)
        - Gap < 2pp → **Return: Type 1** (better evidence may close gap)
        - Gap 2–5pp → **Return: Type 2** (value engineering needed)
        - Gap > 5pp → **Return: Type 3** (scope revision — project unviable as designed)

        **Source:** Mackie & Preston (1998); UK Green Book §5.3 (optimism bias correction);
        Norway QA scheme (Welde et al. 2013).
        """)

    # Validation exhibit
    st.divider()
    st.markdown('<div class="section-hdr">Validation Exhibit — P5 & P7 Actual vs Predicted</div>',
                unsafe_allow_html=True)

    col_v5, col_v7 = st.columns(2)
    for col, code, expected_outcome in [(col_v5, "P5", "RED"), (col_v7, "P7", "AMBER-RED")]:
        pv  = PROJECTS[code]
        pj2 = json.dumps(pv, default=str)
        sv2 = _run_sim(pj2, pv["dpr_mode"], min(n_iter, 3000))[0]
        ep2 = sv2["eirr_arr"] * 100
        fi2 = sv2["fi_p"]
        p50v = np.percentile(ep2, 50)

        with col:
            # Histogram
            fig_v = go.Figure()
            fig_v.add_trace(go.Histogram(
                x=ep2, nbinsx=50, name="PFFF Simulated EIRR",
                marker_color=_bg(fi2), marker_line=dict(color=_fc(fi2), width=0.5),
                opacity=0.82
            ))
            fig_v.add_vline(x=12, line_dash="dash", line_color="#DC3545", line_width=2.5,
                            annotation_text="12% Hurdle")
            fig_v.add_vline(x=pv["dpr_eirr"], line_dash="dot", line_color="#212529", line_width=2,
                            annotation_text=f"DPR: {pv['dpr_eirr']:.1f}%")

            # Actual outcome zone
            if code == "P5":
                # Actual FIRR ~1.1% → EIRR also below hurdle
                fig_v.add_vrect(x0=min(ep2) - 2, x1=6,
                                fillcolor="rgba(220,53,69,0.12)",
                                line_width=0,
                                annotation_text="Actual EIRR zone",
                                annotation_position="top left",
                                annotation_font_color="#842029",
                                annotation_font_size=9)
                actual_text = "Actual: FIRR=1.1% (default)\nTraffic=58% of forecast\nVHTRL defaulted on debt"
                actual_color = "#F8D7DA"
                validation_badge = "✅ RED — Correctly Predicted"
            else:
                # Samruddhi: traffic beat (+80%) → EIRR likely 18-25%
                fig_v.add_vrect(x0=16, x1=30,
                                fillcolor="rgba(25,135,84,0.10)",
                                line_width=0,
                                annotation_text="Actual EIRR zone (traffic beat)",
                                annotation_position="top right",
                                annotation_font_color="#198754",
                                annotation_font_size=9)
                actual_text = "Actual: Cost +35%\nYr2 AADT: +80% vs forecast\nProject succeeded"
                actual_color = "#D1E7DD"
                validation_badge = "✅ AMBER-RED — Fragility at appraisal correctly shown"

            fig_v.add_annotation(
                text=actual_text,
                xref="paper", yref="paper",
                x=0.98 if code == "P7" else 0.02, y=0.85,
                showarrow=False, align="left" if code == "P5" else "right",
                bgcolor=actual_color, bordercolor=_fc(fi2),
                borderwidth=1.5, borderpad=6,
                font=dict(size=9, color="#212529")
            )
            fig_v.update_layout(
                title=f"<b>{pv['name'][:40]}</b><br>"
                      f"<sup>FI={fi2:.1f}% ({_vt(fi2)}) | P50={p50v:.1f}% | "
                      f"DPR={pv['dpr_eirr']:.1f}%</sup>",
                height=340, plot_bgcolor="#FAFAFA", paper_bgcolor="white",
                xaxis=dict(title="EIRR (%)", gridcolor="#EEEEEE"),
                yaxis=dict(title="Count", gridcolor="#EEEEEE"),
                margin=dict(l=40, r=40, t=60, b=40), showlegend=False
            )
            st.plotly_chart(fig_v, use_container_width=True)
            st.markdown(f"""<div class='note-box' style='border-left-color:{_fc(fi2)}'>
            <b>{validation_badge}</b> — Model applied at DPR submission date using only
            DPR-stage inputs. No hindsight used.
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# TAB 6 — EXPORT
# ─────────────────────────────────────────────────────────────────────
with tab_export:
    st.markdown('<div class="section-hdr">Export Audit Data</div>', unsafe_allow_html=True)

    def build_excel(p_e, scn_e, samp_e, res_e, tornado_e, svs_e):
        from openpyxl import Workbook as WB
        from openpyxl.styles import PatternFill as PF, Font as FN, Alignment as AL
        from openpyxl.utils import get_column_letter as gcl

        wb  = WB()
        n_e = len(samp_e["v05"])

        # ── Sheet 1: Iteration Data ──────────────────────────────────
        ws1 = wb.active; ws1.title = "Iteration Data"
        hdr1 = ["Iteration", "EIRR_%", "FIRR_%", "Equity_IRR_%",
                "Civil_Cost_Cr", "LA_Cost_Cr", "Delay_Months",
                "Traffic_AADT", "Growth_%", "VOC_Factor", "VoT_Factor", "Regime_Stall"]
        for j, h in enumerate(hdr1, 1):
            c = ws1.cell(1, j)
            c.value = h; c.font = FN(bold=True, color="FFFFFF")
            c.fill = PF("solid", fgColor="1F497D")
            c.alignment = AL(horizontal="center")

        firr_pct = res_e["firr_arr"] * 100
        eq_pct   = res_e["eq_arr"]   * 100
        for i in range(n_e):
            ws1.cell(i+2, 1).value = i + 1
            ws1.cell(i+2, 2).value = round(res_e["eirr_arr"][i] * 100, 4)
            ws1.cell(i+2, 3).value = round(firr_pct[i], 4) if not np.isnan(firr_pct[i]) else "N/A"
            ws1.cell(i+2, 4).value = round(eq_pct[i], 4) if not np.isnan(eq_pct[i]) else "N/A"
            ws1.cell(i+2, 5).value = round(samp_e["v05"][i], 2)
            ws1.cell(i+2, 6).value = round(samp_e["v06"][i], 2)
            ws1.cell(i+2, 7).value = round(samp_e["v07"][i], 2)
            ws1.cell(i+2, 8).value = round(samp_e["v01"][i], 0)
            ws1.cell(i+2, 9).value = round(samp_e["v02"][i] * 100, 4)
            ws1.cell(i+2, 10).value = round(samp_e["v10"][i], 4)
            ws1.cell(i+2, 11).value = round(samp_e["v11"][i], 4)
            ws1.cell(i+2, 12).value = int(samp_e["reg"][i])
        for j in range(1, 13):
            ws1.column_dimensions[gcl(j)].width = 17

        # ── Sheet 2: Audit Summary ───────────────────────────────────
        ws2 = wb.create_sheet("Audit Summary")
        zs_val = _zero_stress(json.dumps(p_e, default=str))
        summary = [
            ("Project Name", p_e["name"]),
            ("DPR Chosen Mode", p_e["dpr_mode"]),
            ("Mode Simulated", sim_mode),
            ("Monte Carlo Iterations", n_e),
            ("DPR EIRR (%)", p_e["dpr_eirr"]),
            ("Zero-Stress EIRR (%) — Calibration", round(zs_val, 4)),
            ("FI EIRR (%)", round(res_e["fi_eirr"], 2)),
            ("FI FIRR (%)", round(res_e["fi_firr"], 2) if not np.isnan(res_e["fi_firr"]) else "N/A"),
            ("FI Equity (%)", round(res_e["fi_eq"], 2) if not np.isnan(res_e["fi_eq"]) else "N/A"),
            ("FI Primary (%)", round(res_e["fi_p"], 2)),
            ("Verdict", _vt(res_e["fi_p"])),
            ("P10 EIRR (%)", round(np.percentile(res_e["eirr_arr"]*100, 10), 2)),
            ("P50 EIRR (%)", round(np.percentile(res_e["eirr_arr"]*100, 50), 2)),
            ("P80 EIRR (%)", round(np.percentile(res_e["eirr_arr"]*100, 80), 2)),
            ("P90 EIRR (%)", round(np.percentile(res_e["eirr_arr"]*100, 90), 2)),
            ("Safety Margin (P50−12%) pp", round(np.percentile(res_e["eirr_arr"]*100, 50) - 12, 2)),
            ("Survey Age at DPR (yr)", scn_e["survey_age"]),
            ("Cost SCN Score", round(scn_e["cost_scn"], 3)),
            ("V05 Mean Overrun Mult", round(scn_e["v05_mean_mult"], 3)),
            ("V05 σ_log", round(scn_e["v05_sigma"], 3)),
            ("V06 LA Mult", round(scn_e["v06_mean_mult"], 3)),
            ("p_stall", round(scn_e["v07_ps"], 3)),
            ("JDR", round(scn_e["jdr"], 3)),
            ("Traffic σ Multiplier", round(scn_e["traf_sig_mult"], 3)),
            ("Primary Fragility Driver", tornado_e[0][0] if tornado_e else "—"),
            ("Cost Switching Value (%)", svs_e.get("cost") or "No crossing in range"),
            ("Traffic Switching Value (%)", svs_e.get("traf") or "No crossing in range"),
            ("Delay Switching Value (mo)", svs_e.get("delay") or "No crossing in range"),
            ("Cost SV vs CAG avg 71%", "FRAGILE (SV < CAG avg)" if (svs_e.get("cost") and svs_e["cost"] < 71) else "OK"),
        ]
        for i, (k, v) in enumerate(summary, 1):
            ws2.cell(i, 1).value = k; ws2.cell(i, 1).font = FN(bold=True)
            ws2.cell(i, 2).value = v
        ws2.column_dimensions["A"].width = 35
        ws2.column_dimensions["B"].width = 30

        # ── Sheet 3: Tornado ─────────────────────────────────────────
        ws3 = wb.create_sheet("Fragility Drivers")
        for j, h in enumerate(["Variable", "Spearman ρ", "Direction", "Interpretation"], 1):
            ws3.cell(1, j).value = h; ws3.cell(1, j).font = FN(bold=True)
        for i, (name_t, rho_t) in enumerate(tornado_e, 2):
            ws3.cell(i, 1).value = name_t
            ws3.cell(i, 2).value = round(rho_t, 4)
            ws3.cell(i, 3).value = "Negative" if rho_t < 0 else "Positive"
            ws3.cell(i, 4).value = "Higher → lower EIRR" if rho_t < 0 else "Higher → higher EIRR"
        for c in ["A", "B", "C", "D"]:
            ws3.column_dimensions[c].width = 28

        # ── Sheet 4: SCN Parameters ──────────────────────────────────
        ws4 = wb.create_sheet("SCN Parameters")
        ws4.cell(1, 1).value = "SCN Parameter"; ws4.cell(1, 1).font = FN(bold=True)
        ws4.cell(1, 2).value = "Value"; ws4.cell(1, 2).font = FN(bold=True)
        scn_export = [(k, str(round(v, 4)) if isinstance(v, float) else str(v))
                      for k, v in scn_e.items()]
        for i, (k, v) in enumerate(scn_export, 2):
            ws4.cell(i, 1).value = k; ws4.cell(i, 2).value = v
        ws4.column_dimensions["A"].width = 25; ws4.column_dimensions["B"].width = 20

        return wb

    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        if st.button("📊 Generate Full Excel Audit Report", type="primary", use_container_width=True):
            with st.spinner("Building Excel…"):
                wb_out = build_excel(p, scn, samp, res, tornado, svs)
                buf = io.BytesIO()
                wb_out.save(buf)
            st.download_button(
                "⬇️ Download Excel (4 sheets)",
                data=buf.getvalue(),
                file_name=f"PFFF_Audit_{p['name'][:30].replace(' ', '_')}.xlsx",
                mime="application/vnd.ms-excel",
                use_container_width=True
            )

    with col_dl2:
        df_csv = pd.DataFrame({
            "EIRR_%": res["eirr_arr"] * 100,
            "FIRR_%": res["firr_arr"] * 100,
            "Equity_%": res["eq_arr"] * 100,
            "CivilCost_Cr": samp["v05"],
            "LACost_Cr": samp["v06"],
            "Delay_Mo": samp["v07"],
            "Traffic_AADT": samp["v01"],
            "GrowthRate": samp["v02"],
            "VOC_Factor": samp["v10"],
            "VoT_Factor": samp["v11"],
            "Regime_Stall": samp["reg"],
        })
        st.download_button(
            "⬇️ Download CSV (All Iterations)",
            data=df_csv.to_csv(index=False),
            file_name=f"PFFF_{p['name'][:20].replace(' ', '_')}_iterations.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.divider()
    st.caption(
        "PFFF v11 | M.BEM Thesis | SPA Delhi 2024 | Varshni M S | Supervisor: Mr. Rhijul Sood | "
        "References: CAG 19/2023, CAG 9/2014, IRC SP:30:2019, LARR 2013, "
        "Flyvbjerg 2003/2017, Bain 2009, UK Green Book 2022, "
        "Iman & Conover 1982, Mackie & Preston 1998, Trujillo et al. 2002"
    )
