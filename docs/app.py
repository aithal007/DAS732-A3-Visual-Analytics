"""
Interactive demonstrator for the DAS732 A3 visual analytics workflow.
    python src/run_all.py      (once, to create outputs/ and data/processed/)
    streamlit run app.py
Also runs in the browser (GitHub Pages) through stlite: see src/build_pages.py.

Tabs follow the unrolled workflow: Workflow -> Data -> Iteration 1 (explore, mine, model) ->
Feedback loop -> Iteration 2 (archetypes, models) -> Forecast & drift -> Answer
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROC, OUT, IMG = ROOT / "data" / "processed", ROOT / "outputs", ROOT / "images"
TARGET = "internet_users_share_pct"

# ---------------------------------------------------------------- design tokens
NAVY, INK, MUTED, LINE, SURF = "#14213D", "#1F2328", "#6E7781", "#D0D7DE", "#F6F8FA"
BLUE, ORANGE, RED, GREEN, PINK = "#2A78D6", "#E69F00", "#C0392B", "#009E73", "#CC79A7"
REGION_COLORS = {"Africa": "#E69F00", "Asia": "#56B4E9", "Europe": "#009E73", "North America": "#CC79A7",
                 "South America": "#D55E00", "Oceania": "#0072B2", "Other": "#999999"}
ARCH = {0: ("T0 late starters", "#E69F00"), 1: ("T1 S-curve majority", "#56B4E9"),
        2: ("T2 early saturators", "#009E73")}
CLUS = {"0": "#E69F00", "1": "#56B4E9", "2": "#009E73"}
STAGE = {"D": BLUE, "V": ORANGE, "M": GREEN, "K": PINK, "LOOP": RED}
TRACK = ["D1", "V1", "M1", "K1", "LOOP", "D2", "V2", "M2", "K2"]   # one workflow, unrolled

pio.templates["a3"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK),
    colorway=["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"],
    paper_bgcolor="white", plot_bgcolor="white",
    xaxis=dict(gridcolor="#EEF1F4", linecolor=LINE, zeroline=False, ticks="outside", tickcolor=LINE),
    yaxis=dict(gridcolor="#EEF1F4", linecolor=LINE, zeroline=False),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK, size=12)),
    legend=dict(orientation="h", y=-0.18, x=0, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10, r=10, t=10, b=10)))
pio.templates.default = "plotly_white+a3"

st.set_page_config(page_title="From Snapshots to Trajectories", page_icon="🌐", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, .stText, button, input {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
.block-container {{ padding-top: 1.0rem; padding-bottom: 3rem; max-width: 1400px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
/* sidebar */
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E6EDF3 !important; }}
section[data-testid="stSidebar"] .sb-q {{ background: rgba(255,255,255,.07); border-left: 3px solid {RED};
   padding: 10px 12px; border-radius: 6px; font-size: .9rem; line-height: 1.45; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb] div,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb] span,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] div,
section[data-testid="stSidebar"] [data-baseweb="select"] input {{ color: {INK} !important;
   -webkit-text-fill-color: {INK} !important; opacity: 1 !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background: white !important; border-radius: 8px; }}
/* hero */
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1F3A68 60%, #2A78D6 140%); border-radius: 16px;
   padding: 26px 30px 22px 30px; color: white; margin-bottom: 18px; position: relative; overflow: hidden; }}
.hero:after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
   border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,.12), rgba(255,255,255,0) 70%); }}
.hero .kicker {{ font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; opacity: .75; font-weight: 600; }}
.hero h1 {{ font-size: 2.35rem; font-weight: 800; margin: 4px 0 6px 0; color: white; letter-spacing: -.02em; }}
.hero p {{ font-size: 1.05rem; opacity: .9; margin: 0; max-width: 900px; }}
/* kpi */
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 14px; margin: 0 0 18px 0; }}
.kpi {{ background: white; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px;
   box-shadow: 0 1px 2px rgba(20,33,61,.06); }}
.kpi .lab {{ font-size: .78rem; color: {MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }}
.kpi .val {{ font-size: 2.0rem; font-weight: 800; color: {INK}; line-height: 1.15; margin: 4px 0; }}
.kpi .pill {{ display: inline-block; font-size: .78rem; font-weight: 600; padding: 2px 9px; border-radius: 999px; }}
.good {{ background: #E6F4EA; color: #1A7F37; }} .bad {{ background: #FDECEA; color: {RED}; }}
.neu {{ background: #EEF4FC; color: {BLUE}; }}
/* tracker */
.track {{ display: flex; gap: 6px; flex-wrap: wrap; margin: 2px 0 14px 0; }}
.track span {{ font-size: .74rem; font-weight: 700; padding: 4px 10px; border-radius: 999px; background: #EDF0F3;
   color: {MUTED}; }}
/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: none; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ background: {SURF}; border: 1px solid {LINE}; border-radius: 999px;
   padding: 6px 14px; height: auto; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ background: {NAVY}; color: white !important; border-color: {NAVY}; }}
.stTabs [aria-selected="true"] p {{ color: white !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
/* cards */
.card-h {{ font-weight: 700; font-size: 1.02rem; color: {INK}; margin: 2px 0 0 0; }}
.card-s {{ font-size: .86rem; color: {MUTED}; margin: 0 0 6px 0; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px !important; background: white;
   box-shadow: 0 1px 2px rgba(20,33,61,.05); }}
/* observation / cause / inference */
.oci {{ display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 12px; margin-top: 8px; }}
.oci div {{ background: white; border: 1px solid {LINE}; border-left-width: 5px; border-radius: 10px;
   padding: 10px 14px; font-size: .92rem; line-height: 1.45; }}
.oci b {{ display: block; font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 3px; }}
.o {{ border-left-color: {BLUE} !important; }} .o b {{ color: {BLUE}; }}
.c {{ border-left-color: {ORANGE} !important; }} .c b {{ color: #B07800; }}
.i {{ border-left-color: {RED} !important; }} .i b {{ color: {RED}; }}
.foot {{ color: {MUTED}; font-size: .8rem; margin-top: 30px; border-top: 1px solid {LINE}; padding-top: 10px; }}
@media (max-width: 900px) {{ .kpis, .oci {{ grid-template-columns: 1fr; }} .hero h1 {{ font-size: 1.6rem; }} }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def tracker(active):
    html = ""
    for t in TRACK:
        k = "LOOP" if t == "LOOP" else t[0]
        on = t in active
        style = f"background:{STAGE[k]};color:white" if on else ""
        html += f'<span style="{style}">{"feedback loop" if t == "LOOP" else t}</span>'
    st.markdown(f'<div class="track">{html}</div>', unsafe_allow_html=True)


def oci(o, c, i):
    st.markdown(f'<div class="oci"><div class="o"><b>Observation</b>{o}</div><div class="c"><b>Cause</b>{c}</div>'
                f'<div class="i"><b>Inference</b>{i}</div></div>', unsafe_allow_html=True)


def gallery(title, files):
    with st.expander(title):
        cols = st.columns(2)
        for i, (fn, cap) in enumerate(files):
            cols[i % 2].image(str(IMG / fn), caption=cap, width="stretch")


def card(title, sub=None):
    box = st.container(border=True)
    box.markdown(f'<p class="card-h">{title}</p>' + (f'<p class="card-s">{sub}</p>' if sub else ""),
                 unsafe_allow_html=True)
    return box


def show(fig, h=420, box=None):
    fig.update_layout(height=h)
    (box or st).plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _tab(name):
    """parquet locally; CSV in the in-browser (GitHub Pages / stlite) build"""
    p = PROC / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(PROC / f"{name}.csv")


@st.cache_data
def load():
    rd = lambda f: pd.read_csv(OUT / f)  # noqa: E731
    return {
        "panel": _tab("panel_iteration2"), "raw": pd.read_csv(ROOT / "data" / "raw" / "master_dataset.csv"),
        "i1": _tab("p3_iter1_oof"), "i2": _tab("p3_iter2_oof"), "fc": _tab("p3_forecast_holdout"),
        "cv": pd.read_csv(OUT / "p3_cv_results.csv", index_col=0),
        "reg": pd.read_csv(OUT / "p3_regional_rmse_same_rows.csv", index_col=0),
        "psi": rd("p3_psi_drift.csv"), "arts": rd("p1_artifact_log.csv"), "it1": rd("iter1_assignments.csv"),
        "it2": rd("iter2_assignments.csv"), "fits": rd("p1_logistic_fits.csv"), "sp": rd("p1_spearman_by_year.csv"),
        "sig": rd("p1_sigma_convergence.csv"), "beta": rd("p1_beta_convergence.csv"),
        "cov": pd.read_csv(OUT / "p1_coverage_by_year.csv", index_col=0), "tsne": rd("iter2_tsne_embedding.csv"),
        "calib": rd("p3_interval_calibration.csv"), "m": json.load(open(OUT / "p3_model_metrics.json")),
    }


D = load()
fm, cv = D["m"]["forecast"], D["cv"]
I1 = cv.loc["I1 HistGBM (raw, complete case)", "rmse_mean"]
I2 = cv.loc["I2 HistGBM (engineered + MICE), same rows as I1", "rmse_mean"]
regions_of = D["panel"].drop_duplicates("code").set_index("code").region

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🌐 Team Plot Twist")
    st.caption("DAS732 Data Visualization · IIIT Bangalore · Term 1, 2026-27 · Assignment 3")
    st.markdown('<div class="sb-q"><b>A3 question</b><br>Can infrastructure and history explain and forecast which '
                'countries get online, and does feeding each iteration\'s inferences back into the data change the '
                'answer?<br><br><b>W1</b> statistics · Parikshith<br><b>W2</b> unsupervised · Sindhoor<br>'
                '<b>W3</b> supervised · Varshith</div>', unsafe_allow_html=True)
    st.write("")
    it = st.radio("Model views show", ["Iteration 1 (raw)", "Iteration 2 (transformed)"], index=1)
    countries_all = sorted(D["fc"].entity.unique())
    focus = st.selectbox("Focus country", countries_all, index=countries_all.index("India"))
    st.write("")
    st.caption("Data: OWID Internet panel (A1), 217 countries, 1960-2025. Every model score is out-of-fold "
               "(countries held out) or out-of-time (2021-25 held out).")
ITER2 = it.startswith("Iteration 2")

# ---------------------------------------------------------------- hero + KPIs
st.markdown("""<div class="hero"><div class="kicker">Three visual analytics workflows · one feedback loop each</div>
<h1>From Snapshots to Trajectories</h1>
<p>Did mobile leapfrogging close the digital divide? Three unrolled Keim workflows on the OWID internet
panel (statistics, clustering, prediction), each with written hypotheses, its figures plugged in, a feedback loop
that transforms the data, and a second iteration that learns what the first could not.</p></div>""", unsafe_allow_html=True)

st.markdown(f"""<div class="kpis">
<div class="kpi"><div class="lab">Africa's take-off delay</div><div class="val">11.9 yrs</div>
  <span class="pill neu">behind Europe · p = 1e-15</span></div>
<div class="kpi"><div class="lab">Model error, same rows</div><div class="val">{I2:.2f} pp</div>
  <span class="pill good">▼ {I1 - I2:.2f} vs iteration 1 ({(I2 - I1) / I1:+.0%})</span></div>
<div class="kpi"><div class="lab">Archetype separation</div><div class="val">0.52</div>
  <span class="pill good">▲ silhouette vs 0.35 snapshot</span></div>
<div class="kpi"><div class="lab">80% interval coverage</div><div class="val">{fm['coverage_80_cqr']:.0%}</div>
  <span class="pill bad">raw was {fm['coverage_80_quantile']:.0%}</span> <span class="pill good">conformal fixes it</span></div>
</div>""", unsafe_allow_html=True)

tabs = st.tabs(["🧭 Workflow", "🗂️ Data", "📈 Explore · W1", "🧩 Mine · W2", "🎯 Baseline model · W3",
                "🔁 Feedback loop", "🧬 Archetypes · W2", "⚙️ Iteration 2 models · W3", "🔮 Forecast & drift · W3",
                "🎛️ What if?", "✅ Answer"])

# ================================================================ 0 workflow
with tabs[0]:
    tracker(TRACK)
    DIAGRAMS = {
        "Main workflow (V0)": ("V0_workflow_architecture.png",
                               "One main question, three unrolled workflows, one synthesis"),
        "W1 Statistics · Parikshith": ("W1_workflow_statistics.png",
                                       "hypotheses, plugged-in figures, numbered path, feedback loop T"),
        "W2 Unsupervised · Sindhoor": ("W2_workflow_unsupervised.png",
                                       "snapshot → trajectories under DTW"),
        "W3 Supervised · Varshith": ("W3_workflow_supervised.png",
                                     "history features, fair comparison, drift, conformal forecast"),
    }
    pick = st.radio("Diagram", list(DIAGRAMS), horizontal=True, label_visibility="collapsed")
    fname, sub = DIAGRAMS[pick]
    b = card(pick, sub)
    if fname.startswith("W"):
        _, mid, _ = b.columns([0.12, 1, 0.12])
        mid.image(str(IMG / fname), width="stretch")
    else:
        b.image(str(IMG / fname), width="stretch")
    oci("Keim's diamond drawn as a cycle has self-loops and cannot show which pass produced which inference.",
        "A second iteration is only meaningful if the first iteration's knowledge visibly changes the data.",
        "Unroll each workflow: D1 → V1 → M1 → K1, one red feedback edge carrying the transformation T, then "
        "D2 → V2 → M2 → K2. Each diagram carries its hypotheses, its figures and its analysis path.")

# ================================================================ 1 data
with tabs[1]:
    tracker(["D1"])
    c1, c2 = st.columns([1.5, 1])
    with c1:
        b = card("Coverage by year (data quality)", "% of all 217 countries observed")
        cov = D["cov"]
        fig = go.Figure(go.Heatmap(z=cov.values, x=cov.columns.astype(int), y=cov.index, colorscale="Blues",
                                   zmin=0, zmax=100, hovertemplate="%{y}<br>%{x}: %{z:.0f}%<extra></extra>",
                                   colorbar=dict(title="%", thickness=10)))
        show(fig, 330, b)
    with c2:
        b = card("Artefacts removed by the feedback loop", "10 cells, two transparent rules")
        b.dataframe(D["arts"][["entity", "year", "variable", "value"]].round(1), hide_index=True, height=300)
    oci("Broadband starts around 2000, ownership exists only in survey years, and 2025 is nearly empty. Rows without "
        "an ownership survey have a median 50% online against 75% with one.",
        "Surveys and broadband statistics are collected less often in less-connected countries.",
        "Data are missing not at random: complete cases in iteration 1, in-fold MICE plus missingness flags in "
        "iteration 2.")

# ================================================================ 2 explore
with tabs[2]:
    tracker(["D1", "V1"])
    c1, c2 = st.columns([1.15, 1])
    with c1:
        b = card("Diffusion S-curves (V1)", "observed series with fitted logistic curves")
        sel = b.multiselect("Countries", sorted(D["panel"].entity.unique()),
                            default=list(dict.fromkeys(["India", "Kenya", "Germany", "Brazil", focus])))
        sub = D["panel"][D["panel"].entity.isin(sel) & (D["panel"].year >= 1990)]
        fig = px.line(sub, x="year", y=TARGET, color="entity", markers=True, labels={TARGET: "internet users (%)"})
        fits = D["fits"].set_index("entity")
        tt = np.linspace(1990, 2030, 200)
        for c in sel:
            if c in fits.index:
                L, k, t0 = fits.loc[c, ["L_saturation", "k_growth", "t0_takeoff"]]
                fig.add_scatter(x=tt, y=L / (1 + np.exp(-k * (tt - t0))), mode="lines", showlegend=False,
                                line=dict(dash="dot", width=1.4, color=MUTED),
                                hovertemplate=f"{c} logistic · take-off {t0:.0f} · k {k:.2f}<extra></extra>")
        fig.update_yaxes(range=[0, 100])
        show(fig, 390, b)
    with c2:
        b = card("Is the divide closing? (convergence)", "absolute spread and relative inequality, each indexed to its peak")
        sg = D["sig"]
        fig = go.Figure([
            go.Scatter(x=sg.year, y=sg.sd / sg.sd.max() * 100, name="s.d. (absolute spread)",
                       line=dict(color=INK, width=3)),
            go.Scatter(x=sg.year, y=sg.gini / sg.gini.max() * 100, name="Gini (relative inequality)",
                       line=dict(color=ORANGE, width=3, dash="dash")),
            go.Scatter(x=sg.year, y=sg.gap_eu_af, name="Europe − Africa gap (pp)", line=dict(color=RED, width=2))])
        fig.update_yaxes(title="index / pp", range=[0, 110])
        show(fig, 445, b)
    c1, c2 = st.columns(2)
    with c1:
        b = card("What correlates with internet use, by year (V2)", "Spearman ρ with 95% country-bootstrap bands")
        sp = D["sp"].dropna()
        fig = go.Figure()
        for ind, col, name in [("broadband_subs_per100", BLUE, "Fixed broadband"),
                               ("mobile_subs_per100", ORANGE, "Mobile subscriptions"),
                               ("telephone_lines_per100", MUTED, "Landlines")]:
            g = sp[sp.indicator == ind]
            fig.add_scatter(x=list(g.year) + list(g.year[::-1]), y=list(g.hi) + list(g.lo[::-1]), fill="toself",
                            fillcolor=col, opacity=0.15, line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=g.year, y=g.rho, name=name, line=dict(color=col, width=3))
        fig.update_yaxes(range=[0, 1.02], title="Spearman ρ")
        show(fig, 360, b)
    with c2:
        b = card("Headroom closed 2014→2024 (convergence)", "each dot a country; hover for names")
        bt = D["beta"].copy()
        bt["entity"] = bt.code.map(D["panel"].drop_duplicates("code").set_index("code").entity)
        bt["closed_pct"] = bt.closed * 100
        fig = px.scatter(bt, x="y14", y="closed_pct", color="region", hover_name="entity",
                         color_discrete_map=REGION_COLORS,
                         labels={"y14": "internet users 2014 (%)", "closed_pct": "share of remaining gap closed (%)"})
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
        show(fig, 360, b)
    oci("Same S-curve everywhere, Africa 11.9 years behind Europe. Gini fell 0.81 → 0.19, but the absolute gap peaked "
        "in 2014 (64 pp) and countries that started low closed less of their headroom (ρ = +0.52).",
        "Regions entered one diffusion process at different times; mobile saturated everywhere, so it stopped "
        "varying (ρ 0.88 → 0.42) while broadband still does (0.80).",
        "The divide is a delay that is narrowing only in relative terms; late starters are not catching up.")

    gallery("W1 evidence figures: iteration 1 and iteration 2 (V1d, V1c, V1e, V1f, V2, V3)", [
        ("V1d_takeoff_map.png", "V1d where: take-off year on the map"),
        ("V1c_takeoff_alignment.png", "V1c iteration 2: aligned at own take-off, one S-curve"),
        ("V1e_headroom_closing.png", "V1e is the gap closing? raw levels vs headroom"),
        ("V1f_leapfrog_test.png", "V1f leapfrog test: skipped landlines, still behind"),
        ("V2_floor_effect_decoupling.png", "V2 broadband floor, mobile decoupling"),
        ("V3_multisim_inflation.png", "V3 SIMs per owner, Fiji")])

# ================================================================ 3 mine
with tabs[3]:
    tracker(["M1", "V1"])
    it1 = D["it1"].copy()
    c1, c2 = st.columns([1.35, 1])
    with c1:
        b = card("2024 snapshot clusters (V5) and anomalies (V6)", "bubble size = anomaly score")
        method = b.radio("Clustering method", ["iter1_kmeans", "iter1_gmm", "iter1_ward"], horizontal=True,
                         format_func=lambda m: m.replace("iter1_", "").upper())
        it1["cluster"] = it1[method].astype(int).astype(str)
        fig = px.scatter(it1, x="broadband_subs_per100", y=TARGET, color="cluster", color_discrete_map=CLUS,
                         size=(it1.anomaly_combined.clip(0.05) ** 3) * 40 + 4, hover_name="name",
                         hover_data={"reason": True, "anomaly_rank": True, "mobile_subs_per100": ":.0f"},
                         labels={"broadband_subs_per100": "fixed broadband /100", TARGET: "internet users (%)"})
        show(fig, 430, b)
    with c2:
        b = card("Top anomalies", "Isolation Forest + LOF, rank-averaged")
        b.dataframe(it1.sort_values("anomaly_rank").head(12)[["anomaly_rank", "name", "reason"]]
                    .rename(columns={"anomaly_rank": "rank"}), hide_index=True, height=440)
    oci("k = 3 archetypes ordered by connectivity (broadband medians 1 / 20 / 39 per 100), bootstrap ARI 0.64. Fiji "
        "is the top anomaly for both detectors; Ward's third cluster is only Fiji and Hong Kong.",
        "Countries differ mostly in fixed infrastructure; one recording error distorts a single-year snapshot.",
        "Snapshot archetypes reproduce A1 but are fragile, and Fiji 2023-24 is an error to remove (K1.1).")

    gallery("W2 evidence figures: stability and anomaly persistence (V5b, V6b, V6c)", [
        ("V5b_bootstrap_coassignment.png", "V5b bootstrap co-assignment"),
        ("V6b_anomaly_persistence.png", "V6b persistent vs transient anomalies"),
        ("V6c_anomaly_why.png", "V6c why each anomaly is unusual")])

# ================================================================ 4 baseline
with tabs[4]:
    tracker(["M1", "V1", "K1"])
    c1, c2 = st.columns([1, 1])
    i1 = D["i1"]
    with c1:
        b = card("Out-of-fold predictions, raw infrastructure (V7)", f"HistGBM RMSE {I1:.2f} pp, countries held out")
        fig = px.scatter(i1.sample(1500, random_state=1), x=TARGET, y="pred_gbm_i1", color="region",
                         color_discrete_map=REGION_COLORS, opacity=0.6, hover_name="entity",
                         labels={TARGET: "actual (%)", "pred_gbm_i1": "predicted (%)"})
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color=MUTED, dash="dash"))
        show(fig, 400, b)
    with c2:
        b = card("Residuals by region", "actual − predicted, percentage points")
        fig = px.box(i1, x="residual_i1", y="region", color="region", color_discrete_map=REGION_COLORS,
                     points=False, labels={"residual_i1": "residual (pp)", "region": ""})
        fig.update_layout(showlegend=False)
        show(fig, 400, b)
    oci("Raw infrastructure explains 86% of variance for unseen countries; error is 12-14 pp above 10% adoption. "
        "Shuffling mobile costs 0.02 R², broadband about 1.0.",
        "Raw inputs carry no history and inflated mobile counts.",
        "The model needs cleaned mobile, a broadband floor and history features (K1.2-K1.4).")

# ================================================================ 5 loop
with tabs[5]:
    tracker(["K1", "LOOP", "D2"])
    arts = D["arts"]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        b = card("Inspect a removed cell", "raw (iteration 1) against cleaned (iteration 2)")
        c = b.selectbox("Country", sorted(arts.entity.unique()), index=sorted(arts.entity.unique()).index("Fiji"))
        v = arts[arts.entity == c].variable.iloc[0]
        raw = D["raw"][(D["raw"].entity == c) & (D["raw"].year >= 2005)]
        cl = D["panel"][(D["panel"].entity == c) & (D["panel"].year >= 2005)]
        fig = go.Figure([go.Scatter(x=raw.year, y=raw[v], name="raw", line=dict(dash="dot", color=RED, width=2)),
                         go.Scatter(x=cl.year, y=cl[v], name="cleaned", mode="lines+markers",
                                    line=dict(color=BLUE, width=3))])
        fig.update_yaxes(title=v)
        show(fig, 360, b)
    with c2:
        b = card("Inference → transformation", "the feedback loop in one table")
        b.markdown("""
| K1 inference | Transformation T |
|---|---|
| Fiji 2023-24 is an artefact | T1: two rules, 10 cells removed |
| SIMs ≠ people | T2: SIMs per owner, mobile capped at 100 |
| History matters | T2: landline peak, decline, years since mobile overtook landlines · T3: 2000-25 trajectories |
| Broadband floor, MNAR gaps | T2: log broadband, zero flag · T3: in-fold MICE + flags |
""")
    oci("Ten cells are removed; history features correlate 0.74-0.75 with internet use at near-full coverage; "
        "SIMs per owner ≈ 0.", "Each K1 inference names what was wrong or missing in the raw data.",
        "Every engineered feature is past-only and never uses the target, so iteration 2 is leakage-free.")

# ================================================================ 6 archetypes
with tabs[6]:
    tracker(["D2", "M2", "V2"])
    c1, c2 = st.columns([1, 1])
    with c1:
        b = card("Trajectory map (interactive)", "t-SNE of DTW distances · size = 2025 internet share")
        ts = D["tsne"].copy()
        ts["archetype"] = ts.traj_cluster.map(lambda k: ARCH[int(k)][0])
        fig = px.scatter(ts, x="tsne_x", y="tsne_y", color="archetype", size="internet_2025", size_max=16,
                         hover_name="entity", color_discrete_map={v[0]: v[1] for v in ARCH.values()},
                         hover_data={"tsne_x": False, "tsne_y": False, "internet_2025": ":.0f"})
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        show(fig, 430, b)
    with c2:
        b = card("Curves of one archetype", "pick an archetype; the focus country is highlighted")
        arch = b.radio("Archetype", [0, 1, 2], format_func=lambda k: ARCH[k][0], horizontal=True)
        codes = D["it2"].loc[D["it2"].traj_cluster == arch, "code"]
        sub = D["panel"][D["panel"].code.isin(codes) & D["panel"].year.between(2000, 2025)]
        fig = go.Figure()
        for code_, g in sub.groupby("code"):
            fig.add_scatter(x=g.year, y=g[TARGET], mode="lines", line=dict(color=ARCH[arch][1], width=1),
                            opacity=0.35, name=g.entity.iloc[0], showlegend=False,
                            hovertemplate=f"{g.entity.iloc[0]}: %{{y:.0f}}%<extra></extra>")
        f = D["panel"][(D["panel"].entity == focus) & D["panel"].year.between(2000, 2025)]
        fig.add_scatter(x=f.year, y=f[TARGET], mode="lines", line=dict(color=INK, width=4), name=focus)
        fig.update_yaxes(range=[0, 100], title="internet users (%)")
        show(fig, 400, b)
    b = card("Snapshot vs trajectory (V8)", "static figure from the report")
    b.image(str(IMG / "V8_trajectory_archetypes.png"), width="stretch")
    oci("Three archetypes (43 / 113 / 25 countries), silhouette 0.52 against 0.35 for snapshot labels; 37 of 133 "
        "countries change group; two thirds of Africa are late starters.",
        "Countries at the same 2024 level got there along different paths.",
        "Archetypes are paths, not positions, and they form one continuum ordered by timing.")

    gallery("W2 evidence figures: why DTW and what moved (V8a, V8d)", [
        ("V8a_dtw_alignment.png", "V8a DTW vs same-year distance"),
        ("V8d_iteration_embedding.png", "V8d countries that moved between iterations")])

# ================================================================ 7 models
with tabs[7]:
    tracker(["M2", "V2"])
    c1, c2 = st.columns([1.35, 1])
    with c1:
        b = card(f"Out-of-fold residual map · {it}", "blue = more online than infrastructure predicts")
        yr = b.slider("Year", 2005, 2024, 2020)
        if ITER2:
            r = D["i2"][D["i2"].year == yr][["code", "entity", "residual_i2"]].rename(columns={"residual_i2": "res"})
        else:
            r = D["i1"][D["i1"].year == yr][["code", "entity", "residual_i1"]].rename(columns={"residual_i1": "res"})
        fig = px.choropleth(r, locations="code", color=r.res.clip(-20, 20), hover_name="entity",
                            color_continuous_scale="RdBu", range_color=(-20, 20),
                            labels={"color": "actual − predicted (pp)"})
        fig.update_geos(showframe=False, projection_type="natural earth", showcoastlines=False,
                        landcolor="#EEF1F4", showcountries=True, countrycolor="white")
        fig.update_layout(coloraxis_colorbar=dict(thickness=10, len=0.6))
        show(fig, 400, b)
        b.markdown(f"**RMSE in {yr}: {np.sqrt(np.mean(r.res ** 2)):.2f} pp**")
    with c2:
        b = card("Regional RMSE on identical rows (V10)", "grey = iteration 1, blue = iteration 2")
        reg = D["reg"].drop(index="Other", errors="ignore").reset_index().melt(
            id_vars="region", value_vars=["rmse_i1", "rmse_i2"], var_name="iteration", value_name="RMSE")
        reg["iteration"] = reg.iteration.map({"rmse_i1": "Iteration 1", "rmse_i2": "Iteration 2"})
        fig = px.bar(reg, y="region", x="RMSE", color="iteration", barmode="group", orientation="h",
                     color_discrete_map={"Iteration 1": "#9AA4AE", "Iteration 2": BLUE}, labels={"region": ""})
        show(fig, 455, b)
    oci(f"On identical rows RMSE falls {I1:.2f} → {I2:.2f} pp (−14%), most in Asia (−21%) and Africa (−18%); "
        "partial dependence shows a flat broadband floor below 3 per 100 and a 12 pp landline-history lift.",
        "History features help where paths differ most; ablations show the features, not imputation, carry the gain.",
        "Feeding K1 back improves prediction for unseen countries, measured fairly.")

# ================================================================ 8 forecast
with tabs[8]:
    tracker(["D2", "V2", "M2"])
    c1, c2 = st.columns([1.2, 1])
    with c1:
        b = card(f"{focus}: cone of uncertainty (V12)", "trained on ≤ 2020, red dots were hidden from the model")
        band = b.radio("Interval", ["raw quantile", "conformal (CQR)"], horizontal=True, index=1)
        h = D["panel"][(D["panel"].entity == focus) & (D["panel"].year.between(2000, 2020))]
        f = D["fc"][D["fc"].entity == focus].sort_values("year")
        lo, hi = ("q10", "q90") if band == "raw quantile" else ("q10_cqr", "q90_cqr")
        fig = go.Figure([
            go.Scatter(x=h.year, y=h[TARGET], name="observed ≤ 2020", line=dict(color=INK, width=3)),
            go.Scatter(x=list(f.year) + list(f.year[::-1]), y=list(f[hi]) + list(f[lo][::-1]), fill="toself",
                       fillcolor="rgba(42,120,214,0.22)", line=dict(width=0), name=f"80% {band}", mode="lines"),
            go.Scatter(x=f.year, y=f.q50, name="median forecast", mode="lines",
                       line=dict(dash="dash", color=BLUE, width=3)),
            go.Scatter(x=f.year, y=f[TARGET], name="observed 2021-25", mode="markers",
                       marker=dict(color=RED, size=11, line=dict(width=1.5, color="white")))])
        fig.add_vline(x=2020.5, line_color=MUTED, line_dash="dot")
        fig.update_yaxes(range=[0, 100], title="internet users (%)")
        show(fig, 400, b)
    with c2:
        b = card("Calibration curve (V12b)", "empirical coverage 2021-25 against nominal")
        cb = D["calib"]
        fig = go.Figure([
            go.Scatter(x=[0.45, 0.95], y=[0.45, 0.95], mode="lines", name="perfect",
                       line=dict(color=MUTED, dash="dash")),
            go.Scatter(x=cb.nominal, y=cb.raw, name="raw quantile", mode="lines+markers",
                       line=dict(color=RED, width=3), marker=dict(size=9)),
            go.Scatter(x=cb.nominal, y=cb.cqr, name="conformal (CQR)", mode="lines+markers",
                       line=dict(color=BLUE, width=3), marker=dict(size=9, symbol="square"))])
        fig.update_xaxes(title="nominal", tickformat=".0%"); fig.update_yaxes(title="empirical", tickformat=".0%")
        show(fig, 455, b)
    b = card("Drift chart (V13)", "Population Stability Index against 2015-20 · red band = retrain / re-calibrate")
    psi = D["psi"]
    fig = px.line(psi, x="year", y="psi", color="feature", markers=True)
    fig.add_hrect(y0=0.2, y1=1.5, fillcolor=RED, opacity=0.06, line_width=0)
    fig.add_hline(y=0.1, line_dash="dash", line_color=ORANGE)
    fig.add_hline(y=0.2, line_dash="dash", line_color=RED)
    fig.add_vline(x=2020.5, line_color=MUTED, line_dash="dot")
    fig.update_yaxes(range=[0, 1.5], title="PSI")
    show(fig, 360, b)
    oci(f"Target PSI passes 0.2 after 2020 while inputs stay below it until 2023. {fm['share_underpredicted']:.0%} "
        f"of forecasts are too low; raw 80% covers {fm['coverage_80_quantile']:.0%}, conformal "
        f"{fm['coverage_80_cqr']:.0%}, and CQR tracks the diagonal from 50% to 90%.",
        "Post-2020 acceleration: the same infrastructure now coincides with more people online (concept drift).",
        "Re-calibrate uncertainty whenever the drift chart crosses 0.2.")

# ================================================================ 9 what if
with tabs[9]:
    tracker(["V2", "M2", "K2"])
    st.markdown('<p class="card-s">Move one thing and watch the answer change. Every scenario re-uses a model from '
                'the report; none of them claims cause, they show what the fitted relations imply.</p>',
                unsafe_allow_html=True)
    wi = st.radio("Scenario", ["W1 · What if a country had taken off earlier?",
                               "W1 · What if a country added broadband, or more mobile?",
                               "W2 · What if Fiji's recording error had stayed in the data?",
                               "W3 · What if we had not re-calibrated the forecast?"],
                  label_visibility="collapsed")

    # ---------------------------------------------------------------- W1 take-off shift
    if wi.startswith("W1 · What if a country had taken off"):
        fits = D["fits"][D["fits"].r2 >= 0.9].set_index("entity")
        names = sorted(fits.index)
        eu = fits[fits.region == "Europe"].t0_takeoff.median()
        c1, c2 = st.columns([1, 2.3])
        with c1:
            who = st.selectbox("Country", names, index=names.index(focus) if focus in names else names.index("India"),
                               key="wi_t0_c")
            f = fits.loc[who]
            st.session_state.setdefault("wi_t0_s", 0)
            shift = st.slider("Take off earlier (−) or later (+), years", -25, 15, key="wi_t0_s")
            b1, b2 = st.columns(2)
            b1.button("Europe's take-off", key="wi_eu", width="stretch",
                      on_click=lambda: st.session_state.update(
                          wi_t0_s=int(np.clip(round(eu - f.t0_takeoff), -25, 15))))
            b2.button("Reset", key="wi_reset", width="stretch",
                      on_click=lambda: st.session_state.update(wi_t0_s=0))
        yrs = np.arange(1990, 2031)
        curve = lambda t0: f.L_saturation / (1 + np.exp(-f.k_growth * (yrs - t0)))  # noqa: E731
        base, alt = curve(f.t0_takeoff), curve(f.t0_takeoff + shift)
        obs = D["panel"][(D["panel"].entity == who) & (D["panel"].year >= 1990)].dropna(subset=[TARGET])
        with c2:
            b = card(f"{who}: the same S-curve, started at a different time",
                     "logistic fit from V1 (saturation L, growth k, take-off t0); only t0 moves")
            fig = go.Figure()
            fig.add_scatter(x=obs.year, y=obs[TARGET], mode="markers", name="observed",
                            marker=dict(color=INK, size=6))
            fig.add_scatter(x=yrs, y=base, name=f"fitted (take-off {f.t0_takeoff:.0f})",
                            line=dict(color=MUTED, width=2, dash="dash"))
            fig.add_scatter(x=yrs, y=alt, name=f"what if (take-off {f.t0_takeoff + shift:.0f})",
                            line=dict(color=BLUE, width=4))
            fig.add_vline(x=2025, line=dict(color=LINE, dash="dot"))
            fig.update_layout(yaxis=dict(title="internet users (%)", range=[0, 105]), xaxis_title="year",
                              legend=dict(orientation="h", y=-0.22))
            show(fig, 400, b)
        y_b, y_a = float(base[yrs == 2025][0]), float(alt[yrs == 2025][0])
        with c1:
            st.metric("Internet use in 2025", f"{y_a:.0f}%", f"{y_a - y_b:+.0f} pp vs its own fit")
            st.metric("Take-off relative to Europe's median", f"{f.t0_takeoff + shift - eu:+.1f} years")
        oci(f"{who} took off in {f.t0_takeoff:.0f}, {f.t0_takeoff - eu:+.1f} years from Europe's median ({eu:.0f}).",
            "Every country follows the same S-curve shape (V1c); only the start differs.",
            "Moving the start alone moves the whole curve: the divide is a delay, so earlier take-off closes it.")

    # ---------------------------------------------------------------- W1 levers
    elif wi.startswith("W1 · What if a country added broadband"):
        d = D["panel"][D["panel"].year == 2022].dropna(subset=[TARGET, "log1p_broadband", "mobile_capped"])
        X = np.c_[np.ones(len(d)), d.log1p_broadband, d.mobile_capped]
        beta, *_ = np.linalg.lstsq(X, d[TARGET].values, rcond=None)
        r2 = 1 - ((d[TARGET] - X @ beta) ** 2).sum() / ((d[TARGET] - d[TARGET].mean()) ** 2).sum()
        names = sorted(d.entity)
        pred = lambda bb, mob: float(np.clip(beta[0] + beta[1] * np.log1p(bb) + beta[2] * mob, 0, 100))  # noqa: E731
        c1, c2 = st.columns([1, 2.3])
        with c1:
            who = st.selectbox("Country (2022 values)", names,
                               index=names.index(focus) if focus in names else names.index("India"), key="wi_lv_c")
            r = d[d.entity == who].iloc[0]
            bb = st.slider("Fixed broadband per 100", 0.0, 60.0, float(round(r.broadband_subs_per100, 1)), 0.5,
                           key=f"wi_bb_{who}")
            mob = st.slider("Mobile subscriptions per 100 (capped at 100)", 20.0, 100.0,
                            float(round(r.mobile_capped, 0)), 1.0, key=f"wi_mob_{who}")
            now, new = pred(r.broadband_subs_per100, r.mobile_capped), pred(bb, mob)
            st.metric("Model: internet users", f"{new:.0f}%", f"{new - now:+.1f} pp vs its 2022 inputs")
            st.caption(f"Actual 2022: {r[TARGET]:.0f}%. Model fitted on {len(d)} countries, R² {r2:.2f}.")
        with c2:
            b = card("Which lever moves internet use?", "same country, one lever at a time; dot = current what-if")
            from plotly.subplots import make_subplots
            xb, xm = np.linspace(0, 60, 121), np.linspace(20, 100, 81)
            fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                                subplot_titles=("Lever 1: fixed broadband", "Lever 2: mobile"))
            fig.add_scatter(x=xb, y=[pred(v, mob) for v in xb], line=dict(color=BLUE, width=4), name="broadband",
                            row=1, col=1)
            fig.add_scatter(x=[bb], y=[new], mode="markers", marker=dict(color=RED, size=14), name="what if",
                            row=1, col=1)
            fig.add_vrect(x0=0, x1=1, fillcolor=ORANGE, opacity=0.12, line_width=0, row=1, col=1)
            fig.add_scatter(x=xm, y=[pred(bb, v) for v in xm], line=dict(color=ORANGE, width=4), name="mobile",
                            row=1, col=2)
            fig.add_scatter(x=[mob], y=[new], mode="markers", marker=dict(color=RED, size=14), showlegend=False,
                            row=1, col=2)
            fig.update_xaxes(title_text="broadband lines per 100", row=1, col=1)
            fig.update_xaxes(title_text="mobile subscriptions per 100", row=1, col=2)
            fig.update_yaxes(title_text="internet users (%)", range=[0, 105], row=1, col=1)
            fig.update_layout(showlegend=False)
            show(fig, 400, b)
        oci(f"From 1 to 10 broadband lines per 100 the model adds {beta[1] * (np.log1p(10) - np.log1p(1)):.0f} pp; "
            f"raising mobile from 50 to 100 per 100 adds only {beta[2] * 50:.0f} pp.",
            "Mobile is saturated in most countries (median 100 per 100), so it no longer separates them (V2, V1f).",
            "Leapfrogging with mobile alone barely moves the answer; fixed broadband does. Association, not cause.")

    # ---------------------------------------------------------------- W2 PCA with/without the artefact
    elif wi.startswith("W2"):
        a = D["it1"].copy()
        C = ["internet_users_share_pct", "mobile_subs_per100", "mobile_phone_ownership_share_pct",
             "telephone_lines_per100", "broadband_subs_per100"]
        lab = ["internet", "mobile", "owners", "landlines", "broadband"]
        c1, c2 = st.columns([1, 2.3])
        with c1:
            keep_fiji = st.toggle("Keep Fiji's 2024 error (574 SIMs per 100)", value=True, key="wi_fiji")
            keep_hk = st.toggle("Keep Hong Kong (366, a real multi-SIM market)", value=True, key="wi_hk")
        sub = a[(a.name != "Fiji") | keep_fiji]
        sub = sub[(sub.name != "Hong Kong") | keep_hk]
        Z = (sub[C] - sub[C].mean()) / sub[C].std(ddof=0)
        U, S, Vt = np.linalg.svd(Z.values, full_matrices=False)
        ev = S ** 2 / (S ** 2).sum()
        sc = Z.values @ Vt[:2].T
        sgn = np.sign(Vt[0].sum())
        sc[:, 0] *= sgn
        with c1:
            st.metric("PC1 general connectivity", f"{ev[0]:.0%}")
            st.metric("PC2 'mobile' axis", f"{ev[1]:.0%}", f"mobile loading {abs(Vt[1][1]):.2f}", delta_color="off")
            st.caption("PC2 loadings: " + ", ".join(f"{l} {abs(v):.2f}" for l, v in zip(lab, Vt[1])))
        with c2:
            b = card("2024 snapshot PCA, recomputed live", f"{len(sub)} countries, z-scored; colour = region")
            fig = px.scatter(x=sc[:, 0], y=sc[:, 1], color=sub.region, hover_name=sub.name,
                             color_discrete_map=REGION_COLORS, labels={"x": "PC1", "y": "PC2", "color": ""})
            for nm in ["Fiji", "Hong Kong"]:
                m = (sub.name == nm).values
                if m.any():
                    fig.add_annotation(x=sc[m, 0][0], y=sc[m, 1][0], text=nm, showarrow=True, arrowhead=0, ax=30, ay=-25)
            fig.update_traces(marker=dict(size=9, line=dict(color="white", width=0.5)))
            show(fig, 400, b)
        oci("With Fiji and Hong Kong, PC2 is a 'mobile' axis held up by two points.",
            "One recording error (Fiji) and one multi-SIM market stretch the axis on their own (V4, V6b).",
            "Removing the error is why W2's feedback loop applies the artefact rule; Hong Kong is real and is kept.")

    # ---------------------------------------------------------------- W3 calibration
    else:
        cal = D["calib"].copy()
        c1, c2 = st.columns([1, 2.3])
        with c1:
            lvl = st.select_slider("Promised coverage of the forecast band",
                                   options=[f"{v:.0%}" for v in cal.nominal], value="80%", key="wi_cal")
            row = cal[cal.nominal.map(lambda v: f"{v:.0%}") == lvl].iloc[0]
            recal = st.toggle("Apply conformal re-calibration (CQR)", value=False, key="wi_cqr")
            got = row.cqr if recal else row.raw
            st.metric("Outcomes 2021-25 inside the band", f"{got:.0%}", f"{got - row.nominal:+.0%} vs promised",
                      delta_color="normal" if abs(got - row.nominal) < 0.05 else "inverse")
            if recal:
                st.caption(f"The band is widened by {row.margin:.1f} pp at this level.")
        with c2:
            b = card("Does the forecast keep its promise?", "trained on years up to 2020, scored on hidden 2021-25")
            fig = go.Figure()
            fig.add_scatter(x=cal.nominal * 100, y=cal.nominal * 100, name="promise (diagonal)",
                            line=dict(color=LINE, dash="dash"))
            fig.add_scatter(x=cal.nominal * 100, y=cal.raw * 100, name="raw model", mode="lines+markers",
                            line=dict(color=RED, width=3 if not recal else 1.5))
            if recal:
                fig.add_scatter(x=cal.nominal * 100, y=cal.cqr * 100, name="re-calibrated (CQR)",
                                mode="lines+markers", line=dict(color=BLUE, width=4))
            fig.add_scatter(x=[row.nominal * 100], y=[got * 100], mode="markers",
                            marker=dict(color=INK, size=14, symbol="diamond"), name="selected")
            fig.update_layout(xaxis=dict(title="promised coverage (%)", range=[45, 95]),
                              yaxis=dict(title="achieved coverage (%)", range=[20, 100]),
                              legend=dict(orientation="h", y=-0.22))
            show(fig, 400, b)
        oci("Without re-calibration, a band that promises 80% covers 50% of what really happened.",
            "The target drifted after 2020 (V13), so the 2020 model is too low and too confident.",
            "Turn re-calibration on: coverage sits on the diagonal at every level. Re-calibrate whenever drift > 0.2.")


# ================================================================ 9 answer
with tabs[10]:
    tracker(["K2"])
    b = card("The answer (V14)", "when · what · who · what the loop changed")
    b.image(str(IMG / "V14_synthesis_answer.png"), width="stretch")
    oci("Take-off 6-12 years behind Europe; in 2024 broadband ρ 0.80 and landline peak 0.81 against mobile 0.43-0.47; "
        "archetype broadband medians 0 / 17 / 40 per 100.",
        "Mobile saturated everywhere; fixed infrastructure still records when and how far a country moved.",
        "Mobile leapfrogging happened but did not close the divide. The divide is a delay on one S-curve, narrowing "
        "only in relative terms, and fixed infrastructure marks where a country stands. Association, not cause.")

st.markdown('<div class="foot">Team Plot Twist · Parikshith Aithal K V · Sindhoor Ganapathi Hegde · Varshith M Gowda · '
            'DAS732 Data Visualization, IIIT Bangalore · Source: Our World in Data, Internet collection</div>',
            unsafe_allow_html=True)
