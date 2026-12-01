"""Shared Streamlit helpers: caching, colors, waterfall chart, plain-English reasons."""
import json, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from . import features as F
from . import teams as T
from .predict import Predictor, waterfall, sigmoid
from .train import ART

HOME_C, AWAY_C, MARKET_C, GRID_C = "#338ced", "#e76624", "#9c9c9c", "rgba(160,160,160,0.15)"
UNITS = {"D_ELO": "{:+.0f} Elo", "D_WINPCT": "{:+.0%}", "D_REST": "{:+.0f} days", "D_KM10D": "{:+,.0f} km",
         "D_KM_LAST": "{:+,.0f} km", "D_NET10": "{:+.1f} pts/100", "D_NETSEASON": "{:+.1f} pts/100",
         "D_MARGIN10": "{:+.1f} pts", "D_MISSMIN": "{:+.0%}", "D_CONFRANK": "{:+.0f}", "D_GB10": "{:+.1f} games"}


def page_setup(title, wide=False):
    st.markdown("""<style>
      @import url('https://fonts.googleapis.com/css2?family=DotGothic16&family=Oswald:wght@400;600;700&display=swap');
      h1,h2,h3{font-family:Oswald,sans-serif!important;letter-spacing:.5px;text-transform:uppercase}
      h1{color:#ffb000!important} [data-testid="stMetricValue"]{font-family:'DotGothic16',monospace;color:#ffb000}
      [data-testid="stMetricLabel"]{text-transform:uppercase;letter-spacing:1px;font-size:.75rem}
      .stApp{background:radial-gradient(ellipse at 50% -10%,rgba(255,220,150,.16),transparent 45%),
        radial-gradient(ellipse at 12% 0%,rgba(255,255,255,.06),transparent 35%),radial-gradient(ellipse at 88% 0%,rgba(255,255,255,.06),transparent 35%),
        linear-gradient(#05060a,#0b0d14 55%,#151826) fixed}
      .block-container{padding-top:4.2rem;max-width:""" + ("100%" if wide else "1200px") + """}
      [data-testid="stHeader"]{background:transparent}
      .cs-card{border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:14px 16px;margin-bottom:12px}
      .cs-muted{color:rgba(128,128,128,1);font-size:.85rem}
      .cs-big{font-size:1.6rem;font-weight:700}
      .cs-home{color:#257de0}.cs-away{color:#f47230}
      .cs-led{background:#0b0d12;border:2px solid #1d2230;border-radius:10px;padding:14px 18px;text-align:center;
        box-shadow:0 0 24px rgba(255,176,0,.08) inset;margin-bottom:12px}
      .cs-led b{font-family:'DotGothic16',monospace;font-size:clamp(1.3rem,2.4vw,2.2rem);white-space:nowrap;color:#ffb000;font-weight:400;display:block;line-height:1.1}
      .cs-led span{font-family:Oswald,sans-serif;text-transform:uppercase;letter-spacing:1.5px;font-size:.78rem;color:#9aa0ad}
    </style>""", unsafe_allow_html=True)



def led(value, label, color=None):
    s = f" style='color:{color}'" if color else ""
    return f"<div class='cs-led'><b{s}>{value}</b><span>{label}</span></div>"


def leds(items):
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(led(*it), unsafe_allow_html=True)


@st.cache_resource
def predictor():
    return Predictor()


@st.cache_data
def meta():
    return json.load(open(os.path.join(ART, "meta.json")))


@st.cache_data
def test_games():
    g = pd.read_parquet(os.path.join(ART, "test_games.parquet"))
    sv = pd.read_parquet(os.path.join(ART, "test_shap.parquet"))
    return g, sv


@st.cache_data
def csv(name):
    return pd.read_csv(os.path.join(ART, name))


def label(f):
    return F.LABELS.get(f, f)


def fmt_val(f, v):
    if pd.isna(v):
        return "n/a"
    return UNITS.get(f, "{:+.2f}").format(v)


def reason(f, pts, row, home, away):
    """One sentence per SHAP step, e.g. 'Rest days (+2 days for BOS): +3.1 pts for BOS'."""
    who = home if pts > 0 else away
    if f == "Other factors":
        return f"All other factors combined: {abs(pts):.1f} pts toward {who}"
    v = row.get(f, np.nan)
    detail = ""
    if f.startswith("D_"):
        detail = f" ({fmt_val(f, v)} {home} vs {away})"
    elif f in ("H_HOMEWINPCT",):
        detail = f" ({home} {v:.0%} at home)"
    elif f in ("A_ROADWINPCT",):
        detail = f" ({away} {v:.0%} on the road)"
    return f"{label(f)}{detail}: {abs(pts):.1f} pts toward {who}"


def waterfall_fig(steps, start, end, home, away, height=420):
    names = ["Average game"] + [label(s[0]) for s in steps] + [f"{home} win chance"]
    vals = [start] + [s[1] for s in steps] + [end]
    measure = ["absolute"] + ["relative"] * len(steps) + ["total"]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=names, x=vals, measure=measure, base=0,
        text=[f"{start:.0f}%"] + [f"{v:+.1f}" for v in vals[1:-1]] + [f"{end:.0f}%"], textposition="outside",
        increasing=dict(marker=dict(color=HOME_C)), decreasing=dict(marker=dict(color=AWAY_C)),
        totals=dict(marker=dict(color="#ffb000")), connector=dict(line=dict(color=GRID_C, width=1)),
        hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=40, t=10, b=30), yaxis=dict(autorange="reversed"),
                      xaxis=dict(title=f"Win probability for {home} (%)  ·  blue pushes toward {home}, orange toward {away}",
                                 range=[0, 100], gridcolor=GRID_C), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def prob_bar(p_model, p_logit, p_market, home, away):
    rows = [("LightGBM", p_model, HOME_C), ("Logistic", p_logit, "#00b894"), ("Bookmakers", p_market, MARKET_C)]
    rows = [r for r in rows if r[1] is not None and not pd.isna(r[1])]
    fig = go.Figure()
    for n, p, c in rows:
        fig.add_bar(y=[n], x=[p * 100], orientation="h", marker_color=c, text=[f"{p:.0%}"], textposition="inside",
                    hovertemplate=f"{n}: %{{x:.1f}}% {home}<extra></extra>")
    fig.add_vline(x=50, line_dash="dot", line_color=MARKET_C)
    fig.update_layout(height=60 + 40 * len(rows), barmode="group", showlegend=False, margin=dict(l=10, r=10, t=10, b=30),
                      xaxis=dict(range=[0, 100], title=f"{home} win probability (%)", gridcolor=GRID_C),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def name(abbr):
    return T.FULL_NAMES.get(abbr, abbr)
