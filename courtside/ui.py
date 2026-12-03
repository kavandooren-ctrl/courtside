"""Shared Streamlit helpers: caching, colors, waterfall chart, plain-English reasons."""
import html, json, os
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
      .cs-q{display:inline-block;width:15px;height:15px;line-height:14px;border:1px solid #888;border-radius:50%;font-size:10px;text-align:center;color:#aaa;cursor:help;margin-left:4px;position:relative;font-family:sans-serif;letter-spacing:0;text-transform:none;font-weight:400}
      .cs-q:hover::after{content:attr(data-t);position:absolute;z-index:9999;top:20px;left:50%;transform:translateX(-50%);width:240px;padding:9px 11px;
        background:#fff;color:#111;border-radius:8px;box-shadow:0 8px 28px rgba(0,0,0,.55);font:13px/1.4 system-ui,sans-serif;text-align:left;white-space:normal}
      .cs-q.r:hover::after{left:auto;right:0;transform:none}
      div[data-baseweb="tooltip"] div, [data-testid="stTooltipContent"]{background:#fff!important;color:#111!important}
      .cs-home{color:#257de0}.cs-away{color:#f47230}
      .cs-led{background:#0b0d12;border:2px solid #1d2230;border-radius:10px;padding:14px 18px;text-align:center;
        box-shadow:0 0 24px rgba(255,176,0,.08) inset;margin-bottom:12px}
      .cs-led b{font-family:'DotGothic16',monospace;font-size:clamp(1.3rem,2.4vw,2.2rem);white-space:nowrap;color:#ffb000;font-weight:400;display:block;line-height:1.1}
      .cs-led span{font-family:Oswald,sans-serif;text-transform:uppercase;letter-spacing:1.5px;font-size:.78rem;color:#9aa0ad}
    </style>""", unsafe_allow_html=True)



def led(value, label, color=None, tip=None):
    s = f" style='color:{color}'" if color else ""
    q = f" <span class='cs-q' data-t='{html.escape(tip, quote=True)}'>?</span>" if tip else ""
    return f"<div class='cs-led'><b{s}>{value}</b><span>{label}</span>{q}</div>"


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


GROUPS = {  # fixed order, so games are easy to compare
    "Team strength": ["D_ELO", "D_WINPCT", "D_NETSEASON", "D_CONFRANK", "D_GB10", "D_TANK", "D_SOS10"],
    "Recent form": ["D_NET10", "D_MARGIN10", "D_ORTG10", "D_DRTG10", "D_EFG10", "D_TOVP10", "D_ORBP10", "D_FTR10", "D_PACE10"],
    "Players available": ["D_ROSTER", "D_MISSMIN", "D_MISSIMPACT"],
    "Rest & travel": ["D_REST", "D_B2B", "D_G7", "D_KM10D", "D_KM_LAST", "D_TZ_SHIFT", "D_ROADTRIP"],
    "Shooting luck": ["D_OPP3LUCK", "D_OWN3LUCK"],
    "Playing style": ["D_THREERATE10", "D_PAINTSHARE10", "D_FASTBREAK10", "D_BENCHSHARE10", "D_ASTRATE10", "D_SECONDCH10",
                      "D_RIMSHARE", "D_MIDSHARE", "D_THREESHARE", "D_RIMFG"],
    "Venue & matchup": ["H_HOMEWINPCT", "A_ROADWINPCT", "ALTITUDE", "H2H", "LASTMEET", "GAMENUM", "PLAYOFF"],
}
GROUP_TIPS = {
    "Team strength": "How good both teams are over the season: Elo, record, net rating, standings.",
    "Recent form": "How both teams played in their last 10 games: net rating, margins, the four factors.",
    "Players available": "Quality of the players who will play, and who is missing (learned player ratings).",
    "Rest & travel": "Days off, back-to-backs, games in the last week, kilometres flown.",
    "Shooting luck": "Unusually hot or cold 3-point shooting so far, which tends to even out.",
    "Playing style": "How teams score: 3-point volume, paint, fast breaks, bench, ball movement.",
    "Venue & matchup": "Home and road records, altitude, season series, point in the season.",
}
UNITS.update({"D_ORTG10": "{:+.1f} pts/100", "D_DRTG10": "{:+.1f} pts/100", "D_PACE10": "{:+.1f} poss", "D_EFG10": "{:+.1%}",
              "D_TOVP10": "{:+.1%}", "D_ORBP10": "{:+.1%}", "D_FTR10": "{:+.2f}", "D_OPP3LUCK": "{:+.1%}", "D_OWN3LUCK": "{:+.1%}",
              "D_ROSTER": "{:+.1f} pts/48", "D_MISSIMPACT": "{:+.1f} pts/48", "D_B2B": "{:+.0f}", "D_G7": "{:+.0f} games",
              "D_THREERATE10": "{:+.1%}", "D_PAINTSHARE10": "{:+.1%}", "D_FASTBREAK10": "{:+.1f} pts", "D_BENCHSHARE10": "{:+.1%}",
              "D_ASTRATE10": "{:+.1%}", "D_SECONDCH10": "{:+.1f} pts", "D_TANK": "{:+.0f}", "H_HOMEWINPCT": "{:.0%}",
              "A_ROADWINPCT": "{:.0%}", "GAMENUM": "game {:.0f}", "H2H": "{:+.0f}", "ALTITUDE": "{:.0f}"})


def group_of(f):
    return next((g for g, fs in GROUPS.items() if f in fs), "Venue & matchup")


def grouped_steps(sv, base, row, group=None):
    """Percentage-point steps in a fixed order: per group, or per feature inside one group."""
    from .predict import sigmoid
    if group is None:
        keys = [(g, [f for f in sv.index if group_of(f) == g]) for g in GROUPS]
        keys = [(g, fs) for g, fs in keys if fs]
    else:
        keys = [(f, [f]) for f in GROUPS[group] if f in sv.index]
        others = [f for f in sv.index if group_of(f) != group]
    cur = base + (sv[others].sum() if group else 0)
    start = sigmoid(cur) * 100
    out = []
    for k, fs in keys:
        v = sv[fs].sum(); out.append((k, (sigmoid(cur + v) - sigmoid(cur)) * 100, sorted(fs, key=lambda f: -abs(sv[f])))); cur += v
    return out, start, sigmoid(cur) * 100


def step_value(fs, row):
    """The number behind a bar: the biggest-effect feature's raw value with its unit."""
    f = fs[0]
    return f"{label(f) if len(fs) > 1 else ''} {fmt_val(f, row.get(f, np.nan))}".strip()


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


def waterfall_fig(steps, start, end, home, away, height=420, values=None, start_label="Average game"):
    lab = [label(s[0]) for s in steps]
    if values:
        lab = [f"{n}  <span style='color:#ffb000'>{v}</span>" if v else n for n, v in zip(lab, values)]
    names = [start_label] + lab + [f"<b>{home} win chance</b>"]
    vals = [start] + [s[1] for s in steps] + [end]
    measure = ["absolute"] + ["relative"] * len(steps) + ["total"]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=names, x=vals, measure=measure, base=0,
        text=[f"{start:.0f}%"] + [f"{v:+.1f}" for v in vals[1:-1]] + [f"{end:.0f}%"], textposition="outside",
        increasing=dict(marker=dict(color=HOME_C)), decreasing=dict(marker=dict(color=AWAY_C)),
        totals=dict(marker=dict(color="#ffb000")), connector=dict(line=dict(color=GRID_C, width=1)),
        hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=50, t=10, b=30), yaxis=dict(autorange="reversed", tickfont=dict(size=14)),
                      font=dict(size=14), bargap=0.35,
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
