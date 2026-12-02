import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from pathlib import Path
import io
import json
import re

from data_sources import season_source_picker

st.set_page_config(page_title="Player Comparison Radar", layout="wide")

# ====== make the tabs large & obvious at the very top ======
st.markdown(
    """
    <style>
      /* make tabs big, pill-like, and spaced */
      section[data-testid="stTabs"] div[role="tablist"] {
        gap: 10px;
      }
      section[data-testid="stTabs"] button[role="tab"] {
        padding: 10px 16px;
        border-radius: 999px;
        font-weight: 700;
        border: 1px solid #E5E7EB;
        background: #F8FAFC;
      }
      section[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background: #E5F0FF;
        border-color: #93C5FD;
        color: #1D4ED8;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Comparison — Radar")

# Players and Teams read different files and have different identity rules, so
# the mode is chosen before any data is loaded — picking one avoids paying for
# the other's season files, which are tens of MB each.
MODE = st.radio("Compare", ["Players", "Teams"], horizontal=True, key="mode")

# ---------------- Theme ----------------
COL_A = "#C81E1E"          # deep red
COL_B = "#1D4ED8"          # deep blue
FILL_A = (200/255, 30/255, 30/255, 0.60)
FILL_B = (29/255, 78/255, 216/255, 0.60)

# Defaults (will be overwritten by theme switcher below)
PAGE_BG   = "#FFFFFF"
AX_BG     = "#FFFFFF"

GRID_BAND_OUTER = "#E5E7EB"
GRID_BAND_INNER = "#FFFFFF"
RING_COLOR_INNER  = "#D1D5DB"
RING_COLOR_OUTER  = "#D1D5DB"
RING_LW     = 1.0

LABEL_COLOR = "#0F172A"
TITLE_FS    = 26
SUB_FS      = 12
AXIS_FS     = 10
TICK_FS     = 7
TICK_COLOR  = "#9CA3AF"
MINUTES_FS    = 10
MINUTES_COLOR = "#374151"

NUM_RINGS   = 11  # 0..100 deciles (plus center hole)
INNER_HOLE  = 10

# -------------- Physical data (Pipeline's build_physical.py) --------------
# Sofascore running/sprint tracking, already downloaded by Pipeline — never
# fetched by this app. Joined onto a row by (Wyscout ID, Season). Same shape
# and join as Scouting-Hub's copy: build_physical.py writes both.
PHYSICAL_METRIC_MAP = {
    "Distance covered": "Distance_km_p90",
    "Running distance": "Running_m_p90",
    "High-speed running": "HSR_m_p90",
    "Sprint distance": "Sprint_m_p90",
    "High intensity %": "High_intensity_%",
    "Sprints": "Sprints_p90",
    "Top speed": "Top_speed_kmh",
}
PHYSICAL_RADAR_METRICS = list(PHYSICAL_METRIC_MAP.keys())
TOP5_EUROPE_LEAGUES = ["England 1.", "Spain 1.", "Germany 1.", "Italy 1.", "France 1."]
TOP9_EUROPE_LEAGUES = TOP5_EUROPE_LEAGUES + ["England 2.", "Portugal 1.", "Netherlands 1.", "Belgium 1."]
PHYS_MIN_POOL = 50  # thin-league floor: below this, widen to all leagues with physical coverage


@st.cache_data(show_spinner=False)
def load_physical_data() -> dict:
    p = Path(__file__).resolve().parent / "physical_data.json"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


PHYSICAL_RAW = load_physical_data()


def _physical_value(wyscout_id, season, raw_key: str):
    try:
        key = str(int(wyscout_id))
    except (TypeError, ValueError):
        return np.nan
    rec = PHYSICAL_RAW.get(key, {}).get(str(season))
    return (rec or {}).get(raw_key, np.nan)


# -------------- Theme selector (extras) --------------
with st.expander("Radar settings", expanded=False):
    radar_theme = st.radio("Theme", ["Light", "Dark"], index=0, horizontal=True, key="radar_theme")

    # Physical only applies to Players mode (team radars use TEAM_RADAR_METRICS
    # and have no physical-data concept). Default ("Football only") reproduces
    # the player radar exactly as before this option existed.
    if MODE == "Players":
        radar_data_mode = st.radio(
            "Metrics", ["Football only", "Football + Physical", "Physical only"],
            index=0, horizontal=True, key="radar_data_mode",
            help=("Physical = Sofascore running/sprint tracking (distance, speed, intensity). "
                  "Coverage is partial (mainly top leagues) — turning it on can shrink the "
                  "comparison pool for players without it."),
        )
        if radar_data_mode != "Football only":
            phys_pool_choice = st.radio(
                "Physical pool",
                ["Same as football pool", "Top 5 Leagues", "Top 9 Europe", "All leagues"],
                index=0, horizontal=True, key="radar_phys_pool",
                help="Which leagues the Physical slices are percentiled against (football slices always use the role's own league/season pool, unchanged).",
            )
        else:
            phys_pool_choice = "Same as football pool"
    else:
        radar_data_mode = "Football only"
        phys_pool_choice = "Same as football pool"

if radar_theme == "Dark":
    PAGE_BG = "#0a0f1c"
    AX_BG   = "#0a0f1c"
    GRID_BAND_OUTER = "#162235"   # outer band
    GRID_BAND_INNER = "#0d1524"   # next band inwards
    RING_COLOR_INNER = "#3a4050"
    RING_COLOR_OUTER = "#cbd5e1"
    LABEL_COLOR = "#f5f5f5"
    TICK_COLOR  = "#e5e7eb"
    MINUTES_COLOR = "#f5f5f5"
else:
    PAGE_BG = "#ffffff"
    AX_BG   = "#ffffff"
    GRID_BAND_OUTER = "#e5e7eb"   # outer band should be grey in light theme
    GRID_BAND_INNER = "#ffffff"
    RING_COLOR_INNER = RING_COLOR_OUTER = "#d1d5db"
    LABEL_COLOR = "#0f172a"
    TICK_COLOR  = "#6b7280"
    MINUTES_COLOR = "#374151"

# -------------- Data ---------------
# Was a bundled ORVV.csv loaded via a hardcoded filename. That filename was
# misspelled "ORVVV.csv" (three V's) against a repo file named ORVV.csv (two),
# so load_df() always returned None and the app silently fell through to manual
# upload on every single open — git history shows ORVVV.csv never existed.
# The bundled file is gone; data now comes from the same season-split files
# every other Streamlit app in the ecosystem reads.
df = None
if MODE == "Players":
    df, loaded_seasons = season_source_picker("players", key_prefix="pc", default_count=2)

    if df is None or df.empty:
        st.warning("Select at least one season above, or upload a CSV, to continue.")
        st.stop()

    required = {"Player","League","Team","Position","Minutes played","Age","Season"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Dataset missing required columns: {missing}")
        st.stop()

    df["Minutes played"] = pd.to_numeric(df["Minutes played"], errors="coerce")
    df["Age"]            = pd.to_numeric(df["Age"], errors="coerce")
    df["Season"]         = df["Season"].astype(str)

    st.caption(f"Loaded: {', '.join(loaded_seasons)}  —  {len(df):,} player-season rows")

# -------------- Role metrics (your spec) ---------------
CB_METRICS = [
    "Aerial duels per 90","Aerial duels won, %","Defensive duels per 90",
    "Defensive duels won, %","PAdj Interceptions","Passes per 90",
    "Accurate passes, %","Progressive passes per 90","Forward passes per 90",
    "Progressive runs per 90","Dribbles per 90","Accurate passes, %"
]
FB_METRICS = [
    "Aerial duels won, %","Defensive duels per 90","Defensive duels won, %",
    "PAdj Interceptions","Passes per 90","Progressive passes per 90",
    "Forward passes per 90","Progressive runs per 90","Dribbles per 90",
    "xA per 90","Passes to penalty area per 90"
]
CM_METRICS = [
    "Defensive duels per 90","Defensive duels won, %","PAdj Interceptions",
    "Passes per 90","Accurate passes, %","Progressive passes per 90",
    "Non-penalty goals per 90","Progressive runs per 90","Dribbles per 90",
    "xA per 90","Passes to penalty area per 90"
]
ATT_METRICS = [
    "Aerial duels won, %","Defensive duels per 90","Passes per 90",
    "Accurate passes, %","Passes to penalty area per 90","Deep completions per 90",
    "Non-penalty goals per 90","xG per 90","Progressive runs per 90",
    "Dribbles per 90","xA per 90"
]
ST_METRICS = [
    "Non-penalty goals per 90","xG per 90","Shots per 90",
    "Dribbles per 90","Successful dribbles, %","Touches in box per 90",
    "Aerial duels per 90","Aerial duels won, %","Passes per 90",
    "Accurate passes, %","xA per 90"
]
ROLE_METRICS = {
    "Centre Backs": CB_METRICS,
    "Full Backs": FB_METRICS,
    "Midfielders": CM_METRICS,
    "Attackers": ATT_METRICS,
    "Forwards": ST_METRICS,
}

# -------------- Label cleaner ---------------
def clean_label(s: str) -> str:
    s = s.replace("Non-penalty goals per 90", "Non-Pen Goals")
    s = s.replace("xG per 90", "xG").replace("xA per 90", "xA")
    s = s.replace("Passes per 90", "Passes")
    s = s.replace("Accurate passes, %", "Pass %")
    s = s.replace("Forward passes per 90", "Forward passes")
    s = s.replace("Progressive passes per 90", "Prog passes")
    s = s.replace("Progressive runs per 90", "Prog runs")
    s = s.replace("Passes to penalty area per 90", "Passes to PA")
    s = s.replace("Deep completions per 90", "Deep completions")
    s = s.replace("Touches in box per 90", "Touches in box")
    s = s.replace("Aerial duels per 90", "Aerial duels")
    s = s.replace("Aerial duels won, %", "Aerial %")
    s = s.replace("Defensive duels per 90", "Defensive duels")
    s = s.replace("Defensive duels won, %", "Defensive duel %")
    s = s.replace("Successful dribbles, %", "Dribble %")
    s = s.replace("Dribbles per 90", "Dribbles")
    s = s.replace("PAdj Interceptions", "PAdj Interceptions")
    s = s.replace("Shots per 90", "Shots")
    s = re.sub(r"\s*per\s*90", "", s, flags=re.I)
    return s

# -------------- Position filters --------------
def attackers_mask(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.upper().str.strip()
    prefixes = ('RWF','LWF','LAMF','RAMF','AMF','RW,','LW,')
    return s.isin(['RW','LW']) | s.str.startswith(prefixes)

def group_mask(series: pd.Series, group: str) -> pd.Series:
    s = series.astype(str).str.upper().str.strip()
    if group == "Centre Backs":
        return s.str.startswith(('LCB','RCB','CB'))
    if group == "Full Backs":
        return s.str.startswith(('LB','LWB','RB','RWB'))
    if group == "Midfielders":
        return s.str.startswith(('LCMF','RCMF','LDMF','RDMF','DMF'))
    if group == "Attackers":
        return attackers_mask(series)
    if group == "Forwards":
        return s.str.startswith(('CF',))
    return pd.Series([True]*len(series), index=series.index)

# -------------- Radar helpers (extras integrated) --------------
ring_edges = np.linspace(INNER_HOLE, 100, NUM_RINGS)

def _tangent_rotation(ax, theta):
    """Tangential rotation in display space, respecting theta offset/direction."""
    return np.degrees(ax.get_theta_direction() * theta + ax.get_theta_offset()) - 90.0


def draw_radar(labels, A_r, B_r, decile_ticks, headerA, subA, subA2, headerB, subB, subB2,
               show_avg=False, AVG_r=None, n_football=0, show_divider=False):
    """
    decile_ticks: list of arrays (len==11) with true dataset deciles (0..100) for each metric
    n_football/show_divider: Football+Physical mode draws a dashed divider and a
    "PHYSICAL" label at the boundary where the physical-metric arc starts. Purely
    visual — the two groups are percentiled against separate pools upstream of here.
    """
    N = len(labels)
    theta = np.linspace(0, 2*np.pi, N, endpoint=False)
    theta_closed = np.concatenate([theta, theta[:1]])
    Ar = np.concatenate([A_r, A_r[:1]])
    Br = np.concatenate([B_r, B_r[:1]])

    fig = plt.figure(figsize=(13.2, 8.0), dpi=260)
    fig.patch.set_facecolor(PAGE_BG)

    ax = plt.subplot(111, polar=True)
    ax.set_facecolor(AX_BG)
    ax.set_theta_offset(np.pi/2)
    ax.set_theta_direction(-1)

    ax.set_xticks(theta)
    ax.set_xticklabels([])  # custom labels outside
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)

    # Alternating radial bands from INNER_HOLE to 100
    for i in range(NUM_RINGS-1):
        r0, r1 = ring_edges[i], ring_edges[i+1]
        # ensure OUTER band starts grey in light theme (and darker band in dark theme)
        steps_from_outer = (NUM_RINGS-2) - i  # 0 at the outermost band
        band = GRID_BAND_OUTER if (steps_from_outer % 2 == 0) else GRID_BAND_INNER
        ax.add_artist(Wedge((0,0), r1, 0, 360, width=(r1-r0),
                            transform=ax.transData._b, facecolor=band,
                            edgecolor="none", zorder=0.8))

    # ring outlines — outer ring can be brighter
    ring_t = np.linspace(0, 2*np.pi, 361)
    for j, r in enumerate(ring_edges):
        col = RING_COLOR_OUTER if j == len(ring_edges)-1 else RING_COLOR_INNER
        ax.plot(ring_t, np.full_like(ring_t, r), color=col, lw=RING_LW, zorder=0.9)

    # numeric tick labels at each ring = TRUE dataset deciles (rounded to 1dp)
    start_idx = 2  # show from 20th to reduce clutter
    for i, ang in enumerate(theta):
        vals = decile_ticks[i]
        for rr, v in zip(ring_edges[start_idx:], vals[start_idx:]):
            try:
                ax.text(ang, rr-1.8, f"{float(v):.1f}", ha="center", va="center",
                        fontsize=TICK_FS, color=TICK_COLOR, zorder=1.1)
            except Exception:
                ax.text(ang, rr-1.8, "", ha="center", va="center",
                        fontsize=TICK_FS, color=TICK_COLOR, zorder=1.1)

    # Outside labels: centered & upright, just beyond the 100 ring
    OUTER_LABEL_R = 105.6
    for ang, lab in zip(theta, labels):
        rot = _tangent_rotation(ax, ang)
        rot_norm = ((rot + 180.0) % 360.0) - 180.0
        if rot_norm > 90 or rot_norm < -90:
            rot += 180.0
        ax.text(ang, OUTER_LABEL_R, lab, rotation=rot, rotation_mode="anchor",
                ha="center", va="center", fontsize=AXIS_FS, color=LABEL_COLOR,
                fontweight=600, clip_on=False, zorder=2.2)

    # Football/Physical divider + "PHYSICAL" label — only when both groups
    # share the wheel and are still contiguous (sort_by_gap can interleave
    # the axes, in which case the caller passes show_divider=False).
    N_total = len(labels)
    if show_divider and 0 < n_football < N_total:
        step = (theta[1] - theta[0]) if N_total > 1 else 0.0
        start_b = theta[n_football] - step / 2.0
        end_b = theta[-1] + step / 2.0
        for b_ang in (start_b, end_b):
            ax.plot([b_ang, b_ang], [0, 100], color=TICK_COLOR, lw=1.3,
                    ls=(0, (4, 3)), zorder=2.0)
        phys_mid = float(np.mean(theta[n_football:]))
        ax.text(
            phys_mid, OUTER_LABEL_R + 11.5, "PHYSICAL",
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=LABEL_COLOR, clip_on=False, zorder=2.3,
            bbox=dict(boxstyle="round,pad=0.28", fc=AX_BG, ec=TICK_COLOR, lw=0.8),
        )

    # center hole
    ax.add_artist(Circle((0,0), radius=INNER_HOLE-0.6, transform=ax.transData._b,
                         color=PAGE_BG, zorder=1.2, ec="none"))

    # Optional avg (50th percentile ring)
    if show_avg and AVG_r is not None:
        Avg = np.concatenate([AVG_r, AVG_r[:1]])
        ax.plot(theta_closed, Avg, lw=1.5, color="#94A3B8", ls="--", alpha=0.9, zorder=2.2)

    # A & B polygons (percentile radii)
    ax.plot(theta_closed, Ar, color=COL_A, lw=2.2, zorder=3)
    ax.fill(theta_closed, Ar, color=FILL_A, zorder=2.5)
    ax.plot(theta_closed, Br, color=COL_B, lw=2.2, zorder=3)
    ax.fill(theta_closed, Br, color=FILL_B, zorder=2.5)

    # exact edge at 100 — labels allowed outside via clip_on=False
    ax.set_rlim(0, 100)

    # headers (teams / leagues / minutes)
    fig.text(0.12, 0.96,  headerA, color=COL_A, fontsize=TITLE_FS, fontweight="bold", ha="left")
    fig.text(0.12, 0.935, subA,    color=COL_A, fontsize=SUB_FS,      ha="left")
    fig.text(0.12, 0.915, subA2,   color=MINUTES_COLOR, fontsize=MINUTES_FS, ha="left")

    fig.text(0.88, 0.96,  headerB, color=COL_B, fontsize=TITLE_FS, fontweight="bold", ha="right")
    fig.text(0.88, 0.935, subB,    color=COL_B, fontsize=SUB_FS,      ha="right")
    fig.text(0.88, 0.915, subB2,   color=MINUTES_COLOR, fontsize=MINUTES_FS, ha="right")

    return fig


def fmt_minutes(x):
    try:
        if pd.notna(x):
            return f"{int(round(float(x))):,} mins"
    except Exception:
        pass
    return "Minutes: N/A"

# -------------- Row selection --------------
# A row is identified by its DataFrame INDEX, never by re-matching on name.
# The old code did `df[df["Player"] == pA].iloc[0]`, which takes whichever row
# happens to sort first across every loaded season and club — so it could not
# express "this player in 2022-23", and once more than one season was loaded it
# silently charted an arbitrary one.
#
# Verified against all 318,137 rows in the nine season files:
#   (Player, Team, League, Season)      collides on 3,811 rows (1.198%)
#   (Wyscout ID, Team, League, Season)  collides on 0 rows
# Two causes: the same person duplicated under two Wyscout IDs with identical
# minutes (608 groups), and genuinely different records sharing a name at the
# same club (808 groups). So the ID belongs in the label; without it two options
# in the disambiguation list can read identically and be unpickable.
def row_label(r):
    mins = r.get("Minutes played")
    try:
        mins_s = f"{int(float(mins)):,} mins"
    except (TypeError, ValueError):
        mins_s = "mins N/A"
    wid = str(r.get("Wyscout ID", "") or "").strip()
    base = f"{r['Team']} — {r['League']} · {mins_s}"
    return f"{base} · id {wid}" if wid else base


def select_player_row(frame, players, key_prefix, default_index, side_label):
    """Independent Player and Season selectors for one side of the comparison.

    Season is its own selector rather than being folded into the player label,
    which is what lets the SAME player be chosen on both sides in two different
    seasons. Returns one row's index label, or None.

    A third selector appears only when (player, season) is genuinely ambiguous:
    a mid-season transfer gives one row per club, and continental competitions
    add more rows for the same club and season. R. Durosinmi has four rows in
    2025-26 alone. It defaults to the most-played row, which in practice is the
    domestic league rather than a cup run.
    """
    p = st.selectbox(
        f"Player {side_label}", players,
        index=min(default_index, len(players) - 1), key=f"{key_prefix}_p",
    )
    sub = frame[frame["Player"] == p]
    seasons = sorted(sub["Season"].dropna().astype(str).unique().tolist(), reverse=True)
    if not seasons:
        return None
    s = st.selectbox(f"Season {side_label}", seasons, index=0, key=f"{key_prefix}_s")

    cand = sub[sub["Season"].astype(str) == s].copy()
    if cand.empty:
        return None
    cand["_m"] = pd.to_numeric(cand["Minutes played"], errors="coerce").fillna(0)
    cand = cand.sort_values("_m", ascending=False)
    if len(cand) == 1:
        return cand.index[0]

    opts = [row_label(r) for _, r in cand.iterrows()]
    choice = st.selectbox(
        f"Team / competition {side_label}", opts, index=0, key=f"{key_prefix}_r",
        help="This player has more than one row in this season — a transfer, a "
             "continental competition, or both. Pick which one to chart.",
    )
    return cand.index[opts.index(choice)]


# -------------- Page builder per role --------------
def build_role_page(role_name: str):
    role_defaults = [m for m in ROLE_METRICS.get(role_name, []) if m in df.columns]
    want_football = radar_data_mode != "Physical only"
    want_physical = radar_data_mode != "Football only"

    left, right = st.columns([1, 3], vertical_alignment="top")
    with left:
        st.subheader(f"Controls ({role_name.lower()} only)")

        min_minutes, max_minutes = st.slider("Minutes filter", 0, 5000, (500, 5000), key=f"{role_name}_mins")
        min_age, max_age = st.slider(
            "Age filter",
            int(np.nanmin(df["Age"]) if pd.notna(df["Age"]).any() else 14),
            int(np.nanmax(df["Age"]) if pd.notna(df["Age"]).any() else 40),
            (16, 33),
            key=f"{role_name}_age"
        )

        mask_picker = group_mask(df["Position"], role_name)
        picker_pool = df[mask_picker].copy()
        players = sorted(picker_pool["Player"].dropna().unique().tolist())
        if len(players) < 2:
            st.error("Not enough players for this filter.")
            return

        idxA = select_player_row(picker_pool, players, f"{role_name}_A", 0, "A (red)")
        idxB = select_player_row(picker_pool, players, f"{role_name}_B", 1, "B (blue)")
        if idxA is None or idxB is None:
            st.warning("Pick a player and season on both sides.")
            return
        if idxA == idxB:
            st.warning("Both sides point at the same row — change the player or the season.")
            return

        if want_football:
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            metrics = st.multiselect("Football metrics" if want_physical else "Metrics",
                                     [c for c in df.columns if c in numeric_cols],
                                     role_defaults,
                                     key=f"{role_name}_metrics")
            if len(metrics) < 5:
                st.warning("Pick at least 5 football metrics.")
                return
        else:
            metrics = []
            st.caption("Physical only — Sofascore running/sprint metrics, fixed set (see Radar settings).")

        sort_by_gap = st.checkbox("Sort axes by biggest gap", False, key=f"{role_name}_gap")
        show_avg    = st.checkbox("Show pool average (thin line)", True, key=f"{role_name}_avg")

    # ----- data slice -----
    rowA = df.loc[idxA]
    rowB = df.loc[idxB]
    pA, pB = rowA["Player"], rowB["Player"]

    # ---- Football pool: IDENTICAL computation to "Football only" regardless
    # of radar_data_mode — never filtered by physical-data availability, so
    # turning Physical on never changes the football pool or its percentiles.
    # Pool = union of each side's (League, SEASON) pair. Season has to be part
    # of the key: filtering on league alone, once more than one season is
    # loaded, ranks a player against a pool that mixes several seasons of that
    # league at once, which is meaningless and fails silently.
    pairs = {(rowA["League"], rowA["Season"]), (rowB["League"], rowB["Season"])}
    league_season = pd.Series(list(zip(df["League"], df["Season"])), index=df.index)

    football_pool = pd.DataFrame()
    if want_football:
        mask_pool = (
            group_mask(df["Position"], role_name) &
            league_season.isin(pairs) &
            df["Minutes played"].between(min_minutes, max_minutes) &
            df["Age"].between(min_age, max_age)
        )
        football_pool = df[mask_pool].copy()

        # Guarantee both charted rows are in the pool. The minutes and age
        # sliders are meant to shape the comparison POOL, not to exclude the
        # two players being charted — without this, dragging a slider past
        # either player's own value dropped them with no explanation.
        absent = [i for i in (idxA, idxB) if i not in football_pool.index]
        if absent:
            football_pool = pd.concat([football_pool, df.loc[absent]])

        missing_m = [m for m in metrics if m not in football_pool.columns]
        if missing_m:
            st.error(f"Missing metric columns: {missing_m}")
            return

        for m in metrics:
            football_pool[m] = pd.to_numeric(football_pool[m], errors="coerce")
        football_pool = football_pool.dropna(subset=metrics)

        # dropna() runs AFTER the re-add above, so a charted row with a blank
        # value in any selected metric can still be evicted here. Say which
        # side and which metric rather than letting a later .loc raise.
        if not football_pool.empty:
            for _idx, _side, _row in ((idxA, "A", rowA), (idxB, "B", rowB)):
                if _idx not in football_pool.index:
                    _blank = [m for m in metrics if pd.isna(pd.to_numeric(pd.Series([_row.get(m)]), errors="coerce").iloc[0])]
                    st.warning(
                        f"{_row['Player']} ({_row['Season']}, {_row['Team']}) has no value for "
                        f"{', '.join(_blank) or 'one of the selected metrics'} — side {_side} "
                        f"cannot be charted. Deselect that metric or pick another season."
                    )
                    return

    # ---- Physical pool: a SEPARATE population — only rows that actually have
    # physical data (350+ physical minutes, outfield — enforced upstream by
    # build_physical.py, never re-derived here), never mixed with the football
    # dropna/ranking above. Thin-league floor: under PHYS_MIN_POOL qualifying
    # players isn't a reliable population to rank against — widen to every
    # league with physical coverage instead (still role-filtered).
    physical_pool = pd.DataFrame()
    if want_physical:
        if phys_pool_choice == "Top 5 Leagues":
            phys_leagues = set(TOP5_EUROPE_LEAGUES)
        elif phys_pool_choice == "Top 9 Europe":
            phys_leagues = set(TOP9_EUROPE_LEAGUES)
        elif phys_pool_choice == "All leagues":
            phys_leagues = set(df["League"].unique())
        else:  # "Same as football pool"
            phys_leagues = {rowA["League"], rowB["League"]}

        def _physical_candidates(leagues):
            cand = df[
                group_mask(df["Position"], role_name) &
                df["League"].isin(leagues)
            ].copy()
            if "Wyscout ID" not in cand.columns:
                return cand.iloc[0:0]
            for label, raw_key in PHYSICAL_METRIC_MAP.items():
                cand[label] = [
                    _physical_value(wid, season, raw_key)
                    for wid, season in zip(cand["Wyscout ID"], cand.get("Season", pd.Series(index=cand.index, dtype=object)))
                ]
            return cand.dropna(subset=PHYSICAL_RADAR_METRICS + ["Player"])

        physical_pool = _physical_candidates(phys_leagues)
        if len(physical_pool) < PHYS_MIN_POOL:
            physical_pool = _physical_candidates(set(df["League"].unique()))

    football_empty = want_football and football_pool.empty
    physical_empty = want_physical and physical_pool.empty

    if football_empty and (physical_empty or not want_physical):
        st.warning("No players remain in pool after filters.")
        return
    elif physical_empty and not football_empty:
        st.info(
            "No players with physical data (350+ physical minutes, outfield) in the "
            "chosen Physical pool. Try a wider Physical pool, or switch Metrics back to 'Football only'."
        )
        return
    elif football_empty and physical_empty:
        st.warning("No players remain in either pool after filters.")
        return

    football_pool_pct = football_pool[metrics].rank(pct=True) * 100.0 if want_football else pd.DataFrame()
    physical_pool_pct = physical_pool[PHYSICAL_RADAR_METRICS].rank(pct=True) * 100.0 if want_physical else pd.DataFrame()

    def pct_for_football(idx) -> np.ndarray:
        if not want_football or not metrics:
            return np.array([])
        if idx not in football_pool.index:
            return np.full(len(metrics), np.nan)
        # Whole-row .loc, not .loc[idx, metrics]: CB_METRICS repeats "Accurate
        # passes, %" (pre-existing, not touched here), which gives
        # football_pool_pct a genuine duplicate-named column. Re-selecting
        # with the metrics list against a frame that already has that
        # duplicate multiplies matches combinatorially (19 labels, 21 values
        # — caught live in testing). A plain whole-row .loc keeps every
        # column, duplicates included, exactly 1:1 with how it was built.
        return football_pool_pct.loc[idx].to_numpy(dtype=float)

    def pct_for_physical(idx) -> np.ndarray:
        if not want_physical:
            return np.array([])
        if idx not in physical_pool.index:
            return np.full(len(PHYSICAL_RADAR_METRICS), np.nan)
        return physical_pool_pct.loc[idx].to_numpy(dtype=float)

    def pct_for(idx) -> np.ndarray:
        return np.concatenate([pct_for_football(idx), pct_for_physical(idx)])

    # Percentiles for A & B vs pool (0–100 scale). Looked up by row INDEX. The
    # old pct_for() re-matched on player name and averaged across every row that
    # matched, so a player with a transfer or a cup run was charted as the MEAN
    # of their season rows rather than the row actually selected — and with two
    # seasons loaded it averaged across seasons too.
    A_r = pct_for(idxA)
    B_r = pct_for(idxB)
    AVG_r = np.full(len(A_r), 50.0)

    labels = []
    if want_football:
        labels += [clean_label(m) for m in metrics]
    if want_physical:
        labels += [clean_label(m) for m in PHYSICAL_RADAR_METRICS]

    # TRUE deciles (0..100) for each metric — displayed at 1dp (extras) — each
    # group from its OWN pool, matching the percentiles above.
    qs = np.linspace(0, 100, NUM_RINGS)
    decile_ticks = []
    if want_football:
        decile_ticks += [np.nanpercentile(football_pool[m].values, qs) for m in metrics]
    if want_physical:
        decile_ticks += [np.nanpercentile(physical_pool[m].values, qs) for m in PHYSICAL_RADAR_METRICS]

    # Football/Physical boundary (for the divider below) — only meaningful
    # when both groups are on the wheel AND still contiguous; sort_by_gap
    # interleaves the axes, so the divider is skipped in that case.
    n_football = len(metrics) if want_football else 0
    show_divider = want_football and want_physical and not sort_by_gap

    if sort_by_gap:
        order = np.argsort(-np.abs(A_r - B_r))
        labels       = [labels[i] for i in order]
        A_r          = A_r[order]
        B_r          = B_r[order]
        AVG_r        = AVG_r[order]
        decile_ticks = [decile_ticks[i] for i in order]

    # Season goes in the subtitle. On a same-player cross-season chart the two
    # headers are otherwise identical and the graphic is unreadable.
    minsA = fmt_minutes(rowA.get("Minutes played"))
    minsB = fmt_minutes(rowB.get("Minutes played"))
    headerA = f"{pA}"
    subA    = f"{rowA['Team']} — {rowA['League']}"
    subA2   = f"{rowA['Season']} · {minsA}"
    headerB = f"{pB}"
    subB    = f"{rowB['Team']} — {rowB['League']}"
    subB2   = f"{rowB['Season']} · {minsB}"

    # Filenames need the season too, else A-vs-A across two seasons writes the
    # same name twice and the second download overwrites the first.
    fname = (f"{pA.replace(' ','_')}_{rowA['Season']}"
             f"_vs_{pB.replace(' ','_')}_{rowB['Season']}_radar")

    with right:
        fig = draw_radar(labels, A_r, B_r, decile_ticks,
                         headerA, subA, subA2, headerB, subB, subB2,
                         show_avg=show_avg, AVG_r=AVG_r,
                         n_football=n_football, show_divider=show_divider)
        st.caption(
            "Ring labels show the **actual dataset values** at each decile (0–100th), rounded to **1 decimal place**. "
            "Axis labels are centered on their metric angle, auto-flipped upright, and placed outside the 100 ring."
        )
        st.pyplot(fig, width="stretch")

        buf_png = io.BytesIO()
        fig.savefig(buf_png, format="png", dpi=340, bbox_inches="tight")
        st.download_button("⬇️ Download PNG", data=buf_png.getvalue(),
                           file_name=f"{fname}.png",
                           mime="image/png", key=f"{role_name}_png")

        buf_svg = io.BytesIO()
        fig.savefig(buf_svg, format="svg", bbox_inches="tight")
        st.download_button("⬇️ Download SVG", data=buf_svg.getvalue(),
                           file_name=f"{fname}.svg",
                           mime="image/svg+xml", key=f"{role_name}_svg")

# ══════════════════════════════════════════════════════════════════════════
# TEAMS MODE
# ══════════════════════════════════════════════════════════════════════════
# Metric list lifted from team_hq.py's Section 8 comparison radar, which is the
# agreed visual foundation. The DATA handling below is deliberately not a copy
# of that section: team_hq.py loads exactly one season file, so it never had to
# key on season, and its percentile helper uses (s <= v).mean(), which behaves
# like rank(method='max') on ties. This app uses rank(pct=True,
# method='average') everywhere, so teams follow that too rather than importing
# a second convention that would disagree with the player side on tied values.
TEAM_RADAR_METRICS = [
    "xG p90", "Goals p90", "Touches in Box p90",
    "xG Against p90", "Goals Against p90", "PPDA",
    "Possession %", "Passes p90", "Passes to Final Third p90",
    "Long Passes p90", "Points p90", "Expected Points p90",
]

# Lower is better for these — the percentile is inverted so "good" is always
# outward on the radar, and the ring tick labels are reversed to match.
TEAM_INVERT_METRICS = {"xG Against p90", "Goals Against p90", "Shots Against p90", "PPDA"}

TEAM_LABEL_SHORT = {
    "Touches in Box p90": "Touches in Box",
    "Passes to Final Third p90": "Passes to Final 3rd",
    "Expected Points p90": "xPoints",
    "Goals Against p90": "Goals Against",
    "xG Against p90": "xG Against",
    "Long Passes p90": "Long Passes",
    "Possession %": "Possession",
}


def team_label(m):
    if m in TEAM_LABEL_SHORT:
        return TEAM_LABEL_SHORT[m]
    return re.sub(r"\s*p90$", "", m).strip()


def derive_team_rates(frame):
    """Points p90 / Expected Points p90 are per-match rates the source file does
    not carry directly. Same derivation team_hq.py does, but applied per row so
    it stays correct when several seasons are loaded at once."""
    out = frame.copy()
    matches = pd.to_numeric(out.get("Matches"), errors="coerce").replace(0, np.nan)
    for src, dst in (("Points", "Points p90"), ("Expected Points", "Expected Points p90")):
        if src in out.columns and dst not in out.columns:
            vals = pd.to_numeric(out[src], errors="coerce")
            out[dst] = vals / matches if matches is not None else vals
    return out


def team_row_label(r):
    """Teams need the LEAGUE to be identifiable, for a different reason than
    players needed a Wyscout ID. Verified across all 7,038 rows in the six team
    season files:
        (Team, Season)          collides on 76 rows (1.080%)
        (Team, League, Season)  collides on 0 rows
    The collisions are real distinct clubs sharing a name across countries —
    Arsenal (England 1) and Arsenal (Argentina 1), Liverpool and Liverpool
    (Uruguay 1), Everton and Everton (Chile 1). There is no team ID column, so
    league IS the disambiguator here."""
    return f"{r['League']}"


def select_team_row(frame, teams, key_prefix, default_index, side_label):
    """Independent Team and Season selectors, mirroring select_player_row.

    A third League selector appears only when (team, season) is ambiguous, which
    for teams means two different clubs share a name in that season.
    """
    t = st.selectbox(
        f"Team {side_label}", teams,
        index=min(default_index, len(teams) - 1), key=f"{key_prefix}_t",
    )
    sub = frame[frame["Team"] == t]
    seasons = sorted(sub["Season"].dropna().astype(str).unique().tolist(), reverse=True)
    if not seasons:
        return None
    s = st.selectbox(f"Season {side_label}", seasons, index=0, key=f"{key_prefix}_s")

    cand = sub[sub["Season"].astype(str) == s]
    if cand.empty:
        return None
    if len(cand) == 1:
        return cand.index[0]

    opts = [team_row_label(r) for _, r in cand.iterrows()]
    choice = st.selectbox(
        f"League {side_label}", opts, index=0, key=f"{key_prefix}_l",
        help="Two different clubs share this name in this season — pick which one.",
    )
    return cand.index[opts.index(choice)]


def build_team_page(tdf):
    left, right = st.columns([1, 3], vertical_alignment="top")

    tdf = derive_team_rates(tdf)
    avail = [m for m in TEAM_RADAR_METRICS if m in tdf.columns]

    with left:
        st.subheader("Controls (teams)")

        teams = sorted(tdf["Team"].dropna().astype(str).unique().tolist())
        if len(teams) < 2:
            st.error("Not enough teams in the loaded seasons.")
            return

        idxA = select_team_row(tdf, teams, "team_A", 0, "A (red)")
        idxB = select_team_row(tdf, teams, "team_B", 1, "B (blue)")
        if idxA is None or idxB is None:
            st.warning("Pick a team and season on both sides.")
            return
        if idxA == idxB:
            st.warning("Both sides point at the same row — change the team or the season.")
            return

        metrics = st.multiselect("Metrics", avail, avail, key="team_metrics")
        if len(metrics) < 5:
            st.warning("Pick at least 5 metrics.")
            return
        sort_by_gap = st.checkbox("Sort axes by biggest gap", False, key="team_gap")
        show_avg    = st.checkbox("Show pool average (thin line)", True, key="team_avg")

    rowA = tdf.loc[idxA]
    rowB = tdf.loc[idxB]

    # Pool = union of each side's (League, SEASON), exactly as on the player
    # side. team_hq.py pools on league alone, which is only equivalent because
    # it loads a single season; here that would rank a team against a mixture of
    # its own league across several years.
    pairs = {(rowA["League"], rowA["Season"]), (rowB["League"], rowB["Season"])}
    league_season = pd.Series(list(zip(tdf["League"], tdf["Season"])), index=tdf.index)
    pool = tdf[league_season.isin(pairs)].copy()

    for m in metrics:
        pool[m] = pd.to_numeric(pool[m], errors="coerce")
    pool = pool.dropna(subset=metrics)
    if pool.empty:
        st.warning("No teams remain in the pool for these metrics.")
        return
    for idx, side, row in ((idxA, "A", rowA), (idxB, "B", rowB)):
        if idx not in pool.index:
            st.warning(
                f"{row['Team']} ({row['Season']}, {row['League']}) has no value for one of "
                f"the selected metrics — side {side} cannot be charted."
            )
            return

    # rank(pct=True, method='average', ascending=not invert) — the convention
    # used across this app. NOT 100 - rank_asc(), which is off by exactly 100/n
    # against a reversed sort, and NOT (s <= v).mean(), which inflates ties.
    pct = pd.DataFrame(index=pool.index)
    for m in metrics:
        pct[m] = pool[m].rank(pct=True, method="average",
                              ascending=(m not in TEAM_INVERT_METRICS)) * 100.0

    A_r = pct.loc[idxA, metrics].to_numpy(dtype=float)
    B_r = pct.loc[idxB, metrics].to_numpy(dtype=float)
    AVG_r = np.full(len(metrics), 50.0)

    labels = [team_label(m) for m in metrics]

    # Ring labels show real values at each decile. For an inverted metric the
    # scale runs the other way, so the tick sequence is reversed to keep the
    # outermost ring meaning "best" on every axis.
    qs = np.linspace(0, 100, NUM_RINGS)
    decile_ticks = []
    for m in metrics:
        vals = np.nanpercentile(pool[m].values, qs)
        decile_ticks.append(vals[::-1] if m in TEAM_INVERT_METRICS else vals)

    if sort_by_gap:
        order = np.argsort(-np.abs(A_r - B_r))
        labels       = [labels[i] for i in order]
        A_r          = A_r[order]
        B_r          = B_r[order]
        AVG_r        = AVG_r[order]
        decile_ticks = [decile_ticks[i] for i in order]

    def _mts(r):
        try:
            return f"{int(float(r.get('Matches')))} matches"
        except (TypeError, ValueError):
            return "Matches N/A"

    with right:
        fig = draw_radar(
            labels, A_r, B_r, decile_ticks,
            rowA["Team"], f"{rowA['League']}", f"{rowA['Season']} · {_mts(rowA)}",
            rowB["Team"], f"{rowB['League']}", f"{rowB['Season']} · {_mts(rowB)}",
            show_avg=show_avg, AVG_r=AVG_r,
        )
        st.caption(
            "Ring labels show the **actual dataset values** at each decile. Polygons are "
            "**percentile rank** against the combined (league, season) pool of both teams. "
            "Lower-is-better metrics (xG Against, Goals Against, PPDA) are inverted so "
            "outward is always better."
        )
        st.pyplot(fig, width="stretch")

        fname = (f"{rowA['Team'].replace(' ','_')}_{rowA['Season']}"
                 f"_vs_{rowB['Team'].replace(' ','_')}_{rowB['Season']}_team_radar")
        buf_png = io.BytesIO()
        fig.savefig(buf_png, format="png", dpi=340, bbox_inches="tight")
        st.download_button("⬇️ Download PNG", data=buf_png.getvalue(),
                           file_name=f"{fname}.png", mime="image/png", key="team_png")
        buf_svg = io.BytesIO()
        fig.savefig(buf_svg, format="svg", bbox_inches="tight")
        st.download_button("⬇️ Download SVG", data=buf_svg.getvalue(),
                           file_name=f"{fname}.svg", mime="image/svg+xml", key="team_svg")


# ====== THE BIG, CLEAR TOGGLE ======
if MODE == "Players":
    tabs = st.tabs(["Centre Backs", "Full Backs", "Midfielders", "Attackers", "Forwards"])

    with tabs[0]:
        build_role_page("Centre Backs")
    with tabs[1]:
        build_role_page("Full Backs")
    with tabs[2]:
        build_role_page("Midfielders")
    with tabs[3]:
        build_role_page("Attackers")
    with tabs[4]:
        build_role_page("Forwards")
else:
    tdf, team_seasons = season_source_picker("teams", key_prefix="tc", default_count=2)
    if tdf is None or tdf.empty:
        st.warning("Select at least one team season above, or upload a CSV, to continue.")
        st.stop()
    t_required = {"Team", "League", "Season"}
    t_missing = [c for c in t_required if c not in tdf.columns]
    if t_missing:
        st.error(f"Team dataset missing required columns: {t_missing}")
        st.stop()
    tdf["Season"] = tdf["Season"].astype(str)
    st.caption(f"Loaded: {', '.join(team_seasons)}  —  {len(tdf):,} team-season rows")
    build_team_page(tdf)






