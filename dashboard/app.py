"""
Streamlit dashboard for IPL live scores.

Run:  .venv/bin/streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scraper.cricbuzz import discover_ipl_matches, fetch_live, pick_live_or_next
from scraper.stats import compute, overs_to_balls
from scraper.iplt20 import fetch_match_videos, parse_match_num
from models.predict import predict_win_prob
from models.prematch import predict as prematch_predict
from models.timeline import (
    find_cricsheet_match, compute_timeline, biggest_moments, player_wpa,
    _load_model as _load_winprob_model,
)
import pandas as pd

REFRESH_SEC = 30

# Primary brand colours for IPL 2026 franchises, keyed by shortName.
TEAM_COLOURS = {
    "RCB":  ("#D5152B", "#000000"),
    "GT":   ("#1B2133", "#B0A164"),
    "CSK":  ("#FDB913", "#1B49A4"),
    "MI":   ("#004BA0", "#D1AB3E"),
    "KKR":  ("#3A225D", "#F2C500"),
    "DC":   ("#17449B", "#EF1B23"),
    "PBKS": ("#AA4545", "#DCDDDF"),
    "RR":   ("#EA1A85", "#254AA5"),
    "SRH":  ("#F7A721", "#000000"),
    "LSG":  ("#005DB7", "#F57C1F"),
}

st.set_page_config(page_title="IPL Scores by KJX", layout="wide")

# Custom CSS: big readable score cards, subtle backgrounds, tight spacing.
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Orbitron:wght@600;800&display=swap');
      .block-container { padding-top: 1.2rem; padding-bottom: 3rem; }
      .brand-bar {
          margin: 0 0 18px 0;
          padding: 18px 24px;
          border-radius: 14px;
          background: linear-gradient(135deg, #0B1530 0%, #1E3A8A 45%, #E11D48 100%);
          box-shadow: 0 4px 18px rgba(0,0,0,0.25);
          display: flex; align-items: baseline; gap: 18px;
      }
      .brand-title {
          font-family: 'Bebas Neue', 'Impact', sans-serif;
          font-size: 62px; letter-spacing: 3px; line-height: 1;
          color: #FFD200;
          text-shadow: 0 2px 8px rgba(0,0,0,0.35);
          margin: 0;
      }
      .brand-title .red { color: #FFFFFF; }
      .brand-by {
          font-family: 'Orbitron', 'Courier New', monospace;
          font-size: 15px; letter-spacing: 4px; font-weight: 800;
          color: #F8FAFC; opacity: .85;
      }
      .brand-by .kjx {
          background: linear-gradient(90deg, #FFD200, #FFA500);
          -webkit-background-clip: text; background-clip: text;
          -webkit-text-fill-color: transparent;
          font-size: 22px;
      }
      .team-card {
          border-radius: 14px;
          padding: 18px 22px;
          color: white;
          min-height: 130px;
          box-shadow: 0 2px 10px rgba(0,0,0,0.18);
      }
      .team-card .name  { font-size: 14px; opacity: .85; letter-spacing: 1px; }
      .team-card .short { font-size: 28px; font-weight: 700; margin-top: 2px; }
      .team-card .score { font-size: 46px; font-weight: 800; line-height: 1.1; margin-top: 6px; }
      .team-card .overs { font-size: 14px; opacity: .85; margin-top: 2px; }
      .team-card .rr    { font-size: 12px; opacity: .75; margin-top: 6px; }
      .team-card.batting { outline: 3px solid #FFD200; }
      .status-bar {
          background: #0F172A; color: #E2E8F0;
          padding: 10px 18px; border-radius: 10px; margin: 14px 0 22px 0;
          font-size: 15px; display: flex; justify-content: space-between;
      }
      .status-bar b { color: #FFD200; }
      .player-row {
          padding: 8px 14px; border-radius: 10px;
          background: #F1F5F9; margin-bottom: 6px;
          display: flex; justify-content: space-between;
          font-size: 14px;
      }
      .player-row.active { background: #FEF3C7; border-left: 3px solid #D97706; }
      .player-row .name { font-weight: 600; color: #111827; }
      .player-row .fig  { color: #374151; font-variant-numeric: tabular-nums; }
      .player-row .meta { color: #6B7280; font-size: 12px; }
      .section-title {
          font-size: 13px; letter-spacing: 1.5px; color: #6B7280;
          font-weight: 600; margin: 4px 0 8px 0;
      }
      .metric-card {
          background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
          padding: 12px 14px; text-align: center;
      }
      .metric-card .label { font-size: 11px; color: #64748B; letter-spacing: 1px; }
      .metric-card .value { font-size: 24px; font-weight: 700; color: #0F172A; margin-top: 4px; }
      .recent-overs {
          font-family: 'JetBrains Mono', 'Menlo', monospace;
          background: #0F172A; color: #FFD200; padding: 12px 16px;
          border-radius: 8px; font-size: 17px; letter-spacing: 1px;
      }
      .winprob-wrap { margin: 20px 0 10px 0; }
      .winprob-bar {
          position: relative; height: 34px; border-radius: 6px;
          overflow: hidden; display: flex;
          box-shadow: inset 0 1px 3px rgba(0,0,0,0.18);
      }
      .winprob-left, .winprob-right {
          display: flex; align-items: center; justify-content: center;
          color: white; font-weight: 700; font-size: 15px;
          text-shadow: 0 1px 2px rgba(0,0,0,0.3);
      }
      .winprob-caption {
          text-align: center; font-size: 11px; letter-spacing: 1.5px;
          color: #6B7280; margin-top: 6px;
      }
      .forecast-cta {
          background: linear-gradient(135deg, #1E3A8A 0%, #4C1D95 100%);
          border-radius: 14px; padding: 22px 28px; margin: 22px 0;
          color: white; text-align: center;
          box-shadow: 0 4px 16px rgba(0,0,0,0.2);
      }
      .forecast-cta .emoji { font-size: 32px; }
      .forecast-cta .title {
          font-family: 'Bebas Neue', 'Impact', sans-serif;
          font-size: 32px; letter-spacing: 2px; margin-top: 6px;
      }
      .forecast-cta .sub { font-size: 13px; opacity: .85; margin-top: 4px; letter-spacing: 1px; }
      .forecast-score-row {
          display: flex; justify-content: space-around; align-items: center;
          background: #F8FAFC; border-radius: 12px; padding: 14px 18px;
          margin: 10px 0;
      }
      .forecast-score { text-align: center; }
      .forecast-score .team {
          font-family: 'Bebas Neue', sans-serif; font-size: 22px; letter-spacing: 2px;
          color: #0F172A;
      }
      .forecast-score .range {
          font-family: 'Orbitron', monospace; font-size: 26px; font-weight: 800;
          color: #1E3A8A; margin-top: 2px;
      }
      .form-pill {
          display: inline-block; width: 22px; height: 22px; line-height: 22px;
          text-align: center; border-radius: 4px; margin-right: 3px;
          font-size: 12px; font-weight: 700; color: white;
      }
      .form-W { background: #10B981; }
      .form-L { background: #EF4444; }
      .watch-row { display: flex; gap: 10px; margin: 0 0 16px 0; flex-wrap: wrap; }
      .watch-btn {
          display: inline-flex; align-items: center; gap: 8px;
          padding: 10px 18px; border-radius: 10px;
          font-weight: 700; font-size: 13px; letter-spacing: 1px;
          text-decoration: none !important;
          transition: transform .08s ease;
      }
      .watch-btn:hover { transform: translateY(-1px); text-decoration: none; }
      .watch-willow {
          background: linear-gradient(135deg, #1E1B4B 0%, #7C3AED 100%);
          color: white !important;
      }
      .watch-highlights {
          background: linear-gradient(135deg, #B91C1C 0%, #DC2626 100%);
          color: white !important;
      }
      .watch-iplt {
          background: linear-gradient(135deg, #1D4ED8 0%, #0EA5E9 100%);
          color: white !important;
      }
      .watch-btn .ico { font-size: 16px; }
      .highlights-grid {
          display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
          gap: 10px; margin-top: 12px;
      }
      .highlight-card {
          background: #F1F5F9; border: 1px solid #E2E8F0;
          border-left: 4px solid #0EA5E9; border-radius: 10px;
          padding: 12px 14px; text-decoration: none !important;
          color: #0F172A !important; display: block;
          transition: transform .08s ease, box-shadow .1s ease;
      }
      .highlight-card:hover {
          transform: translateY(-1px);
          box-shadow: 0 3px 10px rgba(14,165,233,0.18);
      }
      .highlight-card .title { font-weight: 600; font-size: 13px; line-height: 1.35; }
      .highlight-card .host { color: #64748B; font-size: 11px; letter-spacing: 1px; margin-top: 4px; }
      .moment-row {
          display: flex; align-items: center; gap: 14px;
          padding: 10px 14px; border-radius: 10px; margin-bottom: 6px;
          background: #F1F5F9; border-left: 4px solid #94A3B8;
      }
      .moment-row.up { border-left-color: #10B981; }
      .moment-row.down { border-left-color: #EF4444; }
      .moment-over {
          font-family: 'Orbitron', monospace; font-weight: 800; font-size: 14px;
          color: #0F172A; min-width: 54px;
      }
      .moment-detail { flex: 1; font-size: 13px; color: #1F2937; }
      .moment-swing { font-weight: 700; font-size: 14px; font-variant-numeric: tabular-nums; }
      .moment-swing.up { color: #047857; }
      .moment-swing.down { color: #B91C1C; }
      .wpa-bar {
          display: flex; align-items: center; gap: 10px;
          padding: 6px 10px; font-size: 13px;
      }
      .wpa-bar .name { flex: 0 0 160px; font-weight: 600; color: #111827; }
      .wpa-bar .trace {
          flex: 1; height: 12px; background: #E2E8F0; border-radius: 6px;
          overflow: hidden; position: relative;
      }
      .wpa-bar .fill {
          height: 100%; background: linear-gradient(90deg, #60A5FA, #2563EB);
      }
      .wpa-bar .val { min-width: 56px; text-align: right; font-variant-numeric: tabular-nums; color: #334155; }
      .brief {
          background: #FEFCE8; border-left: 4px solid #CA8A04;
          padding: 14px 18px; border-radius: 10px; margin: 12px 0;
          color: #3F2F00; line-height: 1.55; font-size: 14px;
      }
      .brief b { color: #0F172A; }
    </style>
    """,
    unsafe_allow_html=True,
)


def team_short(team: dict) -> str:
    return team.get("shortName") or team.get("teamSName") or team.get("name", "??")[:3].upper()


def team_name(team: dict) -> str:
    return team.get("name") or team.get("teamName") or "—"


def team_id(team: dict) -> int | None:
    return team.get("teamId") or team.get("id")


def team_colours(team: dict) -> tuple[str, str]:
    return TEAM_COLOURS.get(team_short(team), ("#334155", "#F1F5F9"))


def team_card_html(team: dict, innings: dict | None, is_batting: bool) -> str:
    bg, accent = team_colours(team)
    batting_class = "team-card batting" if is_batting else "team-card"
    short = team_short(team)
    name = team_name(team)
    if innings:
        score = f"{innings.get('score', 0)}/{innings.get('wickets', 0)}"
        overs = f"({innings.get('overs', 0)} overs)"
        try:
            rr = innings["score"] / innings["overs"] if innings.get("overs") else 0
            rr_txt = f"RR {rr:.2f}"
        except Exception:
            rr_txt = ""
    else:
        score = "—"
        overs = "yet to bat" if not is_batting else ""
        rr_txt = ""
    return f"""
      <div class="{batting_class}" style="background: linear-gradient(135deg, {bg} 0%, {bg}dd 100%);
           border-left: 6px solid {accent};">
        <div class="name">{name}</div>
        <div class="short">{short}</div>
        <div class="score">{score}</div>
        <div class="overs">{overs}</div>
        <div class="rr">{rr_txt}</div>
      </div>
    """


def player_row_html(p: dict, kind: str, active: bool) -> str:
    """kind is 'bat' or 'bowl'."""
    cls = "player-row active" if active else "player-row"
    name = p.get("name", "—")
    if kind == "bat":
        fig = f"{p.get('runs', 0)} ({p.get('balls', 0)})"
        meta = f"4s: {p.get('fours', 0)} · 6s: {p.get('sixes', 0)} · SR {p.get('strikeRate', '—')}"
    else:
        fig = f"{p.get('overs', 0)}-{p.get('maidens', 0)}-{p.get('runs', 0)}-{p.get('wickets', 0)}"
        meta = f"Econ {p.get('economy', '—')}"
    marker = "● " if active else "&nbsp;&nbsp;"
    return f"""
      <div class="{cls}">
        <div>
          <div class="name">{marker}{name}</div>
          <div class="meta">{meta}</div>
        </div>
        <div class="fig">{fig}</div>
      </div>
    """


def metric_card_html(label: str, value) -> str:
    v = "—" if value is None or value == "" else value
    return f"""
      <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value">{v}</div>
      </div>
    """


# --- sidebar: match picker ---
with st.sidebar:
    st.markdown("### Match")

    @st.cache_data(ttl=60)
    def _discover():
        return discover_ipl_matches()

    if st.button("Refresh match list"):
        st.cache_data.clear()

    matches = _discover()
    if not matches:
        st.error("No IPL 2026 matches found.")
        st.stop()

    preferred = pick_live_or_next(matches)
    default_idx = matches.index(preferred) if preferred else 0
    labels = [f"[{m.status_hint}] {m.title.split('-')[0].strip()}" for m in matches]
    pick = st.selectbox("Select", range(len(matches)), index=default_idx, format_func=lambda i: labels[i])
    match = matches[pick]

    auto_refresh = st.checkbox("Auto-refresh 30s", value=True)
    st.caption(f"[Source]({match.url})")


# --- fetch live state ---
snap = fetch_live(match.url)
if snap is None:
    st.error("Failed to extract live data. Try another match.")
    st.stop()

stats = compute(snap)

# --- brand header ---
st.markdown(
    """
    <div class='brand-bar'>
      <div class='brand-title'>IPL <span class='red'>SCORES</span></div>
      <div class='brand-by'>BY <span class='kjx'>KJX</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- match context strip ---
left_h, right_h = st.columns([3, 1])
with left_h:
    venue = (snap.raw_header.get("venueInfo") or snap.raw_header.get("venue") or {})
    venue_txt = f"{venue.get('ground', '')}, {venue.get('city', '')}".strip(", ")
    st.markdown(f"#### {snap.series_name or 'Indian Premier League 2026'}")
    st.caption(f"{match.title.split('-')[1].strip() if '-' in match.title else ''} · {venue_txt or snap.format}")
with right_h:
    st.markdown(f"<div style='text-align:right; color:#64748B; font-size:13px'>Updated {snap.fetched_at[11:19]} UTC</div>", unsafe_allow_html=True)

# --- watch buttons (Willow always; iplt20 highlights for completed matches) ---
_is_complete = (snap.state or "").lower() == "complete"
_match_num = parse_match_num(match.title) or parse_match_num(snap.raw_header.get("matchDesc", ""))

_buttons = [
    f"<a class='watch-btn watch-willow' href='https://www.willow.tv/live' target='_blank'>"
    f"<span class='ico'>📺</span> WATCH ON WILLOW</a>"
]
if _is_complete:
    _buttons.append(
        f"<a class='watch-btn watch-iplt' href='https://www.iplt20.com/videos' target='_blank'>"
        f"<span class='ico'>🎬</span> ALL HIGHLIGHTS ON IPLT20.COM</a>"
    )
st.markdown(f"<div class='watch-row'>{''.join(_buttons)}</div>", unsafe_allow_html=True)

# --- per-match iplt20 highlight cards (completed matches only) ---
if _is_complete and _match_num:
    @st.cache_data(ttl=600)
    def _iplt_videos(num: int):
        return fetch_match_videos(num)

    vids = _iplt_videos(_match_num)
    if vids:
        st.markdown("<div class='section-title'>MATCH HIGHLIGHTS · IPLT20.COM</div>", unsafe_allow_html=True)
        cards = "".join(
            f"<a class='highlight-card' href='{url}' target='_blank'>"
            f"  <div class='title'>{title}</div>"
            f"  <div class='host'>iplt20.com</div>"
            f"</a>"
            for title, url in vids
        )
        st.markdown(f"<div class='highlights-grid'>{cards}</div>", unsafe_allow_html=True)

# --- team scoreboard row ---
t1, t2 = snap.team1, snap.team2
t1_id, t2_id = team_id(t1), team_id(t2)

inn1 = next((i for i in snap.innings_scores if i.get("batTeamId") == t1_id), None)
inn2 = next((i for i in snap.innings_scores if i.get("batTeamId") == t2_id), None)

is_t1_batting = snap.bat_team_id == t1_id
is_t2_batting = snap.bat_team_id == t2_id

col_l, col_mid, col_r = st.columns([5, 1, 5])
with col_l:
    st.markdown(team_card_html(t1, inn1, is_t1_batting), unsafe_allow_html=True)
with col_mid:
    st.markdown(
        "<div style='text-align:center; font-size:22px; color:#94A3B8; padding-top:50px;'>VS</div>",
        unsafe_allow_html=True,
    )
with col_r:
    st.markdown(team_card_html(t2, inn2, is_t2_batting), unsafe_allow_html=True)

# --- pre-match forecast (shown only for upcoming matches) ---
is_preview = (snap.state or "").lower() == "preview" or "starts at" in (snap.status or "").lower()
if is_preview:
    venue_dict = snap.raw_header.get("venueInfo") or snap.raw_header.get("venue") or {}
    venue_name = venue_dict.get("ground", "") or ""
    t1_name = team_name(snap.team1)
    t2_name = team_name(snap.team2)

    st.markdown(
        f"""
        <div class='forecast-cta'>
          <div class='emoji'>🔮</div>
          <div class='title'>MATCH FORECAST</div>
          <div class='sub'>{t1_name} vs {t2_name} · click below to reveal predictions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View forecast — winner probability, projected scores, H2H, form", expanded=False):
        try:
            forecast = prematch_predict(t1_name, t2_name, venue_name)
        except Exception as e:
            forecast = None
            st.error(f"Forecast unavailable: {e}")

        if forecast:
            # Winner probability bar
            t1_sh = team_short(snap.team1)
            t2_sh = team_short(snap.team2)
            t1_bg, _ = team_colours(snap.team1)
            t2_bg, _ = team_colours(snap.team2)
            p1 = round(forecast.p_team1_wins * 100)
            p2 = 100 - p1
            st.markdown(
                f"""
                <div class='winprob-wrap'>
                  <div class='winprob-bar'>
                    <div class='winprob-left' style='background: {t1_bg}; flex: {p1};'>{t1_sh} {p1}%</div>
                    <div class='winprob-right' style='background: {t2_bg}; flex: {p2};'>{p2}% {t2_sh}</div>
                  </div>
                  <div class='winprob-caption'>PREDICTED WINNER</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Batting-first score projection — main "if they bat first" panel
            t1_bf_lo, t1_bf_hi, t1_bf_n = forecast.t1_bat_first_proj
            t2_bf_lo, t2_bf_hi, t2_bf_n = forecast.t2_bat_first_proj
            st.markdown("<div class='section-title'>IF THEY BAT FIRST</div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class='forecast-score-row'>
                  <div class='forecast-score'>
                    <div class='team'>{t1_sh}</div>
                    <div class='range'>{t1_bf_lo}–{t1_bf_hi}</div>
                    <div style='color:#64748B; font-size:11px; letter-spacing:1px; margin-top:2px;'>
                      {t1_bf_n} prior 1st-innings
                    </div>
                  </div>
                  <div style='font-size:26px; color:#94A3B8;'>vs</div>
                  <div class='forecast-score'>
                    <div class='team'>{t2_sh}</div>
                    <div class='range'>{t2_bf_lo}–{t2_bf_hi}</div>
                    <div style='color:#64748B; font-size:11px; letter-spacing:1px; margin-top:2px;'>
                      {t2_bf_n} prior 1st-innings
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # General (batting-order-agnostic) projection — for completeness
            t1_lo, t1_hi = forecast.projected_team1_score
            t2_lo, t2_hi = forecast.projected_team2_score
            st.caption(
                f"General projected totals (either innings): "
                f"**{t1_sh}** {t1_lo}–{t1_hi}  ·  **{t2_sh}** {t2_lo}–{t2_hi}"
            )

            # Form + H2H summary
            def form_pills(s: str) -> str:
                return "".join(f"<span class='form-pill form-{c}'>{c}</span>" for c in s)

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown(f"**{t1_sh} — recent form**")
                st.markdown(form_pills(forecast.t1_form_str), unsafe_allow_html=True)
            with col_t2:
                st.markdown(f"**{t2_sh} — recent form**")
                st.markdown(form_pills(forecast.t2_form_str), unsafe_allow_html=True)

            st.caption(f"**Head-to-head** — {t1_sh} vs {t2_sh}: {forecast.h2h_str}")
            st.caption(forecast.venue_note)
            st.caption(
                "Model: gradient-boosted classifier trained on Cricsheet 2008–2023. "
                "Test accuracy on 2024–25 seasons ~52% — pre-match IPL prediction is hard "
                "without toss result + playing XI. Use the H2H and form stats as the more reliable signal."
            )

# --- win probability bar (in-match model) ---
p_bat = predict_win_prob(snap)
if p_bat is not None:
    bat_team = t1 if is_t1_batting else (t2 if is_t2_batting else None)
    bowl_team = t2 if is_t1_batting else (t1 if is_t2_batting else None)
    if bat_team and bowl_team:
        bat_bg, _ = team_colours(bat_team)
        bowl_bg, _ = team_colours(bowl_team)
        bat_pct = round(p_bat * 100)
        bowl_pct = 100 - bat_pct
        st.markdown(
            f"""
            <div class='winprob-wrap'>
              <div class='winprob-bar'>
                <div class='winprob-left'
                     style='background: {bat_bg}; flex: {bat_pct};'>
                  {team_short(bat_team)} {bat_pct}%
                </div>
                <div class='winprob-right'
                     style='background: {bowl_bg}; flex: {bowl_pct};'>
                  {bowl_pct}% {team_short(bowl_team)}
                </div>
              </div>
              <div class='winprob-caption'>WIN PROBABILITY</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- status bar ---
status_right = ""
if snap.target:
    status_right = f"Target <b>{snap.target}</b>"
elif snap.current_innings_id == 1:
    status_right = "1st innings"
st.markdown(
    f"<div class='status-bar'><span>{snap.status or snap.state or '—'}</span>"
    f"<span>{status_right}</span></div>",
    unsafe_allow_html=True,
)

# --- live metric cards (6 across) ---
st.markdown("<div class='section-title'>LIVE</div>", unsafe_allow_html=True)
m = st.columns(6)
cards = [
    ("CRR",          snap.current_run_rate),
    ("RRR",          snap.required_run_rate if snap.required_run_rate not in (None, 0) else None),
    ("PROJECTED",    stats.projected_innings_runs),
    ("NEEDED",       stats.runs_needed),
    ("BALLS LEFT",   stats.balls_remaining),
    ("NRR DIFF",     stats.net_run_rate_match),
]
for col, (lbl, val) in zip(m, cards):
    col.markdown(metric_card_html(lbl, val), unsafe_allow_html=True)

st.write("")  # spacer

# --- batters + bowlers ---
c_bat, c_bowl = st.columns(2)
with c_bat:
    st.markdown("<div class='section-title'>AT THE CREASE</div>", unsafe_allow_html=True)
    if snap.striker:
        st.markdown(player_row_html(snap.striker, "bat", active=True), unsafe_allow_html=True)
    if snap.non_striker:
        st.markdown(player_row_html(snap.non_striker, "bat", active=False), unsafe_allow_html=True)
    if not (snap.striker or snap.non_striker):
        st.info("No batters on the crease yet.")
    if snap.partnership_runs is not None:
        st.caption(f"Partnership: {snap.partnership_runs} ({snap.partnership_balls} balls)")

with c_bowl:
    st.markdown("<div class='section-title'>BOWLING</div>", unsafe_allow_html=True)
    if snap.bowler_striker:
        st.markdown(player_row_html(snap.bowler_striker, "bowl", active=True), unsafe_allow_html=True)
    if snap.bowler_non_striker:
        st.markdown(player_row_html(snap.bowler_non_striker, "bowl", active=False), unsafe_allow_html=True)
    if not (snap.bowler_striker or snap.bowler_non_striker):
        st.info("No bowler on yet.")

# --- recent overs + innings breakdown ---
c_r, c_i = st.columns([1, 1])
with c_r:
    st.markdown("<div class='section-title'>RECENT OVERS</div>", unsafe_allow_html=True)
    if snap.recent_ovr_stats:
        st.markdown(f"<div class='recent-overs'>{snap.recent_ovr_stats}</div>", unsafe_allow_html=True)
    else:
        st.caption("Recent-overs data unavailable.")

with c_i:
    st.markdown("<div class='section-title'>INNINGS</div>", unsafe_allow_html=True)
    if snap.innings_scores:
        rows = [
            {
                "Inn": inn.get("inningsId"),
                "Team": inn.get("batTeamName"),
                "Score": f"{inn.get('score')}/{inn.get('wickets')}",
                "Overs": inn.get("overs"),
                "Balls": inn.get("ballNbr"),
            }
            for inn in snap.innings_scores
        ]
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.caption("Match not yet started.")

# ============================================================
# UNIQUE FEATURES
# ============================================================

def _auto_match_brief(snap, stats, p_bat, t1_sh, t2_sh) -> str:
    """Template-based 2-paragraph summary of the current state."""
    bat_short = t1_sh if snap.bat_team_id == team_id(snap.team1) else t2_sh
    bowl_short = t2_sh if bat_short == t1_sh else t1_sh

    if not snap.runs:
        return (f"<b>{t1_sh}</b> vs <b>{t2_sh}</b> — match hasn't started yet. "
                f"{snap.status}.")

    parts = []
    # State summary
    parts.append(f"<b>{bat_short}</b> are <b>{snap.runs}/{snap.wickets}</b> "
                 f"after <b>{snap.overs} overs</b> (CRR {snap.current_run_rate}).")
    # Striker context
    if snap.striker and snap.striker.get("name"):
        s = snap.striker
        parts.append(f"{s['name']} is anchoring at <b>{s['runs']}({s['balls']})</b>, SR {s.get('strikeRate', '—')}.")
    # Bowler context
    if snap.bowler_striker and snap.bowler_striker.get("name"):
        b = snap.bowler_striker
        parts.append(f"{b['name']} has figures of <b>{b['overs']}-{b['maidens']}-{b['runs']}-{b['wickets']}</b>.")
    # Chase or set
    if snap.target and snap.current_innings_id == 2:
        needed = stats.runs_needed or 0
        parts.append(
            f"Chase is <b>{'on' if (p_bat or 0) > 0.5 else 'slipping'}</b>: need "
            f"<b>{needed} off {stats.balls_remaining} balls</b> at RRR "
            f"<b>{snap.required_run_rate}</b>."
        )
    elif snap.current_innings_id == 1 and stats.projected_innings_runs:
        parts.append(f"Projected to finish on <b>{stats.projected_innings_runs}</b>.")
    # Win prob framing
    if p_bat is not None:
        winning_team = bat_short if p_bat > 0.5 else bowl_short
        pct = round((p_bat if p_bat > 0.5 else 1 - p_bat) * 100)
        parts.append(f"Model favours <b>{winning_team}</b> at <b>{pct}%</b>.")
    return " ".join(parts)


# --- AUTO MATCH BRIEF (always visible when match has started) ---
if snap.runs is not None:
    t1_short = team_short(snap.team1)
    t2_short = team_short(snap.team2)
    brief_text = _auto_match_brief(snap, stats, p_bat, t1_short, t2_short)
    st.markdown("<div class='section-title'>📝 MATCH BRIEF</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='brief'>{brief_text}</div>", unsafe_allow_html=True)


# --- MATCH PULSE: win-prob timeline + biggest moments + WPA ---
# Only works for completed matches we have in Cricsheet.
_is_complete_now = (snap.state or "").lower() == "complete"
if _is_complete_now:
    t1_full = team_name(snap.team1)
    t2_full = team_name(snap.team2)

    # Try to get the actual live-match date from Cricbuzz matchInfo.startDate (unix ms).
    _cur_date = None
    _start_ms = snap.raw_header.get("startDate")
    if isinstance(_start_ms, (int, float)) and _start_ms > 0:
        import datetime as _dt
        try:
            _cur_date = _dt.datetime.utcfromtimestamp(_start_ms / 1000).date()
        except Exception:
            _cur_date = None

    @st.cache_data(ttl=3600)
    def _timeline_bundle(t1, t2, date_iso):
        d = None
        if date_iso:
            try:
                import datetime as _dt
                d = _dt.date.fromisoformat(date_iso)
            except Exception:
                pass
        m, md, exact = find_cricsheet_match(t1, t2, date=d)
        if not m:
            return None
        tl = compute_timeline(m)
        moms = biggest_moments(tl, top_n=5)
        wpa = player_wpa(tl)
        return {
            "timeline": tl,
            "moments": moms,
            "wpa": wpa,
            "date": md.isoformat() if md else "",
            "is_exact_match": exact,
        }

    bundle = _timeline_bundle(t1_full, t2_full, _cur_date.isoformat() if _cur_date else "")
    if bundle:
        tl = bundle["timeline"]
        t1_sh = team_short(snap.team1)
        t2_sh = team_short(snap.team2)

        # Orient: always show P(team1 wins), consistent across both innings.
        t1_full_canon = team_name(snap.team1)
        chart_data = []
        for b in tl:
            p_team1 = b.win_prob_bat if b.bat_team == t1_full_canon else (1 - b.win_prob_bat)
            chart_data.append({
                "ball": b.ball_idx,
                f"{t1_sh} win %": round(p_team1 * 100, 1),
                f"{t2_sh} win %": round((1 - p_team1) * 100, 1),
            })
        df_chart = pd.DataFrame(chart_data).set_index("ball")

        st.divider()
        _date_label = bundle["date"]
        st.markdown(f"<div class='section-title'>🔥 MATCH PULSE · {_date_label}</div>", unsafe_allow_html=True)
        if bundle["is_exact_match"]:
            st.caption(
                f"Replaying every delivery of this match through the in-match model."
            )
        else:
            today_iso = _cur_date.isoformat() if _cur_date else "today's match"
            st.warning(
                f"⚠️ Today's match ({today_iso}) is not yet in the historical dataset "
                f"(Cricsheet typically uploads with a ~1 day lag). "
                f"**Showing the most recent prior {t1_sh} vs {t2_sh} match ({_date_label}) instead** — "
                f"stats below are from that game, not today's. Check back tomorrow for today's analytics."
            )
        st.line_chart(df_chart, height=220, color=["#1E3A8A", "#E11D48"])

        # Biggest moments
        st.markdown("<div class='section-title'>💥 BIGGEST MOMENTS</div>", unsafe_allow_html=True)
        for m in bundle["moments"]:
            evt = "WICKET" if m.is_wicket else (f"{m.runs} run{'s' if m.runs != 1 else ''}")
            direction_cls = "up" if m.swing > 0 else "down"
            swing_pct = round(abs(m.swing) * 100)
            # Which team gained from this swing?
            gained = m.bat_team if m.swing > 0 else snap.raw_header.get("team1", {}).get("name", "other team")
            if m.swing < 0:
                # Bat team lost; bowling team gained — find the bowling team from the current ball
                gained = snap.team1["name"] if m.bat_team == snap.team2.get("name", "") else snap.team2["name"]
            try:
                gained_short = next(
                    team_short(t) for t in [snap.team1, snap.team2]
                    if team_name(t) == gained
                )
            except StopIteration:
                gained_short = gained[:3].upper()
            st.markdown(
                f"""
                <div class='moment-row {direction_cls}'>
                  <div class='moment-over'>{m.over:.1f}</div>
                  <div class='moment-detail'>
                    <b>{evt}</b> · {m.batter} vs {m.bowler}
                    <span style='color:#64748B;'>({int(round(m.win_prob_bat_before * 100))}% → {int(round(m.win_prob_bat_after * 100))}%)</span>
                  </div>
                  <div class='moment-swing {direction_cls}'>
                    {'+' if m.swing > 0 else '-'}{swing_pct}% → {gained_short}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Top performers by WPA
        def _wpa_bars(entries, label):
            if not entries:
                return
            st.markdown(f"<div class='section-title'>{label}</div>", unsafe_allow_html=True)
            top = [(n, v) for n, v in entries[:5] if v > 0]
            if not top:
                st.caption("No positive WPA contributors.")
                return
            max_v = max(v for _, v in top)
            for name, v in top:
                pct = v / max_v * 100
                st.markdown(
                    f"""
                    <div class='wpa-bar'>
                      <div class='name'>{name}</div>
                      <div class='trace'><div class='fill' style='width:{pct:.0f}%;'></div></div>
                      <div class='val'>{v:+.3f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        col_b, col_w = st.columns(2)
        with col_b:
            _wpa_bars(bundle["wpa"]["batters"], "🏏 TOP BATTERS BY WPA")
        with col_w:
            _wpa_bars(bundle["wpa"]["bowlers"], "🎯 TOP BOWLERS BY WPA")

        st.caption(
            "**WPA** (Win Probability Added) — how much each player shifted their team's "
            "win % across the match. Positive = hero; negative = costly."
        )


# --- WHAT-IF SIMULATOR (for live / mid-match only) ---
if snap.runs is not None and (snap.state or "").lower() != "complete":
    st.divider()
    st.markdown("<div class='section-title'>🎲 WHAT-IF SIMULATOR</div>", unsafe_allow_html=True)
    st.caption("Tweak the state and see how the in-match model reacts.")
    sim_c1, sim_c2, sim_c3 = st.columns(3)
    extra_wkts = sim_c1.slider("Extra wickets lost", 0, 5, 0)
    extra_balls = sim_c2.slider("Extra balls bowled", 0, 30, 0)
    extra_runs = sim_c3.slider("Extra runs scored", 0, 60, 0)

    bundle = _load_winprob_model()
    model, features = bundle["model"], bundle["features"]

    new_balls_bowled = overs_to_balls(snap.overs or 0) + extra_balls
    new_wickets = (snap.wickets or 0) + extra_wkts
    new_runs = (snap.runs or 0) + extra_runs
    balls_remaining = max(0, 120 - new_balls_bowled)
    runs_needed = max(0, (snap.target or 0) - new_runs) if snap.target else 0
    crr = (new_runs / new_balls_bowled * 6) if new_balls_bowled else 0
    rrr = (runs_needed / balls_remaining * 6) if balls_remaining and snap.target else 0

    feats = {
        "innings": snap.current_innings_id or 1,
        "balls_bowled": new_balls_bowled,
        "balls_remaining": balls_remaining,
        "wickets": new_wickets,
        "wickets_in_hand": max(0, 10 - new_wickets),
        "runs": new_runs,
        "target": snap.target or 0,
        "runs_needed": runs_needed,
        "crr": round(crr, 3),
        "rrr": round(rrr, 3),
    }
    X = pd.DataFrame([feats])[features]
    sim_p = float(model.predict_proba(X)[0, 1])
    bat_label = team_short(snap.team1) if snap.bat_team_id == team_id(snap.team1) else team_short(snap.team2)
    current = round((p_bat or 0.5) * 100)
    simulated = round(sim_p * 100)
    delta = simulated - current
    st.metric(
        label=f"Simulated P({bat_label} wins)",
        value=f"{simulated}%",
        delta=f"{delta:+d}% vs current",
    )


st.caption(f"Source: Cricbuzz · Snapshot {snap.fetched_at}")

if auto_refresh:
    time.sleep(REFRESH_SEC)
    st.rerun()
