import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

# ---------------- App & Database Configuration ----------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "football_lab_v7_1.db")
DEFAULT_ICON_URL = "https://img.icons8.com/color/96/football-ball-1.png"

st.set_page_config(
    page_title="Football Match Lab V7.2",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db():
    with db() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source_mode TEXT NOT NULL,
            fixture_id INTEGER,
            home TEXT NOT NULL,
            away TEXT NOT NULL,
            neutral_venue INTEGER DEFAULT 0,
            p_home REAL NOT NULL,
            p_draw REAL NOT NULL,
            p_away REAL NOT NULL,
            p_over15 REAL,
            p_over25 REAL,
            p_over35 REAL,
            p_over45 REAL,
            p_btts REAL,
            exp_home REAL,
            exp_away REAL,
            odd_h REAL,
            odd_d REAL,
            odd_a REAL,
            actual_home INTEGER,
            actual_away INTEGER,
            settled_at TEXT,
            home_attributes_json TEXT,
            away_attributes_json TEXT,
            home_players_json TEXT,
            away_players_json TEXT,
            match_context_json TEXT,
            home_form_json TEXT,
            away_form_json TEXT,
            model_meta_json TEXT
        )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS market_settlements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            market TEXT NOT NULL,
            selection TEXT NOT NULL,
            predicted_yes_probability REAL NOT NULL,
            selected_probability REAL NOT NULL,
            actual_yes INTEGER NOT NULL,
            result TEXT NOT NULL,
            settled_at TEXT NOT NULL,
            UNIQUE(prediction_id, market),
            FOREIGN KEY(prediction_id) REFERENCES predictions(id)
        )"""
        )


def settle_market_records(prediction_id, home_goals, away_goals, settled_at=None):
    settled_at = settled_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    total_goals = int(home_goals) + int(away_goals)
    with db() as con:
        row = con.execute(
            "SELECT * FROM predictions WHERE id = ?", (int(prediction_id),)
        ).fetchone()
        if row is None:
            return
        markets = [
            ("Over 1.5", float(row["p_over15"] or 0.0), total_goals >= 2),
            ("Over 2.5", float(row["p_over25"] or 0.0), total_goals >= 3),
            ("BTTS", float(row["p_btts"] or 0.0), int(home_goals) >= 1 and int(away_goals) >= 1),
        ]
        for market, p_yes, actual_yes in markets:
            selection = "Yes" if p_yes >= 0.5 else "No"
            selected_probability = p_yes if selection == "Yes" else 1.0 - p_yes
            won = (selection == "Yes" and actual_yes) or (selection == "No" and not actual_yes)
            con.execute(
                """INSERT INTO market_settlements
                (prediction_id, market, selection, predicted_yes_probability,
                 selected_probability, actual_yes, result, settled_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(prediction_id, market) DO UPDATE SET
                selection=excluded.selection,
                predicted_yes_probability=excluded.predicted_yes_probability,
                selected_probability=excluded.selected_probability,
                actual_yes=excluded.actual_yes,
                result=excluded.result,
                settled_at=COALESCE(market_settlements.settled_at, excluded.settled_at)""",
                (
                    int(prediction_id),
                    market,
                    selection,
                    p_yes,
                    selected_probability,
                    int(actual_yes),
                    "WIN" if won else "LOSS",
                    settled_at,
                ),
            )


init_db()

# ---------------- Score Matrix & Real-Life Mechanics ----------------
G = np.arange(13)
LG = np.array([math.lgamma(k + 1) for k in G])


def shrink_rate(obs_rate, sample_size, baseline=1.35, k=8.0):
    w = sample_size / (sample_size + k)
    return w * obs_rate + (1.0 - w) * baseline


def effective_home_advantage(data, user_home_adv, neutral_venue=False):
    if neutral_venue:
        return 1.00, "Neutral venue active (1.00x)"
    h_scope = str(data.get("home", {}).get("sample_scope", "")).lower()
    a_scope = str(data.get("away", {}).get("sample_scope", "")).lower()
    if "home matches only" in h_scope and "away matches only" in a_scope:
        return 1.00, "1.00x (Home/Away split stats already encode venue advantage)"
    if "home matches only" in h_scope or "away matches only" in a_scope:
        adj = 1.0 + 0.5 * (user_home_adv - 1.0)
        return round(adj, 3), f"{adj:.2f}x (Halved because one side uses venue-split stats)"
    return float(user_home_adv), f"{user_home_adv:.2f}x (Standard venue multiplier)"


def calculate_expected_goals(data, elo_weight=0.35, league_baseline=1.35):
    h = data["home"]
    a = data["away"]

    h_stats = h.get("additional_stats") or {}
    a_stats = a.get("additional_stats") or {}

    h_gf_raw = float(h["gf"])
    h_ga_raw = float(h["ga"])
    a_gf_raw = float(a["gf"])
    a_ga_raw = float(a["ga"])

    if h_stats.get("xg") is not None:
        h_gf_raw = 0.60 * h_gf_raw + 0.40 * float(h_stats["xg"])
    if h_stats.get("xga") is not None:
        h_ga_raw = 0.60 * h_ga_raw + 0.40 * float(h_stats["xga"])
    if a_stats.get("xg") is not None:
        a_gf_raw = 0.60 * a_gf_raw + 0.40 * float(a_stats["xg"])
    if a_stats.get("xga") is not None:
        a_ga_raw = 0.60 * a_ga_raw + 0.40 * float(a_stats["xga"])

    if h_stats.get("xg") is not None and h_stats.get("shots") and float(h_stats["shots"]) >= 12:
        if float(h_stats["xg"]) / float(h_stats["shots"]) < 0.085:
            h_gf_raw *= 0.96
    if a_stats.get("xg") is not None and a_stats.get("shots") and float(a_stats["shots"]) >= 12:
        if float(a_stats["xg"]) / float(a_stats["shots"]) < 0.085:
            a_gf_raw *= 0.96

    h_gf_s = shrink_rate(h_gf_raw, h.get("sample_size", 6), baseline=league_baseline)
    h_ga_s = shrink_rate(h_ga_raw, h.get("sample_size", 6), baseline=league_baseline)
    a_gf_s = shrink_rate(a_gf_raw, a.get("sample_size", 6), baseline=league_baseline)
    a_ga_s = shrink_rate(a_ga_raw, a.get("sample_size", 6), baseline=league_baseline)

    h_opp_elo = h.get("avg_opp_elo")
    a_opp_elo = a.get("avg_opp_elo")
    h_opp_fac = 10.0 ** ((float(h_opp_elo) - 1750.0) / 1100.0) if h_opp_elo is not None else 1.0
    a_opp_fac = 10.0 ** ((float(a_opp_elo) - 1750.0) / 1100.0) if a_opp_elo is not None else 1.0

    h_att_rel = (h_gf_s * h_opp_fac) / league_baseline
    h_def_rel = (h_ga_s / h_opp_fac) / league_baseline
    a_att_rel = (a_gf_s * a_opp_fac) / league_baseline
    a_def_rel = (a_ga_s / a_opp_fac) / league_baseline

    base_lh = league_baseline * h_att_rel * a_def_rel
    base_ma = league_baseline * a_att_rel * h_def_rel

    elo_diff = float(h["elo"]) - float(a["elo"])
    raw_elo_h = 10.0 ** (elo_diff / 1200.0)
    raw_elo_a = 10.0 ** (-elo_diff / 1200.0)

    lh = base_lh * ((1.0 - elo_weight) + elo_weight * raw_elo_h)
    ma = base_ma * ((1.0 - elo_weight) + elo_weight * raw_elo_a)

    def attribute_attack_factor(team):
        r = team.get("attributes") or {}
        attack = float(r.get("attack", 50))
        midfield = float(r.get("midfield", 50))
        form = float(r.get("form", 50))
        squad = float(r.get("squad_strength", 50))
        return min(
            1.12,
            max(
                0.88,
                1.0
                + (0.40 * (attack - 50) + 0.20 * (midfield - 50) + 0.20 * (form - 50) + 0.20 * (squad - 50))
                / 1000.0,
            ),
        )

    def attribute_defence_factor(team):
        r = team.get("attributes") or {}
        defence = float(r.get("defence", 50))
        goalkeeping = float(r.get("goalkeeping", 50))
        return min(
            1.10,
            max(0.90, 1.0 - (0.65 * (defence - 50) + 0.35 * (goalkeeping - 50)) / 1000.0),
        )

    lh *= attribute_attack_factor(h) * attribute_defence_factor(a)
    ma *= attribute_attack_factor(a) * attribute_defence_factor(h)

    h_tac = h.get("tactics") or {}
    a_tac = a.get("tactics") or {}
    h_style = str(h_tac.get("style", "")).lower()
    a_style = str(a_tac.get("style", "")).lower()
    if "high press" in h_style and any(x in a_style for x in ("counterattack", "direct")):
        lh *= 1.04
        ma *= 1.05
    if "high press" in a_style and any(x in h_style for x in ("counterattack", "direct")):
        ma *= 1.04
        lh *= 1.05
    if str(h_tac.get("set_piece", "")).lower() == "strong":
        lh *= 1.03
    if str(a_tac.get("set_piece", "")).lower() == "strong":
        ma *= 1.03

    ctx = data.get("match_context") or {}
    h_rest = ctx.get("home_rest_days")
    a_rest = ctx.get("away_rest_days")
    if h_rest is not None and int(h_rest) <= 3:
        lh *= 0.96
        ma *= 1.03
    if a_rest is not None and int(a_rest) <= 3:
        ma *= 0.96
        lh *= 1.03
    travel_km = ctx.get("away_travel_km")
    if travel_km is not None and float(travel_km) >= 1500:
        ma *= 0.96

    weather = str(ctx.get("weather", "")).lower()
    if any(w in weather for w in ("rain", "heavy rain", "wind", "snow")):
        lh *= 0.95
        ma *= 0.95

    imp_weights = {"star": 0.065, "starter": 0.035, "rotation": 0.012}
    status_weights = {
        "injured": 1.0,
        "suspended": 1.0,
        "doubtful": 0.45,
        "unknown": 0.0,
        "available": 0.0,
    }

    def calc_absence_effects(absences):
        att_keep, def_keep = 1.0, 1.0
        for ab in absences:
            w = imp_weights.get(str(ab.get("importance", "starter")).lower(), 0.035)
            w *= status_weights.get(str(ab.get("status", "injured")).lower(), 0.0)
            pos = str(ab.get("position", "MID")).upper()
            if pos in ("FWD", "ST", "ATT", "FORWARD", "LW", "RW"):
                att_keep *= 1.0 - w
            elif pos in ("DEF", "GK", "DEFENDER", "GOALKEEPER", "CB", "LB", "RB"):
                def_keep *= 1.0 - w
            else:
                att_keep *= 1.0 - w * 0.5
                def_keep *= 1.0 - w * 0.5
        return 1.0 - att_keep, 1.0 - def_keep

    h_att_pen, h_def_leak = calc_absence_effects(h.get("absences", []))
    a_att_pen, a_def_leak = calc_absence_effects(a.get("absences", []))

    lh = lh * max(0.68, 1.0 - h_att_pen) * min(1.32, 1.0 + a_def_leak)
    ma = ma * max(0.68, 1.0 - a_att_pen) * min(1.32, 1.0 + h_def_leak)

    return round(lh, 3), round(ma, 3)


def compute_score_matrix(lh, ma, rho=-0.13, home_adv=1.08, unc=0.16, n=5000, seed=42):
    rng = np.random.default_rng(int(seed))
    lh = max(0.05, float(lh))
    ma = max(0.05, float(ma))
    rho = max(-0.25, min(0.0, float(rho)))

    lh_s = lh * home_adv * np.exp(rng.normal(-(unc ** 2) / 2.0, unc, int(n)))
    ma_s = ma * np.exp(rng.normal(-(unc ** 2) / 2.0, unc, int(n)))

    pm = lambda lam: np.exp(-lam[:, None] + G * np.log(lam[:, None]) - LG)
    M = pm(lh_s)[:, :, None] * pm(ma_s)[:, None, :]

    rho_eff = np.maximum(rho, -0.95 / np.maximum(1.0, np.maximum(lh_s, ma_s)))
    M[:, 0, 0] *= np.maximum(1e-4, 1.0 - lh_s * ma_s * rho_eff)
    M[:, 0, 1] *= np.maximum(1e-4, 1.0 + lh_s * rho_eff)
    M[:, 1, 0] *= np.maximum(1e-4, 1.0 + ma_s * rho_eff)
    M[:, 1, 1] *= np.maximum(1e-4, 1.0 - rho_eff)

    M /= M.sum(axis=(1, 2), keepdims=True)

    p_home_draws = np.tril(M, -1).sum(axis=(1, 2))
    p_draw_draws = np.trace(M, axis1=1, axis2=2)
    p_away_draws = np.triu(M, 1).sum(axis=(1, 2))
    p_btts_draws = M[:, 1:, 1:].sum(axis=(1, 2))
    T = G[:, None] + G[None, :]
    p_o15_draws = M[:, T >= 2].sum(axis=1)
    p_o25_draws = M[:, T >= 3].sum(axis=1)

    draw_stats = {
        "home_p20": float(np.percentile(p_home_draws, 20)),
        "draw_p20": float(np.percentile(p_draw_draws, 20)),
        "away_p20": float(np.percentile(p_away_draws, 20)),
        "btts_p20": float(np.percentile(p_btts_draws, 20)),
        "o15_p20": float(np.percentile(p_o15_draws, 20)),
        "o25_p20": float(np.percentile(p_o25_draws, 20)),
        "home_std": float(np.std(p_home_draws)),
        "draw_std": float(np.std(p_draw_draws)),
        "away_std": float(np.std(p_away_draws)),
    }
    return M.mean(axis=0), draw_stats


def simulate_v7_2(data, home_adv=1.08, neutral_venue=False, elo_weight=0.35, sims=5000, seed=42, unc=0.16):
    """
    Minute-by-minute simulation, CALIBRATED so its average goals equal the
    model's expected goals. Red cards, chasing, penalties etc. change the
    shape of results, not the average. Includes per-match strength uncertainty.
    """
    h, a = data["home"], data["away"]
    ctx = data.get("match_context") or {}
    eff_adv, _ = effective_home_advantage(data, home_adv, neutral_venue)
    lh_base, ma_base = calculate_expected_goals(data, elo_weight=elo_weight)
    target_h = lh_base * eff_adv
    target_a = ma_base

    S = int(sims)
    imp_txt = str(ctx.get("importance") or "Regular").lower()
    high_stakes = any(k in imp_txt for k in ("derby", "title", "final", "knockout", "must-win"))
    weather_txt = str(ctx.get("weather") or "").lower()
    weather_chaos = 1.14 if any(k in weather_txt for k in ("rain", "heavy rain", "wind", "snow")) else 1.0
    h_rest = int(ctx.get("home_rest_days") or 7)
    a_rest = int(ctx.get("away_rest_days") or 7)

    h_tac, a_tac = (h.get("tactics") or {}), (a.get("tactics") or {})
    h_style, a_style = str(h_tac.get("style") or "").lower(), str(a_tac.get("style") or "").lower()
    h_press, a_press = str(h_tac.get("pressing") or "").lower(), str(a_tac.get("pressing") or "").lower()
    h_bench = 1.03 if len(h.get("squad") or []) >= 15 else 1.0
    a_bench = 1.03 if len(a.get("squad") or []) >= 15 else 1.0

    yellow_pm = ((2.4 if high_stakes else 2.2) * weather_chaos) / 95.0
    red_pm = ((0.09 if high_stakes else 0.07) * weather_chaos) / 95.0
    pen_pm = (0.10 * weather_chaos) / 95.0
    pen_conv = 0.77

    def run(n, k_h, k_a, seed_):
        rng = np.random.default_rng(int(seed_))
        u_h = np.exp(rng.normal(-(unc ** 2) / 2.0, unc, n))
        u_a = np.exp(rng.normal(-(unc ** 2) / 2.0, unc, n))
        hg = np.zeros(n, dtype=int)
        ag = np.zeros(n, dtype=int)
        h_red = np.zeros(n, dtype=bool)
        a_red = np.zeros(n, dtype=bool)
        yellows = np.zeros(n, dtype=int)
        reds = np.zeros(n, dtype=int)
        pens = np.zeros(n, dtype=int)

        for minute in range(1, 96):
            h_fat = 1.20 if (h_rest <= 3 and minute > 40) else 1.0
            a_fat = 1.20 if (a_rest <= 3 and minute > 40) else 1.0
            late = 1.22 if minute > 75 else 1.0

            yellows += (rng.random(n) < yellow_pm * h_fat * late * (1.12 if "high" in h_press else 1.0)).astype(int)
            yellows += (rng.random(n) < yellow_pm * a_fat * late * (1.12 if "high" in a_press else 1.0)).astype(int)

            r_h = (~h_red) & (rng.random(n) < red_pm * h_fat * late)
            r_a = (~a_red) & (rng.random(n) < red_pm * a_fat * late)
            h_red |= r_h
            a_red |= r_a
            reds += r_h.astype(int) + r_a.astype(int)

            h_man = np.where(a_red, 1.24, 1.0) * np.where(h_red, 0.66, 1.0)
            a_man = np.where(h_red, 1.24, 1.0) * np.where(a_red, 0.66, 1.0)

            sub_h = h_bench if minute >= 62 else 1.0
            sub_a = a_bench if minute >= 62 else 1.0

            h_chase = np.where((minute >= 75) & (hg < ag), 1.15, 1.0)
            a_chase = np.where((minute >= 75) & (ag < hg), 1.15, 1.0)
            block_on_a = 0.91 if (minute >= 65 and "low block" in h_style) else 1.0
            block_on_h = 0.91 if (minute >= 65 and "low block" in a_style) else 1.0
            block_a = np.where(hg == ag, block_on_a, 1.0)
            block_h = np.where(hg == ag, block_on_h, 1.0)

            time_m = 1.18 if minute > 88 else (1.06 if minute > 75 else 1.0)

            lam_h = (k_h * target_h / 95.0) * u_h * h_man * sub_h * h_chase * block_h * time_m
            lam_a = (k_a * target_a / 95.0) * u_a * a_man * sub_a * a_chase * block_a * time_m

            pen_h = rng.random(n) < pen_pm
            pen_a = rng.random(n) < pen_pm
            pens += pen_h.astype(int) + pen_a.astype(int)
            hg += (pen_h & (rng.random(n) < pen_conv)).astype(int)
            ag += (pen_a & (rng.random(n) < pen_conv)).astype(int)
            hg += ((~pen_h) & (rng.random(n) < np.clip(lam_h, 0.0, 0.25))).astype(int)
            ag += ((~pen_a) & (rng.random(n) < np.clip(lam_a, 0.0, 0.25))).astype(int)

        return hg, ag, reds, yellows, pens

    k_h = k_a = 1.0
    n_cal = min(S, 4000)
    for _ in range(3):
        hg_c, ag_c, *_ = run(n_cal, k_h, k_a, seed)
        k_h *= target_h / max(float(hg_c.mean()), 1e-6)
        k_a *= target_a / max(float(ag_c.mean()), 1e-6)

    hg, ag, reds, yellows, pens = run(S, k_h, k_a, seed + 1)

    n = len(G)
    counts = np.zeros((n, n), dtype=float)
    np.add.at(counts, (np.minimum(hg, n - 1), np.minimum(ag, n - 1)), 1.0)
    M = counts / float(S)

    diff = np.abs(hg - ag)
    scripts = {
        "Controlled / Narrow Result (1–2 Goal Margin, No Red)": float(np.mean((diff >= 1) & (diff <= 2) & (reds == 0)) * 100.0),
        "Tight / Low-Scoring Draw (0-0 or 1-1)": float(np.mean((hg == ag) & ((hg + ag) <= 2)) * 100.0),
        "Red Card / Penalty Chaos": float(np.mean((reds + pens) > 0) * 100.0),
        "High-Scoring Open Game (4+ Goals)": float(np.mean((hg + ag) >= 4) * 100.0),
    }
    return {
        "matrix_v7": M,
        "avg_yellows": float(np.mean(yellows)),
        "red_card_prob": float(np.mean(reds > 0)),
        "penalty_prob": float(np.mean(pens > 0)),
        "scripts": scripts,
        "sim_mean_home": float(hg.mean()),
        "sim_mean_away": float(ag.mean()),
        "target_home": float(target_h),
        "target_away": float(target_a),
    }


def extract_markets(M, draw_stats=None):
    T = G[:, None] + G[None, :]
    p_home = float(np.tril(M, -1).sum())
    p_draw = float(np.trace(M))
    p_away = float(np.triu(M, 1).sum())

    tot = p_home + p_draw + p_away
    p_home, p_draw, p_away = p_home / tot, p_draw / tot, p_away / tot

    exp_home = float((M.sum(axis=1) * G).sum())
    exp_away = float((M.sum(axis=0) * G).sum())

    scores = []
    for h in range(len(G)):
        for a in range(len(G)):
            scores.append({"Score": f"{h}-{a}", "Probability": float(M[h, a])})
    scores_df = pd.DataFrame(scores).sort_values("Probability", ascending=False).head(10)

    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_1x": p_home + p_draw,
        "p_x2": p_draw + p_away,
        "p_12": p_home + p_away,
        "p_over15": float(M[T >= 2].sum()),
        "p_over25": float(M[T >= 3].sum()),
        "p_over35": float(M[T >= 4].sum()),
        "p_over45": float(M[T >= 5].sum()),
        "p_under25": float(M[T <= 2].sum()),
        "p_btts": float(M[1:, 1:].sum()),
        "exp_home": exp_home,
        "exp_away": exp_away,
        "scores": scores_df,
        "matrix": M,
        "draw_stats": draw_stats or {},
    }


# ---------------- Manual Builder Helpers ----------------
def summarize_recent_match_log(rows, decay=0.88):
    if not rows:
        return None
    weights = np.array([decay ** i for i in range(len(rows))], dtype=float)
    weights /= weights.sum()

    gf_vals = np.array([float(r["gf"]) for r in rows], dtype=float)
    ga_vals = np.array([float(r["ga"]) for r in rows], dtype=float)

    xg_pairs = [(float(r["xg"]), w) for r, w in zip(rows, weights) if r.get("xg") is not None]
    xga_pairs = [(float(r["xga"]), w) for r, w in zip(rows, weights) if r.get("xga") is not None]
    elo_pairs = [(float(r["opponent_elo"]), w) for r, w in zip(rows, weights) if r.get("opponent_elo") is not None]

    avg_xg = sum(v * w for v, w in xg_pairs) / sum(w for _, w in xg_pairs) if xg_pairs else None
    avg_xga = sum(v * w for v, w in xga_pairs) / sum(w for _, w in xga_pairs) if xga_pairs else None
    avg_opp_elo = sum(v * w for v, w in elo_pairs) / sum(w for _, w in elo_pairs) if elo_pairs else None

    return {
        "sample_size": len(rows),
        "gf": round(float(np.sum(gf_vals * weights)), 3),
        "ga": round(float(np.sum(ga_vals * weights)), 3),
        "xg": round(float(avg_xg), 3) if avg_xg is not None else None,
        "xga": round(float(avg_xga), 3) if avg_xga is not None else None,
        "avg_opp_elo": round(float(avg_opp_elo), 1) if avg_opp_elo is not None else None,
    }


def parse_recent_match_rows(raw_text):
    columns = ["date", "opponent", "venue", "gf", "ga", "xg", "xga", "opponent_elo"]
    rows, errors = [], []
    for line_no, raw_line in enumerate((raw_text or "").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        delimiter = "|" if "|" in line else ("\t" if "\t" in line else ",")
        parts = [part.strip() for part in line.split(delimiter)]
        if parts and parts[0].lower() in {"date", "match date"}:
            continue
        if len(parts) < 5:
            errors.append(
                f"Line {line_no}: enter Date | Opponent | Venue | GF | GA (optional: xG | xGA | Opponent Elo)."
            )
            continue
        parts += [""] * (len(columns) - len(parts))
        item = dict(zip(columns, parts[: len(columns)]))
        if not item["opponent"] or not item["venue"] or not item["gf"] or not item["ga"]:
            errors.append(f"Line {line_no}: opponent, venue, GF and GA are required.")
            continue
        if item["venue"].title() not in {"Home", "Away", "Neutral"}:
            errors.append(f"Line {line_no}: venue must be Home, Away or Neutral.")
            continue
        bad = False
        for fld in ("gf", "ga", "xg", "xga", "opponent_elo"):
            raw_value = item[fld]
            if not raw_value:
                item[fld] = None
                continue
            try:
                value = float(raw_value)
                upper = 2600 if fld == "opponent_elo" else 20
                if value < 0 or value > upper or (fld in {"gf", "ga"} and not value.is_integer()):
                    raise ValueError
                item[fld] = int(value) if value.is_integer() else value
            except ValueError:
                errors.append(f"Line {line_no}: {fld.upper()} has an invalid value.")
                bad = True
        item["venue"] = item["venue"].title()
        if not bad:
            rows.append(item)
    return rows, errors


def parse_pasted_rows(raw_text, columns, required_fields, allowed_values=None):
    rows, errors = [], []
    for line_no, raw_line in enumerate((raw_text or "").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        delimiter = "|" if "|" in line else ("\t" if "\t" in line else ",")
        parts = [part.strip() for part in line.split(delimiter)]
        if parts and parts[0].strip().lower() in {"player", "name"}:
            continue
        if len(parts) == 1 and len(columns) > 1:
            errors.append(f"Line {line_no}: use '|' between fields.")
            continue
        parts += [""] * (len(columns) - len(parts))
        item = dict(zip(columns, parts[: len(columns)]))
        if not all(item.get(fld) for fld in required_fields):
            errors.append(
                f"Line {line_no}: missing required field(s): {', '.join(f for f in required_fields if not item.get(f))}."
            )
            continue
        bad = False
        for fld, choices in (allowed_values or {}).items():
            if item.get(fld) and item[fld].upper() not in choices:
                errors.append(f"Line {line_no}: {fld} must be one of {', '.join(choices)}.")
                bad = True
        for fld in ("rating_0_100", "fitness_0_100"):
            if item.get(fld):
                try:
                    value = float(item[fld])
                    if not 0 <= value <= 100:
                        raise ValueError
                    item[fld] = int(value) if value.is_integer() else value
                except ValueError:
                    errors.append(f"Line {line_no}: {fld} must be between 0 and 100.")
                    bad = True
            else:
                item[fld] = None
        if not bad:
            item["position"] = item.get("position", "").upper()
            item["role"] = item.get("role", "").title()
            rows.append(item)
    return rows, errors


def render_team_attribute_ratings(prefix):
    st.markdown("#### Team Attribute Ratings (optional)")
    st.caption("Leave sliders at 50 for neutral/no adjustment. Note: these overlap with Elo/form stats, so use sparingly.")
    labels = ["Attack", "Defence", "Midfield", "Goalkeeping", "Form", "Squad Strength"]
    cols = st.columns(3)
    ratings = {}
    for i, label in enumerate(labels):
        ratings[label.lower().replace(" ", "_")] = cols[i % 3].slider(
            f"{prefix} {label}", 0, 100, 50, 1, key=f"{prefix}_{label}_rating"
        )
    ratings["overall"] = round(sum(ratings.values()) / len(ratings), 1)
    return ratings


def validate_match_payload(data):
    if not isinstance(data, dict):
        return None, ["Payload must be a valid dictionary."]

    errors = []
    for side in ("home", "away"):
        if side not in data or not isinstance(data[side], dict):
            errors.append(f"Missing '{side}' section.")
            continue
        team_obj = data[side]
        if not team_obj.get("name") or not str(team_obj["name"]).strip():
            errors.append(f"Missing '{side}.name'.")
        for num_field in ("gf", "ga", "elo"):
            val = team_obj.get(num_field)
            if (
                val is None
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
            ):
                errors.append(f"Missing or invalid numeric '{side}.{num_field}'.")
            elif num_field == "elo" and not (800 <= val <= 2600):
                errors.append(f"'{side}.elo' ({val}) out of realistic bounds (800–2600).")
            elif num_field in ("gf", "ga") and val < 0:
                errors.append(f"'{side}.{num_field}' cannot be negative.")

        starters = {
            str(p.get("player", "")).strip().lower()
            for p in (team_obj.get("squad") or [])
            if str(p.get("role", "")).strip().lower() == "starter"
        }
        for ab in team_obj.get("absences") or []:
            pname = str(ab.get("player", "")).strip()
            status = str(ab.get("status", "")).strip().lower()
            if pname.lower() in starters and status in {"injured", "suspended"}:
                errors.append(
                    f"Contradiction in '{side}': '{pname}' is listed as a Starter in Squad AND marked '{status}' in Absences."
                )

    if "odds" not in data or not isinstance(data["odds"], dict):
        errors.append("Missing 'odds' section.")
    else:
        for ok in ("home", "draw", "away"):
            val = data["odds"].get(ok)
            if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 1.0:
                errors.append(f"Missing or invalid '{ok}' decimal odds (must be > 1.0).")

    if errors:
        return None, errors
    return data, []


def kelly_stake(p, odds, bankroll, fraction, cap_pct):
    """Fractional Kelly stake using the conservative probability, capped."""
    if odds <= 1.0 or p <= 0:
        return 0.0
    f = (p * odds - 1.0) / (odds - 1.0)
    if f <= 0:
        return 0.0
    return round(min(bankroll * f * fraction, bankroll * cap_pct), 2)


def evaluate_betting_decisions(data, res, draw_stats=None):
    oh, od, oa = data["odds"]["home"], data["odds"]["draw"], data["odds"]["away"]
    raw_h, raw_d, raw_a = 1.0 / oh, 1.0 / od, 1.0 / oa
    overround = raw_h + raw_d + raw_a
    imp_h, imp_d, imp_a = raw_h / overround, raw_d / overround, raw_a / overround

    ds = draw_stats or {}
    p_h_low = ds.get("home_p20", res["p_home"] * 0.94)
    p_d_low = ds.get("draw_p20", res["p_draw"] * 0.94)
    p_a_low = ds.get("away_p20", res["p_away"] * 0.94)

    candidates = [
        {
            "code": "1",
            "label": f"{data['home']['name']} Win (1)",
            "odds": oh,
            "p_mean": res["p_home"],
            "p_low": p_h_low,
            "mkt_p": imp_h,
            "ev_mean": (res["p_home"] * oh - 1.0) * 100.0,
            "ev_conservative": (p_h_low * oh - 1.0) * 100.0,
        },
        {
            "code": "X",
            "label": "Draw (X)",
            "odds": od,
            "p_mean": res["p_draw"],
            "p_low": p_d_low,
            "mkt_p": imp_d,
            "ev_mean": (res["p_draw"] * od - 1.0) * 100.0,
            "ev_conservative": (p_d_low * od - 1.0) * 100.0,
        },
        {
            "code": "2",
            "label": f"{data['away']['name']} Win (2)",
            "odds": oa,
            "p_mean": res["p_away"],
            "p_low": p_a_low,
            "mkt_p": imp_a,
            "ev_mean": (res["p_away"] * oa - 1.0) * 100.0,
            "ev_conservative": (p_a_low * oa - 1.0) * 100.0,
        },
    ]

    most_likely = max(candidates, key=lambda c: c["p_mean"])
    best_value = max(candidates, key=lambda c: c["ev_conservative"])

    low_risk_pool = [
        ("Home or Draw (1X)", res["p_1x"]),
        ("Draw or Away (X2)", res["p_x2"]),
        ("Over 1.5 Goals", res["p_over15"]),
    ]
    lowest_risk_label, lowest_risk_prob = max(low_risk_pool, key=lambda x: x[1])

    warnings = []
    fav = min(candidates, key=lambda c: c["odds"])
    if fav["odds"] <= 1.35 and fav["ev_conservative"] < 0:
        warnings.append(
            f"Overpriced Heavy Favourite: {fav['label']} at {fav['odds']:.2f} "
            f"(no-vig market {fav['mkt_p']:.1%} vs model {fav['p_mean']:.1%}). High accumulator trap risk."
        )

    draw_item = candidates[1]
    if (draw_item["p_mean"] - draw_item["mkt_p"]) >= 0.04:
        warnings.append(
            f"Draw Underestimated by Market: Model {draw_item['p_mean']:.1%} vs Market {draw_item['mkt_p']:.1%} "
            f"(+{(draw_item['p_mean'] - draw_item['mkt_p'])*100:.1f} pp)."
        )

    if data["home"].get("sample_size", 6) < 6 or data["away"].get("sample_size", 6) < 6:
        warnings.append("Small statistical sample (<6 matches) increases probability uncertainty.")
    if data["home"].get("avg_opp_elo") is None or data["away"].get("avg_opp_elo") is None:
        warnings.append("Average Opponent Elo not supplied for one or both teams — schedule strength unadjusted.")

    edge_pp = (best_value["p_mean"] - best_value["mkt_p"]) * 100.0
    if best_value["ev_conservative"] >= 2.0 and edge_pp <= 15.0:
        verdict = f"VALUE LEAN: {best_value['label']} @ {best_value['odds']:.2f} (Conservative EV: {best_value['ev_conservative']:+.1f}%)"
        is_no_bet = False
    elif edge_pp > 15.0:
        verdict = "NO BET — Extreme Model-vs-Market Divergence (>15 pp); verify Elo, lineup & venue inputs first."
        is_no_bet = True
    else:
        verdict = "NO BET — Insufficient positive expected value after accounting for rate uncertainty and bookmaker vig."
        is_no_bet = True

    return {
        "overround_pct": (overround - 1.0) * 100.0,
        "candidates": candidates,
        "most_likely": most_likely,
        "best_value": best_value,
        "lowest_risk": (lowest_risk_label, lowest_risk_prob),
        "verdict": verdict,
        "is_no_bet": is_no_bet,
        "warnings": warnings,
    }


def run_model(payload, neutral_venue, home_adv, rho, elo_weight, unc, simulation_count=5000):
    """Runs the model and stores results in session. Does NOT write to the database."""
    eff_adv, adv_note = effective_home_advantage(payload, home_adv, neutral_venue)
    lh, ma = calculate_expected_goals(payload, elo_weight=elo_weight)
    M_dc, ds = compute_score_matrix(lh, ma, rho=rho, home_adv=eff_adv, unc=unc, n=simulation_count)

    sim_out = simulate_v7_2(
        payload,
        home_adv=home_adv,
        neutral_venue=neutral_venue,
        elo_weight=elo_weight,
        sims=min(10000, max(3000, simulation_count)),
        unc=unc,
    )

    # Blend Dixon-Coles (60%) with calibrated simulation (40%)
    M_blend = 0.60 * M_dc + 0.40 * sim_out["matrix_v7"]
    M_blend /= M_blend.sum()

    # Uncertainty bands: take the spread seen in the DC model and apply it to the blended mean,
    # so the lower bound and the mean come from the same model.
    dc_h = float(np.tril(M_dc, -1).sum())
    dc_d = float(np.trace(M_dc))
    dc_a = float(np.triu(M_dc, 1).sum())
    gaps = {
        "home": max(0.0, dc_h - ds["home_p20"]),
        "draw": max(0.0, dc_d - ds["draw_p20"]),
        "away": max(0.0, dc_a - ds["away_p20"]),
    }

    res = extract_markets(M_blend)
    res["draw_stats"] = {
        "home_p20": max(0.0, res["p_home"] - gaps["home"]),
        "draw_p20": max(0.0, res["p_draw"] - gaps["draw"]),
        "away_p20": max(0.0, res["p_away"] - gaps["away"]),
    }
    res["lh_base"] = lh
    res["ma_base"] = ma
    res["effective_home_adv"] = eff_adv
    res["adv_note"] = adv_note
    res["v7"] = sim_out
    res["meta"] = {
        "model_version": "V7.2 Manual",
        "effective_home_adv": eff_adv,
        "rho": rho,
        "elo_weight": elo_weight,
        "uncertainty": unc,
        "simulation_count": simulation_count,
        "v7_scripts": sim_out["scripts"],
        "avg_yellows": sim_out["avg_yellows"],
        "red_card_prob": sim_out["red_card_prob"],
        "penalty_prob": sim_out["penalty_prob"],
    }

    st.session_state["match_v71"] = payload
    st.session_state["res_v71"] = res
    st.session_state["saved_v71"] = False
    return res


def save_prediction(payload, res, source_mode, neutral_venue):
    with db() as con:
        cur = con.execute(
            """INSERT INTO predictions
            (created_at, source_mode, fixture_id, home, away, neutral_venue,
             p_home, p_draw, p_away, p_over15, p_over25, p_over35, p_over45, p_btts,
             exp_home, exp_away, odd_h, odd_d, odd_a,
             home_attributes_json, away_attributes_json, home_players_json, away_players_json,
             match_context_json, home_form_json, away_form_json, model_meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                source_mode,
                None,
                payload["home"]["name"],
                payload["away"]["name"],
                int(neutral_venue),
                res["p_home"],
                res["p_draw"],
                res["p_away"],
                res["p_over15"],
                res["p_over25"],
                res["p_over35"],
                res["p_over45"],
                res["p_btts"],
                res["exp_home"],
                res["exp_away"],
                payload["odds"]["home"],
                payload["odds"]["draw"],
                payload["odds"]["away"],
                json.dumps(payload["home"].get("attributes", {}), ensure_ascii=False),
                json.dumps(payload["away"].get("attributes", {}), ensure_ascii=False),
                json.dumps(payload["home"].get("squad", []), ensure_ascii=False),
                json.dumps(payload["away"].get("squad", []), ensure_ascii=False),
                json.dumps(payload.get("match_context", {}), ensure_ascii=False),
                json.dumps(
                    {
                        "recent_form": payload["home"].get("recent_form", []),
                        "additional_stats": payload["home"].get("additional_stats", {}),
                        "tactics": payload["home"].get("tactics", {}),
                        "sample_scope": payload["home"].get("sample_scope"),
                        "absences": payload["home"].get("absences", []),
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "recent_form": payload["away"].get("recent_form", []),
                        "additional_stats": payload["away"].get("additional_stats", {}),
                        "tactics": payload["away"].get("tactics", {}),
                        "sample_scope": payload["away"].get("sample_scope"),
                        "absences": payload["away"].get("absences", []),
                    },
                    ensure_ascii=False,
                ),
                json.dumps(res.get("meta", {}), ensure_ascii=False),
            ),
        )
        return cur.lastrowid


def import_history_csv(df):
    """Restore predictions from a downloaded CSV. Skips rows that already exist."""
    with db() as con:
        cols = [r["name"] for r in con.execute("PRAGMA table_info(predictions)").fetchall() if r["name"] != "id"]
        existing = {
            (r["created_at"], r["home"], r["away"])
            for r in con.execute("SELECT created_at, home, away FROM predictions").fetchall()
        }
    use_cols = [c for c in cols if c in df.columns]
    added = 0
    for _, row in df.iterrows():
        key = (str(row.get("created_at")), str(row.get("home")), str(row.get("away")))
        if key in existing:
            continue
        values = [None if pd.isna(row[c]) else row[c] for c in use_cols]
        values = [v.item() if hasattr(v, "item") else v for v in values]
        with db() as con:
            cur = con.execute(
                f"INSERT INTO predictions ({', '.join(use_cols)}) VALUES ({', '.join('?' * len(use_cols))})",
                values,
            )
            new_id = cur.lastrowid
        ah, aa = row.get("actual_home"), row.get("actual_away")
        if pd.notna(ah) and pd.notna(aa):
            settle_market_records(new_id, int(ah), int(aa), str(row.get("settled_at") or ""))
        added += 1
    return added


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.image(DEFAULT_ICON_URL, width=64)
    st.title("Match Lab V7.2")

    st.subheader("Model Calibration")
    neutral_venue = st.checkbox("Neutral Venue (Disable Home Advantage)", value=False)
    home_adv_val = (
        1.00 if neutral_venue else st.slider("Home Advantage Multiplier", 1.00, 1.25, 1.08, 0.01)
    )
    dixon_coles_rho = st.slider("Dixon-Coles Rho (Draw Tuning)", -0.25, 0.00, -0.13, 0.01)
    elo_blend = st.slider("Elo Weight (Prevents Double-Counting)", 0.0, 1.0, 0.35, 0.05)
    uncertainty_val = st.slider("Rate Uncertainty (Sigma)", 0.05, 0.35, 0.16, 0.01)
    simulation_count = st.selectbox(
        "Monte Carlo Integration Draws",
        options=[5000, 10000, 25000, 50000],
        index=1,
        format_func=lambda value: f"{value:,} draws",
    )

    st.subheader("Bankroll & Staking")
    bankroll = st.number_input("Bankroll (₹)", min_value=0, max_value=10000000, value=1000, step=100)
    kelly_frac = st.slider("Kelly fraction", 0.05, 0.50, 0.25, 0.05)
    max_stake_pct = st.slider("Max stake per bet (% of bankroll)", 0.5, 5.0, 2.0, 0.5) / 100.0
    st.caption("Staking uses the conservative (lower-bound) probability. Only stake money you can afford to lose.")

# ---------------- Main UI & Tabs ----------------
st.title("⚽ Football Match Lab V7.2")
st.caption("Manual workflow • Calibrated real-life simulation • EV, Kelly staking & Calibration tracking")

tabs = st.tabs(
    [
        "🛠️ 1. Manual Builder",
        "🎲 2. Prediction & Score Matrix",
        "📊 3. Odds, EV & Staking",
        "🗄️ 4. History & Calibration",
    ]
)

# ---------------- TAB 1: MANUAL BUILDER ----------------
with tabs[0]:
    st.subheader("Manual Match Builder")
    st.caption("Enter team stats, xG/xGA, tactics, rest/weather context, squad/absences, and 1X2 odds directly.")

    team_tabs = st.tabs(["🏠 Home Team", "✈️ Away Team", "⚔️ Match Context", "💰 Odds & Run"])
    team_payload = {}
    team_rating_payload = {}
    team_squad_payload = {}
    team_form_payload = {}
    team_absence_payload = {}

    for side, tab, label in [("home", team_tabs[0], "Home"), ("away", team_tabs[1], "Away")]:
        with tab:
            st.markdown(f"### {label} team profile")

            with st.expander(
                f"{label}: Recent match log (Optional — auto-computes recency-weighted stats)",
                expanded=False,
            ):
                st.caption(
                    "One match per line: Date | Opponent | Venue | GF | GA | xG | xGA | Opponent Elo (newest first)."
                )
                st.code(
                    "Date | Opponent | Venue | GF | GA | xG | xGA | Opponent Elo\n2026-11-22 | Newcastle | Away | 1 | 2 | 0.90 | 1.55 | 1830\n2026-11-07 | Fulham | Home | 3 | 0 | 2.20 | 0.40 | 1640",
                    language="text",
                )
                recent_text = st.text_area(
                    f"{label} recent matches — paste here",
                    placeholder="Paste 5–15 recent matches, newest first...",
                    height=150,
                    key=f"v71_{side}_form_bulk",
                )
                form_rows, form_errors = parse_recent_match_rows(recent_text)
                for error in form_errors:
                    st.warning(error)
                team_form_payload[side] = form_rows
                log_summary = summarize_recent_match_log(form_rows)
                if log_summary:
                    st.success(
                        f"Recency-weighted summary ({log_summary['sample_size']} matches): "
                        f"GF={log_summary['gf']:.2f}, GA={log_summary['ga']:.2f}"
                        + (f", xG={log_summary['xg']:.2f}" if log_summary["xg"] is not None else "")
                        + (f", xGA={log_summary['xga']:.2f}" if log_summary["xga"] is not None else "")
                        + (
                            f", Avg Opp Elo={log_summary['avg_opp_elo']:.0f}"
                            if log_summary["avg_opp_elo"] is not None
                            else ""
                        )
                    )

            use_log_stats = False
            if team_form_payload[side]:
                use_log_stats = st.checkbox(
                    f"Use recency-weighted averages from {label}'s pasted match log",
                    value=True,
                    key=f"v71_{side}_use_log",
                )

            log_sum = summarize_recent_match_log(team_form_payload[side]) if use_log_stats else None

            c1, c2 = st.columns(2)
            with c1:
                name = st.text_input(f"{label} Team Name", key=f"v71_{side}_name")
                gf = st.number_input(
                    f"{label} Avg Goals Scored (GF)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(log_sum["gf"]) if log_sum else None,
                    step=0.05,
                    placeholder="e.g. 1.75",
                    key=f"v71_{side}_gf",
                )
                elo = st.number_input(
                    f"{label} Elo Rating",
                    min_value=800.0,
                    max_value=2600.0,
                    value=None,
                    step=5.0,
                    placeholder="e.g. 1860 (free at clubelo.com)",
                    key=f"v71_{side}_elo",
                )
                sample = st.number_input(
                    f"{label} Matches in Statistical Sample",
                    min_value=1,
                    max_value=50,
                    value=int(log_sum["sample_size"]) if log_sum else 8,
                    key=f"v71_{side}_sample",
                )
            with c2:
                ga = st.number_input(
                    f"{label} Avg Goals Conceded (GA)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(log_sum["ga"]) if log_sum else None,
                    step=0.05,
                    placeholder="e.g. 1.05",
                    key=f"v71_{side}_ga",
                )
                opp_elo = st.number_input(
                    f"{label} Average Opponent Elo (Optional — blank = no schedule adjustment)",
                    min_value=800.0,
                    max_value=2600.0,
                    value=(
                        float(log_sum["avg_opp_elo"])
                        if (log_sum and log_sum["avg_opp_elo"] is not None)
                        else None
                    ),
                    step=10.0,
                    placeholder="Leave blank if unknown",
                    key=f"v71_{side}_opp_elo",
                )
                sample_scope = st.selectbox(
                    f"{label} Statistical Sample Scope",
                    [
                        "All competitions",
                        "League only",
                        "Home matches only",
                        "Away matches only",
                        "Last 5",
                        "Last 10",
                        "Last 15",
                        "Custom sample",
                    ],
                    key=f"v71_{side}_scope",
                )

            with st.expander(f"{label}: Expected Goals (xG/xGA) & Shot Quality (optional)", expanded=True):
                stat_cols = st.columns(4)
                optional_stats = {}
                for i, (key, title, maximum, default_val) in enumerate(
                    [
                        (
                            "xg",
                            "xG / match (ACTIVE)",
                            10.0,
                            float(log_sum["xg"]) if (log_sum and log_sum["xg"] is not None) else None,
                        ),
                        (
                            "xga",
                            "xGA / match (ACTIVE)",
                            10.0,
                            float(log_sum["xga"]) if (log_sum and log_sum["xga"] is not None) else None,
                        ),
                        ("shots", "Shots / match (ACTIVE)", 60.0, None),
                        ("shots_on_target", "Shots on target / match", 30.0, None),
                        ("big_chances", "Big chances / match", 30.0, None),
                        ("big_chances_conceded", "Big chances conceded", 30.0, None),
                        ("possession", "Possession %", 100.0, None),
                        ("clean_sheets_pct", "Clean sheets %", 100.0, None),
                    ]
                ):
                    optional_stats[key] = stat_cols[i % 4].number_input(
                        f"{label} {title}",
                        min_value=0.0,
                        max_value=maximum,
                        value=default_val,
                        step=0.1,
                        key=f"v71_{side}_{key}",
                    )

            with st.expander(f"{label}: Tactics & Formation (ACTIVE matchup & late-game logic)", expanded=False):
                t1, t2, t3 = st.columns(3)
                formation = t1.selectbox(
                    f"{label} Formation",
                    ["Unknown", "4-3-3", "4-2-3-1", "4-4-2", "4-1-4-1", "3-4-2-1", "3-5-2", "3-4-3", "5-3-2", "Other"],
                    key=f"v71_{side}_formation",
                )
                style = t2.selectbox(
                    f"{label} Playing Style",
                    ["Unknown", "Possession", "High press", "Mid block", "Low block", "Counterattack", "Direct", "Balanced"],
                    key=f"v71_{side}_style",
                )
                press = t3.selectbox(
                    f"{label} Pressing",
                    ["Unknown", "Low", "Medium", "High", "Very high"],
                    key=f"v71_{side}_press",
                )
                t4, t5, t6 = st.columns(3)
                line = t4.selectbox(
                    f"{label} Defensive Line", ["Unknown", "Low", "Medium", "High"], key=f"v71_{side}_line"
                )
                set_piece = t5.selectbox(
                    f"{label} Set-piece threat", ["Unknown", "Weak", "Average", "Strong"], key=f"v71_{side}_setpiece"
                )
                transition = t6.selectbox(
                    f"{label} Transition threat", ["Unknown", "Weak", "Average", "Strong"], key=f"v71_{side}_transition"
                )
                tactics = {
                    "formation": formation,
                    "style": style,
                    "pressing": press,
                    "defensive_line": line,
                    "set_piece": set_piece,
                    "transition": transition,
                }

            with st.expander(f"{label}: Starting XI & Bench Depth (ACTIVE 2nd-half sub boost)", expanded=False):
                st.caption("One per line: Player | Position | Role | Rating | Fitness")
                squad_text = st.text_area(
                    f"{label} squad list",
                    placeholder="Player | Position | Role | Rating | Fitness",
                    height=130,
                    key=f"v71_{side}_squad_bulk",
                )
                squad_rows, squad_errors = parse_pasted_rows(
                    squad_text,
                    ["player", "position", "role", "rating_0_100", "fitness_0_100"],
                    ["player", "position", "role"],
                    {
                        "position": ["GK", "CB", "LB", "RB", "DEF", "DM", "CM", "AM", "LM", "RM", "MID", "LW", "RW", "ST", "FWD"],
                        "role": ["STARTER", "SUBSTITUTE", "DOUBTFUL"],
                    },
                )
                for error in squad_errors:
                    st.warning(error)
                team_squad_payload[side] = squad_rows

            with st.expander(f"{label}: Injuries & Suspensions (ACTIVE role-based adjustment)", expanded=False):
                st.caption("One per line: Player | Position | Importance | Status")
                absence_text = st.text_area(
                    f"{label} unavailable players", height=100, key=f"v71_{side}_absences_bulk"
                )
                absence_rows, absence_errors = parse_pasted_rows(
                    absence_text,
                    ["player", "position", "importance", "status"],
                    ["player", "position", "importance", "status"],
                    {
                        "position": ["FWD", "MID", "DEF", "GK"],
                        "importance": ["STAR", "STARTER", "ROTATION"],
                        "status": ["INJURED", "SUSPENDED", "DOUBTFUL", "UNKNOWN", "AVAILABLE"],
                    },
                )
                for error in absence_errors:
                    st.warning(error)
                team_absence_payload[side] = [
                    {**r, "importance": r["importance"].lower(), "status": r["status"].lower()}
                    for r in absence_rows
                ]

            team_rating_payload[side] = render_team_attribute_ratings(f"V71 {label}")
            team_payload[side] = {
                "name": name.strip() if name else None,
                "gf": gf,
                "ga": ga,
                "elo": elo,
                "sample_size": int(sample),
                "avg_opp_elo": float(opp_elo) if opp_elo is not None else None,
                "sample_scope": sample_scope,
                "additional_stats": optional_stats,
                "tactics": tactics,
                "absences": team_absence_payload.get(side, []),
                "squad": team_squad_payload.get(side, []),
            }

    with team_tabs[2]:
        st.markdown("### Real-Life Match Context (ACTIVE)")
        mc1, mc2, mc3 = st.columns(3)
        competition = mc1.text_input("Competition / League", key="v71_competition")
        match_date = mc2.date_input("Match date", value=None, key="v71_match_date")
        importance = mc3.selectbox(
            "Match importance",
            ["Regular", "Derby", "Title race", "Relegation battle", "Cup knockout", "Final", "Must-win"],
        )
        cc1, cc2, cc3 = st.columns(3)
        home_rest = cc1.number_input("Home rest days", min_value=0, max_value=30, value=7)
        away_rest = cc2.number_input("Away rest days", min_value=0, max_value=30, value=7)
        travel_km = cc3.number_input(
            "Away travel distance (km, optional)", min_value=0, max_value=20000, value=None, step=50
        )
        weather = st.selectbox("Weather", ["Clear", "Rain", "Heavy rain", "Windy", "Hot", "Cold", "Snow"])
        venue_note = st.text_input("Venue / pitch notes (optional)")
        match_context = {
            "competition": competition,
            "match_date": str(match_date) if match_date else None,
            "importance": importance,
            "home_rest_days": int(home_rest),
            "away_rest_days": int(away_rest),
            "away_travel_km": travel_km,
            "weather": weather,
            "venue_notes": venue_note,
            "neutral_venue": bool(neutral_venue),
        }

    with team_tabs[3]:
        st.markdown("### Bookmaker 1X2 Decimal Odds")
        oc1, oc2, oc3 = st.columns(3)
        m_odd_h = oc1.number_input(
            "Home Odds (1)", min_value=1.01, max_value=100.0, value=None, step=0.05, placeholder="e.g. 2.10", key="v71_odd_h"
        )
        m_odd_d = oc2.number_input(
            "Draw Odds (X)", min_value=1.01, max_value=100.0, value=None, step=0.05, placeholder="e.g. 3.40", key="v71_odd_d"
        )
        m_odd_a = oc3.number_input(
            "Away Odds (2)", min_value=1.01, max_value=100.0, value=None, step=0.05, placeholder="e.g. 3.50", key="v71_odd_a"
        )

        if st.button("🚀 Validate & Run Simulation", type="primary", use_container_width=True):
            manual_payload = {
                "home": dict(team_payload["home"]),
                "away": dict(team_payload["away"]),
                "odds": {"home": m_odd_h, "draw": m_odd_d, "away": m_odd_a},
                "match_context": match_context,
            }
            for side in ("home", "away"):
                manual_payload[side]["absences"] = team_absence_payload.get(side, [])
                manual_payload[side]["recent_form"] = team_form_payload.get(side, [])
                manual_payload[side]["squad"] = team_squad_payload.get(side, [])
                if team_rating_payload.get(side):
                    manual_payload[side]["attributes"] = team_rating_payload[side]

            valid_obj, errs = validate_match_payload(manual_payload)
            if errs:
                st.error("❌ Validation failed — fix these issues:")
                for e in errs:
                    st.write(f"- {e}")
            else:
                with st.spinner("Running simulation..."):
                    run_model(
                        valid_obj,
                        neutral_venue,
                        home_adv_val,
                        dixon_coles_rho,
                        elo_blend,
                        uncertainty_val,
                        simulation_count=simulation_count,
                    )
                st.success(
                    f"✅ Done: **{valid_obj['home']['name']} vs {valid_obj['away']['name']}**. "
                    "Open Tab 2 & 3. Save it to history from Tab 2 if you want to track it."
                )

# ---------------- TAB 2: PREDICTION ----------------
with tabs[1]:
    st.subheader("Dixon-Coles + Calibrated Minute-by-Minute Simulation")
    data = st.session_state.get("match_v71")
    res = st.session_state.get("res_v71")

    if not data or not res:
        st.info("Validate and run a match in Tab 1 first.")
    else:
        h_name, a_name = data["home"]["name"], data["away"]["name"]

        b1, b2 = st.columns(2)
        if b1.button("🔄 Recalculate with Current Sidebar Settings"):
            with st.spinner("Recalculating..."):
                res = run_model(
                    data,
                    neutral_venue,
                    home_adv_val,
                    dixon_coles_rho,
                    elo_blend,
                    uncertainty_val,
                    simulation_count=simulation_count,
                )
        saved = st.session_state.get("saved_v71", False)
        if b2.button("💾 Save prediction to history", disabled=saved):
            new_id = save_prediction(data, res, "Manual V7.2", neutral_venue)
            st.session_state["saved_v71"] = True
            st.success(f"Saved as #{new_id}.")
            saved = True
        if saved:
            st.caption("✅ This prediction is saved (recalculating creates a new unsaved version).")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{h_name} Elo", f"{data['home']['elo']}")
        c2.metric(f"{a_name} Elo", f"{data['away']['elo']}")
        c3.metric("Effective Venue Factor", f"{res.get('effective_home_adv', home_adv_val):.2f}x")
        c4.metric(
            "Absences Logged",
            f"{len(data['home'].get('absences', []))} H / {len(data['away'].get('absences', []))} A",
        )
        if res.get("adv_note"):
            st.caption(f"Venue adjustment: {res['adv_note']}")

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric(f"🏠 {h_name} Win (1)", f"{res['p_home']:.1%}")
        m2.metric("🤝 Draw (X)", f"{res['p_draw']:.1%}")
        m3.metric(f"✈️ {a_name} Win (2)", f"{res['p_away']:.1%}")

        dc1, dc2, dc3 = st.columns(3)
        dc1.metric("Double Chance 1X", f"{res['p_1x']:.1%}")
        dc2.metric("Double Chance X2", f"{res['p_x2']:.1%}")
        dc3.metric("Double Chance 12", f"{res['p_12']:.1%}")

        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Over 1.5", f"{res['p_over15']:.1%}")
        g2.metric("Over 2.5", f"{res['p_over25']:.1%}")
        g3.metric("Over 3.5", f"{res['p_over35']:.1%}")
        g4.metric("Over 4.5", f"{res['p_over45']:.1%}")
        g5.metric("BTTS Yes", f"{res['p_btts']:.1%}")

        st.markdown(
            f"**Blended Expected Goals:** {h_name} **{res['exp_home']:.2f}** — **{res['exp_away']:.2f}** {a_name}"
        )
        st.caption(f"0–0 Goalless Draw Probability: **{float(res['matrix'][0, 0]):.1%}**")

        v7 = res.get("v7")
        if v7:
            st.divider()
            st.markdown("### Real-Life Match Dynamics & Scripts")
            k1, k2, k3 = st.columns(3)
            k1.metric("Avg Yellow Cards", f"{v7['avg_yellows']:.2f}")
            k2.metric("Any Red Card Prob", f"{v7['red_card_prob']:.1%}")
            k3.metric("Any Penalty Prob", f"{v7['penalty_prob']:.1%}")
            st.caption(
                f"Calibration check — sim mean goals {v7['sim_mean_home']:.2f}–{v7['sim_mean_away']:.2f} "
                f"vs target {v7['target_home']:.2f}–{v7['target_away']:.2f} (should be nearly equal)."
            )

            script_df = pd.DataFrame(
                [{"Real-Life Match Script": k, "Probability": f"{v:.1f}%"} for k, v in v7["scripts"].items()]
            )
            st.dataframe(script_df, hide_index=True, use_container_width=True)

        st.markdown("### Most Likely Exact Scorelines")
        st.dataframe(
            res["scores"].style.format({"Probability": "{:.2%}"}),
            hide_index=True,
            use_container_width=True,
        )

# ---------------- TAB 3: ODDS, EV & STAKING ----------------
with tabs[2]:
    st.subheader("Market Implied Probability, Uncertainty-Adjusted EV & Staking")
    data = st.session_state.get("match_v71")
    res = st.session_state.get("res_v71")

    if not data or not res:
        st.info("Run a prediction first to compare against bookmaker odds.")
    else:
        decision = evaluate_betting_decisions(data, res, res.get("draw_stats"))
        st.write(f"**Bookmaker Margin (Overround):** `{decision['overround_pct']:.2f}%`")

        d1, d2, d3 = st.columns(3)
        d1.metric(
            "Most Likely Outcome",
            decision["most_likely"]["label"],
            f"{decision['most_likely']['p_mean']:.1%} prob",
        )
        d2.metric(
            "Best Value Outcome",
            decision["best_value"]["label"],
            f"{decision['best_value']['ev_conservative']:+.1f}% conservative EV",
        )
        d3.metric("Lowest-Risk Market", decision["lowest_risk"][0], f"{decision['lowest_risk'][1]:.1%} prob")

        if decision["is_no_bet"]:
            st.warning(f"🛑 **Decision Assistant Verdict:** {decision['verdict']}")
        else:
            st.success(f"✅ **Decision Assistant Verdict:** {decision['verdict']}")
            bv = decision["best_value"]
            stake = kelly_stake(bv["p_low"], bv["odds"], float(bankroll), kelly_frac, max_stake_pct)
            st.info(
                f"💰 Suggested stake (fractional Kelly, capped): **₹{stake:,.0f}** "
                f"({stake / bankroll:.1%} of bankroll)" if bankroll else "Set a bankroll in the sidebar."
            )
            st.caption(
                "Reminder: this model is unproven until it beats the no-vig bookmaker over a few hundred "
                "paper-traded matches. Treat suggestions as analysis, not a guarantee."
            )

        for w in decision["warnings"]:
            st.info(f"⚠️ {w}")

        rows_out = []
        for c in decision["candidates"]:
            diff_pts = (c["p_mean"] - c["mkt_p"]) * 100.0
            rows_out.append(
                {
                    "Outcome": c["label"],
                    "Decimal Odds": f"{c['odds']:.2f}",
                    "Model Prob (Mean)": f"{c['p_mean']:.1%}",
                    "Lower-Bound (P20)": f"{c['p_low']:.1%}",
                    "No-Vig Market": f"{c['mkt_p']:.1%}",
                    "Edge (Diff)": f"{diff_pts:+.1f} pp",
                    "Mean EV": f"{c['ev_mean']:+.1f}%",
                    "Conservative EV": f"{c['ev_conservative']:+.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows_out), hide_index=True, use_container_width=True)

        st.divider()
        st.markdown("### Goal Markets (optional odds)")
        st.caption("Enter bookmaker odds to see EV for goal markets. Mean EV only (no uncertainty band).")
        gm1, gm2, gm3 = st.columns(3)
        o_o15 = gm1.number_input("Over 1.5 odds", min_value=1.01, max_value=50.0, value=None, step=0.05, key="odd_o15")
        o_o25 = gm2.number_input("Over 2.5 odds", min_value=1.01, max_value=50.0, value=None, step=0.05, key="odd_o25")
        o_btts = gm3.number_input("BTTS Yes odds", min_value=1.01, max_value=50.0, value=None, step=0.05, key="odd_btts")
        goal_rows = []
        for lbl, p, o in [
            ("Over 1.5", res["p_over15"], o_o15),
            ("Over 2.5", res["p_over25"], o_o25),
            ("BTTS Yes", res["p_btts"], o_btts),
        ]:
            if o:
                goal_rows.append(
                    {
                        "Market": lbl,
                        "Model Prob": f"{p:.1%}",
                        "Bookmaker Implied": f"{1 / o:.1%}",
                        "Fair Odds": f"{1 / p:.2f}" if p > 0 else "-",
                        "EV": f"{(p * o - 1) * 100:+.1f}%",
                    }
                )
        if goal_rows:
            st.dataframe(pd.DataFrame(goal_rows), hide_index=True, use_container_width=True)

        st.divider()
        st.markdown("### Accumulator Leg Risk Check (Optional)")
        ac1, ac2, ac3 = st.columns(3)
        other_legs_prob = ac1.slider("Other Legs Combined Win Prob %", 10, 95, 65, 1) / 100.0
        other_legs_odds = ac2.number_input("Other Legs Combined Odds", min_value=1.01, max_value=100.0, value=1.80, step=0.05)
        stake_inr = ac3.number_input("Stake (₹)", min_value=10, max_value=100000, value=100, step=10)

        leg_choice = st.selectbox("Pick This Match's Leg", [c["label"] for c in decision["candidates"]])
        chosen = next(c for c in decision["candidates"] if c["label"] == leg_choice)
        acca_prob = chosen["p_mean"] * other_legs_prob
        acca_odds = chosen["odds"] * other_legs_odds
        acca_payout = stake_inr * acca_odds
        acca_ev = (acca_prob * acca_odds - 1.0) * 100.0

        p1, p2, p3 = st.columns(3)
        p1.metric("Combined Acca Win Prob", f"{acca_prob:.1%}")
        p2.metric("Combined Odds & Payout", f"{acca_odds:.2f}x (₹{acca_payout:,.0f})")
        p3.metric("Combined Acca EV", f"{acca_ev:+.1f}%")
        st.caption(
            f"Assumes legs are independent. This match's bookmaker margin of {decision['overround_pct']:.1f}% "
            "stacks with the margin on every other leg, so accumulators are usually negative EV."
        )

# ---------------- TAB 4: HISTORY & CALIBRATION ----------------
with tabs[3]:
    st.subheader("🗄️ Prediction Log, Calibration Curves & Model Benchmarks")

    with st.expander("📥 Backup / Restore history (Streamlit Cloud wipes the disk on restart)", expanded=False):
        with db() as con:
            all_rows = con.execute("SELECT * FROM predictions ORDER BY id").fetchall()
        if all_rows:
            backup_df = pd.DataFrame([dict(r) for r in all_rows])
            st.download_button(
                "⬇️ Download history (CSV)",
                backup_df.to_csv(index=False).encode("utf-8"),
                file_name=f"match_lab_history_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )
        up = st.file_uploader("Restore from a downloaded CSV", type="csv")
        if up is not None and st.button("Import CSV"):
            try:
                added = import_history_csv(pd.read_csv(up))
                st.success(f"Imported {added} new prediction(s).")
                st.rerun()
            except Exception as ex:
                st.error(f"Import failed: {ex}")

    with db() as con:
        rows = con.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()

    if not rows:
        st.info("No predictions saved yet. Save one from Tab 2.")
    else:
        df_hist = pd.DataFrame([dict(r) for r in rows])
        st.dataframe(
            df_hist[
                [
                    "id", "created_at", "source_mode", "home", "away",
                    "p_home", "p_draw", "p_away", "odd_h", "odd_d", "odd_a",
                    "actual_home", "actual_away",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )

        st.divider()
        st.markdown("### Settle Completed Match Result")
        unsettled = [r for r in rows if r["actual_home"] is None]
        if unsettled:
            opts = {
                f"#{r['id']} | {r['home']} vs {r['away']} ({r['created_at']})": r["id"] for r in unsettled
            }
            choice = st.selectbox("Select Match to Settle", list(opts.keys()))
            sc1, sc2 = st.columns(2)
            fin_h = sc1.number_input("Final Home Goals", min_value=0, max_value=25, value=0)
            fin_a = sc2.number_input("Final Away Goals", min_value=0, max_value=25, value=0)

            if st.button("💾 Save Final Score & Update Accuracy"):
                settled_time = datetime.now().strftime("%Y-%m-%d %H:%M")
                with db() as con:
                    con.execute(
                        "UPDATE predictions SET actual_home = ?, actual_away = ?, settled_at = ? WHERE id = ?",
                        (int(fin_h), int(fin_a), settled_time, opts[choice]),
                    )
                settle_market_records(opts[choice], int(fin_h), int(fin_a), settled_time)
                st.success("Result and goal markets settled!")
                st.rerun()

        settled = [r for r in rows if r["actual_home"] is not None]
        if settled:
            st.divider()
            st.markdown("### 1X2 Model vs. No-Vig Bookmaker & Uncorrelated Poisson Benchmarks")

            mod_brier, mkt_brier, pois_brier = [], [], []
            mod_ll, mkt_ll, pois_ll = [], [], []
            calib_records = []
            profit_units, bets_placed = 0.0, 0

            for r in settled:
                if r["actual_home"] > r["actual_away"]:
                    y = np.array([1.0, 0.0, 0.0])
                    outcome_idx = 0
                elif r["actual_home"] == r["actual_away"]:
                    y = np.array([0.0, 1.0, 0.0])
                    outcome_idx = 1
                else:
                    y = np.array([0.0, 0.0, 1.0])
                    outcome_idx = 2

                p_mod = np.clip(np.array([r["p_home"], r["p_draw"], r["p_away"]], dtype=float), 1e-6, 1.0)
                p_mod /= p_mod.sum()
                mod_brier.append(float(np.mean((p_mod - y) ** 2)))
                mod_ll.append(float(-math.log(p_mod[outcome_idx])))

                if r["exp_home"] is not None and r["exp_away"] is not None:
                    M_pois, _ = compute_score_matrix(
                        r["exp_home"], r["exp_away"], rho=0.0, home_adv=1.0, unc=0.15, n=1000
                    )
                    p_pois = np.clip(
                        np.array([np.tril(M_pois, -1).sum(), np.trace(M_pois), np.triu(M_pois, 1).sum()]),
                        1e-6,
                        1.0,
                    )
                    p_pois /= p_pois.sum()
                    pois_brier.append(float(np.mean((p_pois - y) ** 2)))
                    pois_ll.append(float(-math.log(p_pois[outcome_idx])))

                if r["odd_h"] and r["odd_d"] and r["odd_a"] and r["odd_h"] > 1 and r["odd_d"] > 1 and r["odd_a"] > 1:
                    odds_arr = np.array([r["odd_h"], r["odd_d"], r["odd_a"]], dtype=float)
                    raw = 1.0 / odds_arr
                    p_mkt = np.clip(raw / raw.sum(), 1e-6, 1.0)
                    mkt_brier.append(float(np.mean((p_mkt - y) ** 2)))
                    mkt_ll.append(float(-math.log(p_mkt[outcome_idx])))

                    # Paper-trading P&L: flat 1 unit on the highest conservative-EV outcome (EV >= 3%)
                    ev = p_mod * odds_arr - 1.0
                    best = int(np.argmax(ev))
                    if ev[best] >= 0.03 and (p_mod[best] - p_mkt[best]) <= 0.15:
                        bets_placed += 1
                        profit_units += (odds_arr[best] - 1.0) if best == outcome_idx else -1.0

                for idx, m_label in enumerate(["Home (1)", "Draw (X)", "Away (2)"]):
                    calib_records.append(
                        {"Outcome Type": m_label, "Predicted Prob": float(p_mod[idx]), "Actual Hit": int(y[idx])}
                    )

            bench_rows = [
                {
                    "Model": "V7.2 Manual Real-Life + Dixon-Coles",
                    "Matches": len(mod_brier),
                    "1X2 Brier (Lower=Better)": f"{np.mean(mod_brier):.4f}",
                    "1X2 Log Loss (Lower=Better)": f"{np.mean(mod_ll):.4f}",
                }
            ]
            if pois_brier:
                bench_rows.append(
                    {
                        "Model": "Uncorrelated Poisson Baseline (rho=0)",
                        "Matches": len(pois_brier),
                        "1X2 Brier (Lower=Better)": f"{np.mean(pois_brier):.4f}",
                        "1X2 Log Loss (Lower=Better)": f"{np.mean(pois_ll):.4f}",
                    }
                )
            if mkt_brier:
                bench_rows.append(
                    {
                        "Model": "No-Vig Bookmaker Baseline",
                        "Matches": len(mkt_brier),
                        "1X2 Brier (Lower=Better)": f"{np.mean(mkt_brier):.4f}",
                        "1X2 Log Loss (Lower=Better)": f"{np.mean(mkt_ll):.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(bench_rows), hide_index=True, use_container_width=True)

            if mkt_ll and len(mod_ll) >= 30:
                if np.mean(mod_ll) < np.mean(mkt_ll):
                    st.success("Model log loss is below the bookmaker's so far. Keep collecting data (300+ matches).")
                else:
                    st.warning("Bookmaker is currently more accurate than your model. Do not stake real money yet.")
            elif mkt_ll:
                st.caption("Need ~30+ settled matches before the comparison means anything, and 300+ to trust it.")

            if bets_placed:
                st.markdown("#### Paper-trading result (flat 1 unit, EV ≥ 3%)")
                pt1, pt2, pt3 = st.columns(3)
                pt1.metric("Bets", bets_placed)
                pt2.metric("Profit (units)", f"{profit_units:+.2f}")
                pt3.metric("ROI", f"{profit_units / bets_placed:+.1%}")
                st.caption("Small samples are mostly luck. Judge only after 300+ bets.")

            st.markdown("#### 1X2 Probability Calibration & Expected Calibration Error (ECE)")
            cal_df = pd.DataFrame(calib_records)
            cal_df["Band"] = pd.cut(
                cal_df["Predicted Prob"],
                bins=[0.0, 0.20, 0.35, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0001],
                labels=["0–20%", "20–35%", "35–50%", "50–60%", "60–70%", "70–80%", "80–90%", "90–100%"],
                include_lowest=True,
            )
            ece = 0.0
            total_preds = len(cal_df)
            cal_table = []
            for band, grp in cal_df.groupby("Band", observed=False):
                if len(grp) == 0:
                    continue
                mean_p = float(grp["Predicted Prob"].mean())
                actual_f = float(grp["Actual Hit"].mean())
                ece += (len(grp) / total_preds) * abs(actual_f - mean_p)
                cal_table.append(
                    {
                        "Probability Band": str(band),
                        "Predictions": len(grp),
                        "Mean Predicted Prob": f"{mean_p:.1%}",
                        "Actual Frequency": f"{actual_f:.1%}",
                        "Calibration Gap": f"{(actual_f - mean_p)*100:+.1f} pp",
                    }
                )
            st.metric("1X2 Expected Calibration Error (ECE — Lower = Better)", f"{ece:.4f}")
            if cal_table:
                st.dataframe(pd.DataFrame(cal_table), hide_index=True, use_container_width=True)
                chart_df = (
                    pd.DataFrame(cal_table)
                    .set_index("Probability Band")[["Mean Predicted Prob", "Actual Frequency"]]
                    .replace("%", "", regex=True)
                    .astype(float)
                )
                st.line_chart(chart_df)

        st.divider()
        st.markdown("### Individual Goal Market Performance (Over 1.5, Over 2.5, BTTS)")
        with db() as con:
            market_rows = con.execute(
                "SELECT * FROM market_settlements ORDER BY prediction_id DESC, market"
            ).fetchall()
        if market_rows:
            market_df = pd.DataFrame([dict(r) for r in market_rows])
            summary_rows = []
            for market_name in ["Over 1.5", "Over 2.5", "BTTS"]:
                part = market_df[market_df["market"] == market_name].copy()
                if part.empty:
                    continue
                wins = int((part["result"] == "WIN").sum())
                losses = int((part["result"] == "LOSS").sum())
                brier = float(np.mean((part["predicted_yes_probability"] - part["actual_yes"]) ** 2))
                p_clip = np.clip(part["predicted_yes_probability"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
                y_arr = part["actual_yes"].to_numpy(dtype=float)
                logloss = float(-np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)))
                summary_rows.append(
                    {
                        "Market": market_name,
                        "Settled": len(part),
                        "Wins": wins,
                        "Losses": losses,
                        "Selection Win Rate": f"{wins / len(part):.1%}",
                        "Binary Brier": f"{brier:.4f}",
                        "Binary Log Loss": f"{logloss:.4f}",
                    }
                )
            if summary_rows:
                st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
