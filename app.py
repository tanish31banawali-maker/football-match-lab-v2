"""
Drop-in replacement for simulate_v7_1_vectorized() in your Streamlit app.

What changed vs V7.1
1. CALIBRATED: the sim is rescaled so its average goals equal your model's
   expected goals (lh_base * home_adv, ma_base). Red cards, late chasing,
   penalties etc. now change the SHAPE of results, not the average.
   (Before, stacked multipliers inflated total goals.)
2. UNCERTAINTY: each simulated match gets its own random strength factor,
   so scoreline tails are no longer too narrow.
3. REALISTIC CARDS: ~2.2 yellows and ~0.07 reds per team per match
   (V7.1 had roughly double the real red-card rate).

How to use: paste this function into your app (it needs numpy as np,
G, calculate_expected_goals and effective_home_advantage which already
exist in your file), delete the old simulate_v7_1_vectorized, and keep
the call in execute_and_save_model unchanged. Pass unc=uncertainty
if you want it linked to the sidebar sigma.
"""
import numpy as np


def simulate_v7_1_vectorized(
    data, home_adv=1.08, neutral_venue=False, elo_weight=0.35,
    sims=5000, seed=42, unc=0.16,
):
    h, a = data["home"], data["away"]
    ctx = data.get("match_context") or {}
    eff_adv, _ = effective_home_advantage(data, home_adv, neutral_venue)
    lh_base, ma_base = calculate_expected_goals(data, elo_weight=elo_weight)

    # Targets the simulation must reproduce on average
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

    # Realistic card / penalty rates (per team, per match)
    yellow_pm = ((2.4 if high_stakes else 2.2) * weather_chaos) / 95.0
    red_pm = ((0.09 if high_stakes else 0.07) * weather_chaos) / 95.0
    pen_pm = (0.10 * weather_chaos) / 95.0  # ~0.10 penalties per team per match
    pen_conv = 0.77

    def run(n, k_h, k_a, seed_):
        rng = np.random.default_rng(int(seed_))
        # Per-match strength uncertainty (mean-1 lognormal)
        u_h = np.exp(rng.normal(-(unc ** 2) / 2.0, unc, n))
        u_a = np.exp(rng.normal(-(unc ** 2) / 2.0, unc, n))

        hg = np.zeros(n, dtype=int); ag = np.zeros(n, dtype=int)
        h_red = np.zeros(n, dtype=bool); a_red = np.zeros(n, dtype=bool)
        yellows = np.zeros(n, dtype=int); reds = np.zeros(n, dtype=int)
        pens = np.zeros(n, dtype=int)

        for minute in range(1, 96):
            h_fat = 1.20 if (h_rest <= 3 and minute > 40) else 1.0
            a_fat = 1.20 if (a_rest <= 3 and minute > 40) else 1.0
            late = 1.22 if minute > 75 else 1.0

            yellows += (rng.random(n) < yellow_pm * h_fat * late * (1.12 if "high" in h_press else 1.0)).astype(int)
            yellows += (rng.random(n) < yellow_pm * a_fat * late * (1.12 if "high" in a_press else 1.0)).astype(int)

            r_h = (~h_red) & (rng.random(n) < red_pm * h_fat * late)
            r_a = (~a_red) & (rng.random(n) < red_pm * a_fat * late)
            h_red |= r_h; a_red |= r_a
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

    # ---- Calibration: rescale open-play rates so mean goals match targets ----
    k_h = k_a = 1.0
    n_cal = min(S, 4000)
    for _ in range(3):
        hg_c, ag_c, *_ = run(n_cal, k_h, k_a, seed)
        k_h *= target_h / max(float(hg_c.mean()), 1e-6)
        k_a *= target_a / max(float(ag_c.mean()), 1e-6)

    hg, ag, reds, yellows, pens = run(S, k_h, k_a, seed + 1)

    n = len(G)
    score_counts = np.zeros((n, n), dtype=float)
    np.add.at(score_counts, (np.minimum(hg, n - 1), np.minimum(ag, n - 1)), 1.0)
    M = score_counts / float(S)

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
        # Diagnostics: sim mean goals should be ~equal to targets
        "sim_mean_home": float(hg.mean()),
        "sim_mean_away": float(ag.mean()),
        "target_home": float(target_h),
        "target_away": float(target_a),
    }
