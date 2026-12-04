"""
Football Match Lab V6.2 — BTTS Value & Decision Engine
------------------------------------------------------
Standalone module. It does NOT claim to integrate automatically with an
existing Streamlit app. Import these functions into the app and pass the
model's expected-goals outputs and bookmaker odds.

Core design:
- Simulates scorelines from a Dixon-Coles-adjusted Poisson score matrix.
- Optionally adds modest expected-goals uncertainty.
- Reports BTTS Yes/No, 1X2, totals and common scorelines.
- Compares model probabilities with bookmaker prices.
- Uses historical home/away BTTS rates as context, not as a substitute
  for the score model.
- Records bets/results in CSV and calculates basic performance metrics.

No betting system can guarantee profit. Validate probabilities out of
sample before relying on them.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np


def _dc_tau(home_goals: int, away_goals: int,
            home_xg: float, away_xg: float, rho: float) -> float:
    """Dixon-Coles low-score adjustment factor."""
    if home_goals == 0 and away_goals == 0:
        return 1.0 - (home_xg * away_xg * rho)
    if home_goals == 0 and away_goals == 1:
        return 1.0 + (home_xg * rho)
    if home_goals == 1 and away_goals == 0:
        return 1.0 + (away_xg * rho)
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def _score_matrix(home_xg: float, away_xg: float,
                  rho: float = -0.13, max_goals: int = 10) -> np.ndarray:
    """Build a normalized joint score probability matrix."""
    if home_xg <= 0 or away_xg <= 0:
        raise ValueError("Both expected-goals values must be greater than zero.")
    if not (-0.5 <= rho <= 0.5):
        raise ValueError("rho must be between -0.5 and 0.5.")

    goals = np.arange(max_goals + 1)
    home_p = np.exp(-home_xg) * np.power(home_xg, goals) / np.array(
        [math.factorial(int(g)) for g in goals], dtype=float
    )
    away_p = np.exp(-away_xg) * np.power(away_xg, goals) / np.array(
        [math.factorial(int(g)) for g in goals], dtype=float
    )
    matrix = np.outer(home_p, away_p)

    # Apply Dixon-Coles correction to the four low-score cells.
    for h in range(2):
        for a in range(2):
            matrix[h, a] *= _dc_tau(h, a, home_xg, away_xg, rho)

    matrix = np.clip(matrix, 0.0, None)
    total = matrix.sum()
    if total <= 0:
        raise RuntimeError("Score probability matrix could not be normalized.")
    return matrix / total


def simulate_match(
    home_xg: float,
    away_xg: float,
    simulations: int = 50_000,
    rho: float = -0.13,
    xg_uncertainty: float = 0.0,
    random_seed: Optional[int] = 42,
    max_goals: int = 10,
) -> dict:
    """
    Monte Carlo simulation using a Dixon-Coles-adjusted score matrix.

    xg_uncertainty is the standard deviation of a lognormal multiplier.
    Use 0.0 to disable uncertainty. It is a modelling assumption, not
    a measured fact. Avoid large values unless calibrated historically.
    """
    if simulations < 1:
        raise ValueError("simulations must be at least 1.")
    if xg_uncertainty < 0:
        raise ValueError("xg_uncertainty cannot be negative.")

    rng = np.random.default_rng(random_seed)

    if xg_uncertainty > 0:
        # Mean-one lognormal multipliers preserve the average xG.
        sigma = float(xg_uncertainty)
        mu = -0.5 * sigma * sigma
        home_rates = home_xg * rng.lognormal(mu, sigma, simulations)
        away_rates = away_xg * rng.lognormal(mu, sigma, simulations)

        # Draw scorelines per simulation from the corresponding DC matrix.
        # This loop is slower but permits match-level rate uncertainty.
        home_goals = np.empty(simulations, dtype=int)
        away_goals = np.empty(simulations, dtype=int)
        for i, (lh, la) in enumerate(zip(home_rates, away_rates)):
            matrix = _score_matrix(float(lh), float(la), rho, max_goals)
            idx = rng.choice(matrix.size, p=matrix.ravel())
            home_goals[i], away_goals[i] = np.unravel_index(idx, matrix.shape)
    else:
        matrix = _score_matrix(home_xg, away_xg, rho, max_goals)
        sampled = rng.choice(matrix.size, size=simulations, p=matrix.ravel())
        home_goals, away_goals = np.unravel_index(sampled, matrix.shape)

    total_goals = home_goals + away_goals
    btts_yes = (home_goals > 0) & (away_goals > 0)
    home_win = home_goals > away_goals
    draw = home_goals == away_goals
    away_win = home_goals < away_goals

    score_counts = Counter(zip(home_goals.tolist(), away_goals.tolist()))

    def pct(mask) -> float:
        return round(float(np.mean(mask) * 100), 2)

    return {
        "simulations": simulations,
        "home_xg": round(float(home_xg), 3),
        "away_xg": round(float(away_xg), 3),
        "rho": rho,
        "xg_uncertainty": xg_uncertainty,
        "home_win_pct": pct(home_win),
        "draw_pct": pct(draw),
        "away_win_pct": pct(away_win),
        "home_or_draw_pct": pct(home_win | draw),
        "away_or_draw_pct": pct(away_win | draw),
        "btts_yes_pct": pct(btts_yes),
        "btts_no_pct": pct(~btts_yes),
        "over_1_5_pct": pct(total_goals >= 2),
        "over_2_5_pct": pct(total_goals >= 3),
        "over_3_5_pct": pct(total_goals >= 4),
        "top_scorelines": [
            {
                "score": f"{h}-{a}",
                "probability_pct": round(n / simulations * 100, 2),
            }
            for (h, a), n in score_counts.most_common(10)
        ],
    }


def historical_btts_context(
    home_team_home_btts: Optional[float],
    away_team_away_btts: Optional[float],
    home_sample: Optional[int] = None,
    away_sample: Optional[int] = None,
    league_btts_rate: Optional[float] = None,
) -> dict:
    """
    Summarize venue-specific historical BTTS rates.
    Rates must be entered as percentages, e.g. 57 for 57%.
    This is contextual evidence only; it is not added to the Monte Carlo
    probability, which would risk double-counting the same scoring data.
    """
    values = [v for v in (home_team_home_btts, away_team_away_btts)
              if v is not None]
    for value in values:
        if not 0 <= value <= 100:
            raise ValueError("Historical BTTS rates must be percentages 0–100.")

    result = {
        "home_team_home_btts_pct": home_team_home_btts,
        "away_team_away_btts_pct": away_team_away_btts,
        "home_sample": home_sample,
        "away_sample": away_sample,
        "simple_venue_average_pct": (
            round(sum(values) / len(values), 2) if values else None
        ),
        "league_btts_rate_pct": league_btts_rate,
        "warning": (
            "Historical rates are descriptive, small samples are noisy, "
            "and this context is not blended into the simulated probability."
        ),
    }
    return result


def assess_market(
    model_probability_pct: float,
    decimal_odds: Optional[float],
    min_edge_pct_points: float = 3.0,
    min_ev_pct: float = 2.0,
) -> dict:
    """
    Compare a model probability with one decimal-odds quote.
    The edge is model probability minus raw implied probability.
    EV is per unit stake: p * odds - 1.
    """
    if not 0 <= model_probability_pct <= 100:
        raise ValueError("Model probability must be between 0 and 100.")
    if decimal_odds is None:
        return {
            "model_probability_pct": model_probability_pct,
            "decimal_odds": None,
            "fair_odds": (
                round(100 / model_probability_pct, 3)
                if model_probability_pct > 0 else None
            ),
            "implied_probability_pct": None,
            "edge_percentage_points": None,
            "expected_value_pct": None,
            "decision": "WATCH — enter bookmaker odds",
        }
    if decimal_odds <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.0.")

    implied = 100.0 / decimal_odds
    edge = model_probability_pct - implied
    ev = (model_probability_pct / 100.0) * decimal_odds - 1.0

    if edge >= min_edge_pct_points and ev * 100 >= min_ev_pct:
        decision = "POTENTIAL VALUE — validate inputs and price"
    elif ev > 0:
        decision = "WATCH — thin edge; model uncertainty may erase it"
    else:
        decision = "NO BET — negative expected value at this price"

    return {
        "model_probability_pct": round(model_probability_pct, 2),
        "decimal_odds": decimal_odds,
        "fair_odds": (
            round(100 / model_probability_pct, 3)
            if model_probability_pct > 0 else None
        ),
        "implied_probability_pct": round(implied, 2),
        "edge_percentage_points": round(edge, 2),
        "expected_value_pct": round(ev * 100, 2),
        "decision": decision,
    }


def assess_btts(
    simulation: dict,
    btts_yes_odds: Optional[float] = None,
    btts_no_odds: Optional[float] = None,
    min_edge_pct_points: float = 3.0,
    min_ev_pct: float = 2.0,
) -> dict:
    """Assess BTTS Yes and BTTS No separately."""
    return {
        "BTTS Yes": assess_market(
            simulation["btts_yes_pct"], btts_yes_odds,
            min_edge_pct_points, min_ev_pct
        ),
        "BTTS No": assess_market(
            simulation["btts_no_pct"], btts_no_odds,
            min_edge_pct_points, min_ev_pct
        ),
    }


def append_prediction(
    csv_path: str,
    match: str,
    kickoff_date: str,
    simulation: dict,
    btts_yes_odds: Optional[float] = None,
    btts_no_odds: Optional[float] = None,
) -> None:
    """Append a pre-match prediction to a CSV audit log."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp_utc", "match", "kickoff_date", "home_xg", "away_xg",
        "simulations", "rho", "btts_yes_pct", "btts_no_pct",
        "btts_yes_odds", "btts_no_odds", "actual_btts",
        "closing_btts_yes_odds",
    ]
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "match": match,
        "kickoff_date": kickoff_date,
        "home_xg": simulation["home_xg"],
        "away_xg": simulation["away_xg"],
        "simulations": simulation["simulations"],
        "rho": simulation["rho"],
        "btts_yes_pct": simulation["btts_yes_pct"],
        "btts_no_pct": simulation["btts_no_pct"],
        "btts_yes_odds": btts_yes_odds,
        "btts_no_odds": btts_no_odds,
        "actual_btts": "",
        "closing_btts_yes_odds": "",
    }
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def settle_prediction(
    csv_path: str,
    match: str,
    actual_btts: bool,
    closing_btts_yes_odds: Optional[float] = None,
) -> bool:
    """
    Settle the most recent unsettled row for a match.
    actual_btts=True means both teams scored; False means BTTS No.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(csv_path)

    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []

    for row in reversed(rows):
        if row["match"] == match and row["actual_btts"] == "":
            row["actual_btts"] = "1" if actual_btts else "0"
            row["closing_btts_yes_odds"] = (
                closing_btts_yes_odds if closing_btts_yes_odds is not None else ""
            )
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            return True
    return False


def performance_report(csv_path: str) -> dict:
    """
    Calculate settled-prediction calibration and hypothetical flat-stake
    BTTS Yes ROI only where a BTTS Yes price was recorded.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(csv_path)

    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    settled = [r for r in rows if r["actual_btts"] in ("0", "1")]
    if not settled:
        return {"settled_matches": 0, "message": "No settled predictions yet."}

    probs = np.array([float(r["btts_yes_pct"]) / 100 for r in settled])
    outcomes = np.array([int(r["actual_btts"]) for r in settled])
    brier = float(np.mean((probs - outcomes) ** 2))

    priced = [
        r for r in settled
        if r["btts_yes_odds"] not in ("", None)
    ]
    profit = 0.0
    for r in priced:
        odds = float(r["btts_yes_odds"])
        won = r["actual_btts"] == "1"
        profit += (odds - 1.0) if won else -1.0

    return {
        "settled_matches": len(settled),
        "brier_score_btts_yes": round(brier, 4),
        "brier_score_interpretation": "Lower is better; 0 is perfect.",
        "priced_btts_yes_bets": len(priced),
        "flat_stake_btts_yes_profit_units": round(profit, 2),
        "flat_stake_btts_yes_roi_pct": (
            round(profit / len(priced) * 100, 2) if priced else None
        ),
        "warning": (
            "Small samples are unreliable. Track every eligible prediction, "
            "including NO BET matches, and evaluate on unseen future matches."
        ),
    }


if __name__ == "__main__":
    # Example only — replace these xG inputs and odds with researched match data.
    result = simulate_match(
        home_xg=1.45,
        away_xg=1.20,
        simulations=50_000,
        rho=-0.13,
        xg_uncertainty=0.0,
        random_seed=42,
    )
    print("SIMULATION")
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nBTTS VALUE CHECK")
    print(assess_btts(
        result,
        btts_yes_odds=1.90,
        btts_no_odds=1.95,
    ))

    context = historical_btts_context(
        home_team_home_btts=57,
        away_team_away_btts=57,
        home_sample=7,
        away_sample=7,
        league_btts_rate=None,
    )
    print("\nHISTORICAL CONTEXT")
    print(context)
