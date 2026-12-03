import math

import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Football Match Simulator (Dixon-Coles + Monte Carlo)",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HELPER FUNCTIONS: ABSENCES, VALIDATION & DIXON-COLES + MONTE CARLO ENGINE
# ==============================================================================
ROLE_WEIGHTS = {
    "STAR": 0.11,
    "STARTER": 0.065,
    "ROTATION": 0.025,
    "BENCH": 0.005,
}

STATUS_MULTIPLIERS = {
    "OUT": 1.0,
    "INJURED": 1.0,
    "SUSPENDED": 1.0,
    "DOUBTFUL": 0.55,
    "QUESTIONABLE": 0.45,
}

POS_SPLIT = {
    "FWD": (0.85, 0.15),
    "MID": (0.55, 0.45),
    "DEF": (0.15, 0.85),
    "GK":  (0.05, 0.95),
}

TACTICAL_MATRIX = {
    ("Possession", "Low block"): (-0.04, -0.05),
    ("Possession", "Counterattack"): (0.03, 0.06),
    ("High press", "Possession"): (0.05, 0.04),
    ("Counterattack", "High press"): (0.06, 0.03),
    ("Direct", "High press"): (0.04, 0.02),
}

COMP_INTENSITY = {
    "Premier League": 1.04,
    "LaLiga": 1.02,
    "Serie A": 1.00,
    "Bundesliga": 1.06,
    "Ligue 1": 1.01,
    "Champions League": 1.08,
    "Europa League": 1.05,
    "Domestic Cup": 0.98,
    "International": 0.96,
}

MAX_GAP_PP = 8.0        # model-vs-market disagreement (percentage points) above which we say NO BET
MAX_STAKE_PCT = 0.02    # never suggest more than 2% of bankroll
UNCERTAINTY_SHAPE = 40.0  # Gamma shape for goal-rate uncertainty (higher = narrower). 40 ~= 16% spread.


def poisson_pmf(k_values: np.ndarray, lam: float) -> np.ndarray:
    """Poisson probabilities without scipy."""
    lgam = np.array([math.lgamma(int(k) + 1) for k in k_values])
    return np.exp(-lam + k_values * math.log(lam) - lgam)


def parse_absences(raw_text: str):
    """
    Parses lines formatted as: Player Name | POS | ROLE | STATUS
    Returns list of dicts and net (attack_penalty, defense_vulnerability).
    """
    entries = []
    att_pen = 0.0
    def_vuln = 0.0

    if not raw_text or not raw_text.strip():
        return entries, 0.0, 0.0

    for line in raw_text.strip().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        name, pos, role, status = parts[0], parts[1].upper(), parts[2].upper(), parts[3].upper()
        base_w = ROLE_WEIGHTS.get(role, 0.03)
        stat_m = STATUS_MULTIPLIERS.get(status, 0.5)
        a_share, d_share = POS_SPLIT.get(pos, (0.5, 0.5))

        impact = base_w * stat_m
        att_pen += impact * a_share
        def_vuln += impact * d_share
        entries.append({
            "Player": name,
            "Pos": pos,
            "Role": role,
            "Status": status,
            "Impact": round(impact, 4),
        })

    att_pen = min(att_pen, 0.34)
    def_vuln = min(def_vuln, 0.36)
    return entries, att_pen, def_vuln


def absence_line_warnings(raw_text: str) -> list:
    """Tell the user about lines that are skipped or not understood instead of ignoring them silently."""
    warnings = []
    for n, line in enumerate((raw_text or "").splitlines(), 1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            warnings.append(f"Line {n} is skipped: use `Player | POS | ROLE | STATUS`.")
            continue
        if parts[1].upper() not in POS_SPLIT:
            warnings.append(f"Line {n}: position '{parts[1]}' not recognised (use {', '.join(POS_SPLIT)}). Treated as 50/50.")
        if parts[2].upper() not in ROLE_WEIGHTS:
            warnings.append(f"Line {n}: role '{parts[2]}' not recognised (use {', '.join(ROLE_WEIGHTS)}). Default weight used.")
        if parts[3].upper() not in STATUS_MULTIPLIERS:
            warnings.append(f"Line {n}: status '{parts[3]}' not recognised (use {', '.join(STATUS_MULTIPLIERS)}). Treated as 50% likely to miss.")
    return warnings


def validate_match_payload(payload: dict) -> list:
    errors = []
    if not payload["home_name"].strip() or not payload["away_name"].strip():
        errors.append("Both Home and Away team names are required.")
    if payload["home_gf"] < 0 or payload["home_ga"] < 0 or payload["away_gf"] < 0 or payload["away_ga"] < 0:
        errors.append("Goals scored/conceded cannot be negative.")
    if payload["home_xg"] <= 0 or payload["away_xg"] <= 0:
        errors.append("Expected Goals (xG) must be greater than 0.")
    if not (1200 <= payload["home_elo"] <= 2300 and 1200 <= payload["away_elo"] <= 2300):
        errors.append("Elo ratings must be between 1200 and 2300.")
    if payload["odds_1"] <= 1.0 or payload["odds_x"] <= 1.0 or payload["odds_2"] <= 1.0:
        errors.append("All three 1x2 decimal odds (Home, Draw, Away) must be strictly greater than 1.0.")
    return errors


def dixon_coles_tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    if x == 0 and y == 0:
        return 1.0 - (lam * mu * rho)
    elif x == 0 and y == 1:
        return 1.0 + (lam * rho)
    elif x == 1 and y == 0:
        return 1.0 + (mu * rho)
    elif x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def compute_dixon_coles_matrix(lam: float, mu: float, rho: float = -0.11, max_goals: int = 12) -> np.ndarray:
    size = max_goals + 1
    mat = np.zeros((size, size), dtype=np.float64)
    ks = np.arange(size)
    p_x = poisson_pmf(ks, lam)
    p_y = poisson_pmf(ks, mu)
    for x in range(size):
        for y in range(size):
            mat[x, y] = p_x[x] * p_y[y] * dixon_coles_tau(x, y, lam, mu, rho)
    mat = np.clip(mat, 0.0, None)
    mat /= mat.sum()
    return mat


def run_simulation(p: dict, n_sims: int = 25000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    # 1. Sample-size shrinkage toward league average (1.42 goals)
    league_avg = 1.42
    w_h = p["home_sample"] / (p["home_sample"] + 6.0)
    w_a = p["away_sample"] / (p["away_sample"] + 6.0)

    h_gf_shrunk = w_h * p["home_gf"] + (1 - w_h) * league_avg
    h_ga_shrunk = w_h * p["home_ga"] + (1 - w_h) * league_avg
    a_gf_shrunk = w_a * p["away_gf"] + (1 - w_a) * league_avg
    a_ga_shrunk = w_a * p["away_ga"] + (1 - w_a) * league_avg

    # 2. Blend actual goals (45%) and xG/xGA (55%)
    h_att = 0.45 * h_gf_shrunk + 0.55 * p["home_xg"]
    h_def = 0.45 * h_ga_shrunk + 0.55 * p["home_xga"]
    a_att = 0.45 * a_gf_shrunk + 0.55 * p["away_xg"]
    a_def = 0.45 * a_ga_shrunk + 0.55 * p["away_xga"]

    # 3. Elo & Venue adjustment
    elo_diff = p["home_elo"] - p["away_elo"]
    elo_mult_h = np.clip(1.0 + (elo_diff / 1450.0), 0.72, 1.38)
    elo_mult_a = np.clip(1.0 - (elo_diff / 1450.0), 0.72, 1.38)

    if p["home_scope"] == "Home matches only" and p["away_scope"] == "Away matches only":
        venue_factor = 1.03
        venue_note = "1.03x (Reduced: home/away splits already isolate venue effect)"
    elif p["home_scope"] == "Home matches only" or p["away_scope"] == "Away matches only":
        venue_factor = 1.055
        venue_note = "1.055x (Partial split adjustment)"
    else:
        venue_factor = 1.08
        venue_note = "1.08x (Standard venue multiplier)"

    # 4. Absences, Rest, Tactical Matchup & Weather
    _, h_att_pen, h_def_vuln = parse_absences(p["home_absences"])
    _, a_att_pen, a_def_vuln = parse_absences(p["away_absences"])

    rest_h = 0.94 if p["home_rest"] <= 3 else (0.98 if p["home_rest"] == 4 else 1.00)
    rest_a = 0.94 if p["away_rest"] <= 3 else (0.98 if p["away_rest"] == 4 else 1.00)

    tac_h, tac_a = TACTICAL_MATRIX.get((p["home_style"], p["away_style"]), (0.0, 0.0))
    sp_bonus_h = 0.04 if p["home_setpiece"] == "Strong" else (-0.02 if p["home_setpiece"] == "Weak" else 0.0)
    sp_bonus_a = 0.04 if p["away_setpiece"] == "Strong" else (-0.02 if p["away_setpiece"] == "Weak" else 0.0)

    weather_mult = {"Clear": 1.00, "Light Rain": 0.97, "Heavy Rain / Wind": 0.91, "Snow / Cold": 0.92}.get(p["weather"], 1.0)
    comp_mult = COMP_INTENSITY.get(p["competition"], 1.0)

    lam_home = (
        ((h_att + a_def) / 2.0)
        * elo_mult_h
        * venue_factor
        * (1.0 - h_att_pen)
        * (1.0 + a_def_vuln)
        * rest_h
        * (1.0 + tac_h + sp_bonus_h)
        * weather_mult
        * comp_mult
    )
    lam_away = (
        ((a_att + h_def) / 2.0)
        * elo_mult_a
        * (1.0 - a_att_pen)
        * (1.0 + h_def_vuln)
        * rest_a
        * (1.0 + tac_a + sp_bonus_a)
        * weather_mult
        * comp_mult
    )

    lam_home = float(np.clip(lam_home, 0.22, 4.40))
    lam_away = float(np.clip(lam_away, 0.22, 4.40))

    # 5. Analytical Dixon-Coles 13x13 Matrix
    dc_matrix = compute_dixon_coles_matrix(lam_home, lam_away, rho=-0.11, max_goals=12)

    # 6. Monte Carlo with parameter uncertainty (Gamma-Poisson).
    # Shape 40 gives roughly a 16% match-to-match spread in goal rates.
    shape_k = UNCERTAINTY_SHAPE
    sim_lam_h = rng.gamma(shape=shape_k, scale=lam_home / shape_k, size=n_sims)
    sim_lam_a = rng.gamma(shape=shape_k, scale=lam_away / shape_k, size=n_sims)

    h_goals = rng.poisson(sim_lam_h)
    a_goals = rng.poisson(sim_lam_a)

    mc_matrix = np.zeros((13, 13), dtype=np.float64)
    hg_c = np.clip(h_goals, 0, 12)
    ag_c = np.clip(a_goals, 0, 12)
    np.add.at(mc_matrix, (hg_c, ag_c), 1.0)
    for x in range(2):
        for y in range(2):
            mc_matrix[x, y] *= dixon_coles_tau(x, y, lam_home, lam_away, rho=-0.11)
    mc_matrix = np.clip(mc_matrix, 0.0, None)
    mc_matrix /= mc_matrix.sum()

    # 7. Blend Analytical Dixon-Coles (50%) + Monte Carlo Matrix (50%)
    blended_matrix = 0.50 * dc_matrix + 0.50 * mc_matrix
    blended_matrix /= blended_matrix.sum()

    p_home = float(np.tril(blended_matrix, k=-1).sum())
    p_draw = float(np.trace(blended_matrix))
    p_away = float(np.triu(blended_matrix, k=1).sum())

    tot_grid = np.add.outer(np.arange(13), np.arange(13))
    p_o15 = float(blended_matrix[tot_grid >= 2].sum())
    p_o25 = float(blended_matrix[tot_grid >= 3].sum())
    p_o35 = float(blended_matrix[tot_grid >= 4].sum())
    p_o45 = float(blended_matrix[tot_grid >= 5].sum())

    btts_mask = np.outer(np.arange(13) >= 1, np.arange(13) >= 1)
    p_btts = float(blended_matrix[btts_mask].sum())

    score_rows = []
    for i in range(13):
        for j in range(13):
            score_rows.append({"Score": f"{i}-{j}", "Probability": blended_matrix[i, j]})
    score_df = pd.DataFrame(score_rows).sort_values("Probability", ascending=False).reset_index(drop=True)

    return {
        "lam_home": lam_home,
        "lam_away": lam_away,
        "venue_factor": venue_factor,
        "venue_note": venue_note,
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_1x": p_home + p_draw,
        "p_x2": p_away + p_draw,
        "p_12": p_home + p_away,
        "p_o15": p_o15,
        "p_o25": p_o25,
        "p_o35": p_o35,
        "p_o45": p_o45,
        "p_btts": p_btts,
        "p_00": float(blended_matrix[0, 0]),
        "score_df": score_df,
    }


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Engine Settings")
    st.caption("Dixon-Coles + Monte Carlo Match Simulator")
    n_sims = st.select_slider("Monte Carlo Iterations", options=[10000, 25000, 50000, 100000], value=25000)
    bankroll_inr = st.number_input("Bankroll Reference (₹)", min_value=100, max_value=10000000, value=10000, step=500)
    kelly_frac = st.slider("Fractional Kelly Sizing", min_value=0.10, max_value=0.50, value=0.25, step=0.05)
    st.divider()
    st.info(
        "**Model Architecture:**\n"
        "- 50% Analytical Dixon-Coles 13×13\n"
        "- 50% Gamma-Poisson Monte Carlo\n"
        "- Explicit `Player | POS | ROLE | STATUS` absence parser\n"
        "- Strict `> 1.0` bookmaker odds guard\n"
        f"- NO BET when model and market differ by more than {MAX_GAP_PP:.0f} pp\n"
        f"- Stake capped at {MAX_STAKE_PCT:.0%} of bankroll"
    )

# ==============================================================================
# MAIN TABS
# ==============================================================================
st.title("⚽ Football Match Simulator (Dixon-Coles + Monte Carlo)")
tab1, tab2, tab3 = st.tabs([
    "🛠️ 1. Manual Builder",
    "📊 2. Simulation Results",
    "💰 3. 1xBet EV & Value Analyzer",
])

with tab1:
    st.subheader("1. 🏠 Home Team & 2. ✈️ Away Team Inputs")
    col_h, col_a = st.columns(2)

    with col_h:
        st.markdown("### 🏠 Home Team")
        home_name = st.text_input("Team Name", value="Home FC", key="h_name")
        c1, c2 = st.columns(2)
        home_gf = c1.number_input("Avg Goals Scored (GF)", min_value=0.0, max_value=6.0, value=1.65, step=0.05, key="h_gf")
        home_ga = c2.number_input("Avg Goals Conceded (GA)", min_value=0.0, max_value=6.0, value=1.10, step=0.05, key="h_ga")

        c3, c4, c5 = st.columns(3)
        home_elo = c3.number_input("Elo Rating", min_value=1200, max_value=2300, value=1820, step=5, key="h_elo")
        home_sample = c4.number_input("Sample Size", min_value=1, max_value=50, value=12, step=1, key="h_samp")
        home_scope = c5.selectbox("Scope", ["League only", "Home matches only", "All competitions"], key="h_scope")

        c6, c7 = st.columns(2)
        home_xg = c6.number_input("xG / match", min_value=0.1, max_value=5.0, value=1.60, step=0.05, key="h_xg")
        home_xga = c7.number_input("xGA / match", min_value=0.1, max_value=5.0, value=1.12, step=0.05, key="h_xga")

        c8, c9, c10 = st.columns(3)
        home_style = c8.selectbox("Style", ["Balanced", "Possession", "High press", "Counterattack", "Low block", "Direct"], key="h_style")
        home_press = c9.selectbox("Pressing (not used)", ["Medium", "Low", "High", "Very high"], key="h_press")
        home_setpiece = c10.selectbox("Set-piece threat", ["Average", "Strong", "Weak"], key="h_sp")

        home_absences = st.text_area(
            "Injuries & Suspensions (`Player | POS | ROLE | STATUS`)",
            height=130,
            placeholder="Example:\nPlayer A | FWD | STAR | INJURED\nPlayer B | DEF | STARTER | SUSPENDED",
            key="h_abs",
        )
        for w in absence_line_warnings(home_absences):
            st.warning(w)

    with col_a:
        st.markdown("### ✈️ Away Team")
        away_name = st.text_input("Team Name", value="Away FC", key="a_name")
        c1, c2 = st.columns(2)
        away_gf = c1.number_input("Avg Goals Scored (GF)", min_value=0.0, max_value=6.0, value=1.40, step=0.05, key="a_gf")
        away_ga = c2.number_input("Avg Goals Conceded (GA)", min_value=0.0, max_value=6.0, value=1.30, step=0.05, key="a_ga")

        c3, c4, c5 = st.columns(3)
        away_elo = c3.number_input("Elo Rating", min_value=1200, max_value=2300, value=1780, step=5, key="a_elo")
        away_sample = c4.number_input("Sample Size", min_value=1, max_value=50, value=12, step=1, key="a_samp")
        away_scope = c5.selectbox("Scope", ["League only", "Away matches only", "All competitions"], key="a_scope")

        c6, c7 = st.columns(2)
        away_xg = c6.number_input("xG / match", min_value=0.1, max_value=5.0, value=1.38, step=0.05, key="a_xg")
        away_xga = c7.number_input("xGA / match", min_value=0.1, max_value=5.0, value=1.32, step=0.05, key="a_xga")

        c8, c9, c10 = st.columns(3)
        away_style = c8.selectbox("Style", ["Balanced", "Possession", "High press", "Counterattack", "Low block", "Direct"], key="a_style")
        away_press = c9.selectbox("Pressing (not used)", ["Medium", "Low", "High", "Very high"], key="a_press")
        away_setpiece = c10.selectbox("Set-piece threat", ["Average", "Strong", "Weak"], key="a_sp")

        away_absences = st.text_area(
            "Injuries & Suspensions (`Player | POS | ROLE | STATUS`)",
            height=130,
            placeholder="Example:\nPlayer C | MID | STARTER | DOUBTFUL",
            key="a_abs",
        )
        for w in absence_line_warnings(away_absences):
            st.warning(w)

    st.divider()
    st.subheader("3. ⚔️ Match Context & 4. 💰 1xBet Decimal Odds")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    competition = mc1.selectbox("Competition", list(COMP_INTENSITY.keys()), key="comp")
    importance = mc2.selectbox("Importance (not used)", ["Regular", "Derby / Rivalry", "Title / Top-4 Six-Pointer", "Relegation Battle", "Knockout / Must-Win"], key="imp")
    home_rest = mc3.number_input("Home rest days", min_value=2, max_value=21, value=7, key="h_rest")
    away_rest = mc4.number_input("Away rest days", min_value=2, max_value=21, value=7, key="a_rest")
    weather = mc5.selectbox("Weather", ["Clear", "Light Rain", "Heavy Rain / Wind", "Snow / Cold"], key="weather")

    oc1, oc2, oc3 = st.columns(3)
    odds_1 = oc1.number_input("Home Win (1) Odds", min_value=1.01, max_value=100.0, value=1.85, step=0.01, key="o1")
    odds_x = oc2.number_input("Draw (X) Odds", min_value=1.01, max_value=100.0, value=3.60, step=0.01, key="ox")
    odds_2 = oc3.number_input("Away Win (2) Odds", min_value=1.01, max_value=100.0, value=4.20, step=0.01, key="o2")

    run_btn = st.button("🚀 Validate Manual Builder & Run Simulation", type="primary", use_container_width=True)

    if run_btn:
        payload = {
            "home_name": home_name,
            "home_gf": home_gf,
            "home_ga": home_ga,
            "home_elo": home_elo,
            "home_sample": home_sample,
            "home_scope": home_scope,
            "home_xg": home_xg,
            "home_xga": home_xga,
            "home_style": home_style,
            "home_press": home_press,
            "home_setpiece": home_setpiece,
            "home_absences": home_absences,
            "away_name": away_name,
            "away_gf": away_gf,
            "away_ga": away_ga,
            "away_elo": away_elo,
            "away_sample": away_sample,
            "away_scope": away_scope,
            "away_xg": away_xg,
            "away_xga": away_xga,
            "away_style": away_style,
            "away_press": away_press,
            "away_setpiece": away_setpiece,
            "away_absences": away_absences,
            "competition": competition,
            "importance": importance,
            "home_rest": home_rest,
            "away_rest": away_rest,
            "weather": weather,
            "odds_1": odds_1,
            "odds_x": odds_x,
            "odds_2": odds_2,
        }

        errs = validate_match_payload(payload)
        if errs:
            for e in errs:
                st.error(e)
        else:
            with st.spinner("Running Dixon-Coles + Monte Carlo Simulation..."):
                res = run_simulation(payload, n_sims=n_sims)
                st.session_state["sim_payload"] = payload
                st.session_state["sim_result"] = res
            st.success(f"Simulation complete for **{home_name} vs {away_name}**! Check **Tab 2** and **Tab 3**.")

with tab2:
    if "sim_result" not in st.session_state:
        st.info("Fill in **Tab 1: Manual Builder** and click **Validate Manual Builder & Run Simulation**.")
    else:
        p = st.session_state["sim_payload"]
        r = st.session_state["sim_result"]
        h_entries, _, _ = parse_absences(p["home_absences"])
        a_entries, _, _ = parse_absences(p["away_absences"])

        st.subheader(f"Dixon-Coles + Monte Carlo Simulation: {p['home_name']} vs {p['away_name']}")

        top1, top2, top3, top4 = st.columns(4)
        top1.metric(f"{p['home_name']} Elo", f"{p['home_elo']:.1f}")
        top2.metric(f"{p['away_name']} Elo", f"{p['away_elo']:.1f}")
        top3.metric("Effective Venue Factor", f"{r['venue_factor']:.2f}x")
        top4.metric("Absences Logged", f"{len(h_entries)} H / {len(a_entries)} A")
        st.caption(f"Venue adjustment: {r['venue_note']}")

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric(f"🏠 {p['home_name']} Win (1)", f"{r['p_home']*100:.1f}%")
        m2.metric("🤝 Draw (X)", f"{r['p_draw']*100:.1f}%")
        m3.metric(f"✈️ {p['away_name']} Win (2)", f"{r['p_away']*100:.1f}%")

        dc1, dc2, dc3 = st.columns(3)
        dc1.metric("Double Chance 1X", f"{r['p_1x']*100:.1f}%")
        dc2.metric("Double Chance X2", f"{r['p_x2']*100:.1f}%")
        dc3.metric("Double Chance 12", f"{r['p_12']*100:.1f}%")

        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Over 1.5", f"{r['p_o15']*100:.1f}%")
        g2.metric("Over 2.5", f"{r['p_o25']*100:.1f}%")
        g3.metric("Over 3.5", f"{r['p_o35']*100:.1f}%")
        g4.metric("Over 4.5", f"{r['p_o45']*100:.1f}%")
        g5.metric("BTTS Yes", f"{r['p_btts']*100:.1f}%")

        st.markdown(
            f"**Expected Goals (xG):** {p['home_name']} **{r['lam_home']:.2f}** — **{r['lam_away']:.2f}** {p['away_name']}  \n"
            f"**0–0 Goalless Draw Probability:** **{r['p_00']*100:.1f}%**"
        )

        st.divider()
        st.subheader("Most Likely Exact Scorelines")
        top_scores = r["score_df"].head(12).copy()
        top_scores["Probability"] = top_scores["Probability"].map(lambda x: f"{x*100:.2f}%")
        st.dataframe(top_scores, use_container_width=True, hide_index=True)

with tab3:
    if "sim_result" not in st.session_state:
        st.info("Run a simulation in **Tab 1** first to evaluate 1xBet value and Kelly staking.")
    else:
        p = st.session_state["sim_payload"]
        r = st.session_state["sim_result"]

        st.subheader("💰 1xBet Implied Probability, EV & Fractional Kelly Check")

        raw = np.array([1.0 / p["odds_1"], 1.0 / p["odds_x"], 1.0 / p["odds_2"]])
        overround = (raw.sum() - 1.0) * 100.0
        no_vig = raw / raw.sum()
        st.caption(f"Bookmaker 1X2 Overround (Margin): **{overround:.2f}%**")

        model_probs = np.array([r["p_home"], r["p_draw"], r["p_away"]])
        max_gap = float(np.max(np.abs(model_probs - no_vig))) * 100.0
        big_gap = max_gap > MAX_GAP_PP
        if big_gap:
            st.warning(
                f"🛑 **NO BET:** the model and the bookmaker's no-vig odds differ by {max_gap:.1f} percentage points "
                f"on at least one outcome (limit {MAX_GAP_PP:.0f}). The bookmaker is usually right. Check Elo, "
                "form and injuries before trusting any edge below. Suggested stakes are set to ₹0."
            )

        rows = []
        markets = [
            (f"{p['home_name']} Win (1)", r["p_home"], p["odds_1"], no_vig[0]),
            ("Draw (X)", r["p_draw"], p["odds_x"], no_vig[1]),
            (f"{p['away_name']} Win (2)", r["p_away"], p["odds_2"], no_vig[2]),
        ]

        for label, mod_p, dec_odds, nv in markets:
            imp_p = 1.0 / dec_odds
            ev = (mod_p * dec_odds) - 1.0
            b = dec_odds - 1.0
            full_kelly = max(0.0, ((b * mod_p) - (1.0 - mod_p)) / b)
            rec_stake = min(bankroll_inr * full_kelly * kelly_frac, bankroll_inr * MAX_STAKE_PCT)
            if big_gap:
                rec_stake = 0.0
                verdict = "NO BET (model vs market gap)"
            else:
                verdict = "POSITIVE EV" if ev > 0.02 else ("FAIR / THIN" if ev > -0.02 else "NEGATIVE EV")
            rows.append({
                "Market": label,
                "1xBet Odds": f"{dec_odds:.2f}",
                "Implied Prob": f"{imp_p*100:.1f}%",
                "No-Vig Market": f"{nv*100:.1f}%",
                "Model Prob": f"{mod_p*100:.1f}%",
                "Edge (EV)": f"{ev*100:+.1f}%",
                "Rec. Stake (₹)": f"₹{rec_stake:,.0f}",
                "Verdict": verdict,
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("This model is unproven. Treat results as analysis, not advice, and only stake money you can afford to lose.")
