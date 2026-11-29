import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class Player:
    name: str
    pos: str  # "GK", "DEF", "MID", "FWD"
    role: str  # "Starter", "Substitute"
    rating: float  # 0-100 true current ability
    form: float  # -5.0 to +5.0 recent 5-game form delta
    fitness: float  # 0-100 (drop to 84-88 for <=3 days rest)
    aggression: float  # 0.05 (clean) to 0.45 (high yellow/red risk per 90)
    out_of_position: bool = False
    yellows: int = 0
    red_card: bool = False
    minutes_played: int = 0

    def effective_rating(self, minute: int) -> float:
        if self.red_card:
            return 0.0
        # Real-life stamina decay accelerates after minute 60 for low-fitness starters
        fatigue_penalty = 0.0
        if minute > 55 and self.fitness < 92:
            fatigue_penalty = ((minute - 55) / 35.0) * ((95.0 - self.fitness) * 0.45)
        oop_penalty = 4.5 if self.out_of_position else 0.0
        return max(45.0, self.rating + self.form - fatigue_penalty - oop_penalty)


@dataclass
class TeamInput:
    name: str
    elo: float
    base_xg_for: float
    base_xga_against: float
    style: str  # "Possession", "Counter", "Low block", "High press"
    pressing: str  # "Low", "Medium", "High"
    def_line: str  # "Low", "Medium", "High"
    set_piece: str  # "Weak", "Average", "Strong"
    rest_days: int
    squad: List[Player]
    unavailable_starters: int = 0


@dataclass
class MatchContext:
    league: str
    importance: str  # "Regular", "High", "Derby"
    referee_yellows_pg: float  # e.g., 4.6
    referee_reds_pg: float  # e.g., 0.22
    venue_factor: float = 1.07
    weather_chaos: float = 1.0  # 1.0 = Clear, 1.15 = Heavy Rain/Wind


class V7RealMatchSimulator:
    def __init__(self, home: TeamInput, away: TeamInput, ctx: MatchContext, sims: int = 10000):
        self.home = home
        self.away = away
        self.ctx = ctx
        self.sims = sims

    def _clone_squad(self, squad: List[Player]) -> List[Player]:
        return [
            Player(
                name=p.name,
                pos=p.pos,
                role=p.role,
                rating=p.rating,
                form=p.form,
                fitness=p.fitness,
                aggression=p.aggression,
                out_of_position=p.out_of_position,
            )
            for p in squad
        ]

    def _unit_strength(self, active: List[Player], minute: int) -> Dict[str, float]:
        units = {"GK": [], "DEF": [], "MID": [], "FWD": []}
        for p in active:
            if not p.red_card:
                units[p.pos].append(p.effective_rating(minute))

        # Red-card structural hole penalty: missing players hurt DEF/MID shape disproportionately
        def avg(lst, fallback=62.0):
            return sum(lst) / len(lst) if lst else fallback

        gk = avg(units["GK"], 65.0)
        # Missing defenders severely compromises defensive structure
        def_count_penalty = max(0, 4 - len(units["DEF"])) * 4.5
        mid_count_penalty = max(0, 3 - len(units["MID"])) * 3.5
        fwd_count_penalty = max(0, 2 - len(units["FWD"])) * 4.0

        defense = avg(units["DEF"], 62.0) - def_count_penalty
        midfield = avg(units["MID"], 62.0) - mid_count_penalty
        attack = avg(units["FWD"], 62.0) - fwd_count_penalty

        return {"GK": gk, "DEF": defense, "MID": midfield, "FWD": attack}

    def _make_substitutions(self, active: List[Player], bench: List[Player], minute: int, score_diff: int):
        # Realistic substitutions between 58' and 82'
        if minute not in (60, 68, 76, 82) or not bench:
            return
        # Pick the most tired starter (excluding GK)
        outfield = [p for p in active if p.pos != "GK" and not p.red_card]
        if not outfield:
            return
        tiredest = min(outfield, key=lambda p: p.effective_rating(minute))
        # Find same-position sub or best available attacker if trailing
        candidates = [b for b in bench if b.pos == tiredest.pos]
        if score_diff < 0 and minute >= 68:
            fwds = [b for b in bench if b.pos in ("FWD", "MID")]
            if fwds:
                candidates = fwds
        if not candidates:
            candidates = bench

        sub_in = max(candidates, key=lambda p: p.rating + p.form)
        if sub_in.effective_rating(minute) > tiredest.effective_rating(minute) - 1.5:
            active.remove(tiredest)
            bench.remove(sub_in)
            active.append(sub_in)

    def simulate_single_match(self) -> Dict:
        h_active = [p for p in self._clone_squad(self.home.squad) if p.role == "Starter"]
        h_bench = [p for p in self._clone_squad(self.home.squad) if p.role == "Substitute"]
        a_active = [p for p in self._clone_squad(self.away.squad) if p.role == "Starter"]
        a_bench = [p for p in self._clone_squad(self.away.squad) if p.role == "Substitute"]

        h_goals, a_goals = 0, 0
        h_yellows, a_yellows = 0, 0
        h_reds, a_reds = 0, 0
        penalties = 0
        first_goal_min = None
        goal_events = []

        # Elo baseline multiplier (compressed to avoid mega-favorite over-inflation)
        elo_diff = (self.home.elo - self.away.elo) / 400.0
        h_elo_mult = 10 ** (elo_diff * 0.32)
        a_elo_mult = 10 ** (-elo_diff * 0.32)

        # Rest-day fatigue multiplier
        h_rest_mult = 0.91 if self.home.rest_days <= 3 else (0.96 if self.home.rest_days == 4 else 1.0)
        a_rest_mult = 0.91 if self.away.rest_days <= 3 else (0.96 if self.away.rest_days == 4 else 1.0)

        # Lineup continuity discount (prevents season-average xG illusion when stars are out)
        h_continuity = max(0.68, 1.0 - (self.home.unavailable_starters * 0.085))
        a_continuity = max(0.68, 1.0 - (self.away.unavailable_starters * 0.085))

        ref_card_mult = (self.ctx.referee_yellows_pg / 4.2) * (1.18 if self.ctx.importance != "Regular" else 1.0)
        ref_red_mult = (self.ctx.referee_reds_pg / 0.18) * (1.20 if self.ctx.importance != "Regular" else 1.0)

        total_minutes = 95  # Includes stoppage time
        for minute in range(1, total_minutes + 1):
            self._make_substitutions(h_active, h_bench, minute, h_goals - a_goals)
            self._make_substitutions(a_active, a_bench, minute, a_goals - h_goals)

            h_u = self._unit_strength(h_active, minute)
            a_u = self._unit_strength(a_active, minute)

            # 1. Simulate Player-Level Yellow & Red Cards
            for side_name, active_players, opp_u, own_u, rest_days in [
                ("H", h_active, a_u, h_u, self.home.rest_days),
                ("A", a_active, h_u, a_u, self.away.rest_days),
            ]:
                # Pressure & fatigue increase foul rate
                pressure_ratio = max(0.85, (opp_u["FWD"] + opp_u["MID"]) / max(120.0, own_u["DEF"] + own_u["MID"]))
                fatigue_card_mult = 1.22 if (rest_days <= 3 and minute > 35) else 1.0
                late_desperation = 1.25 if minute > 75 else 1.0

                for p in active_players:
                    if p.red_card or p.pos == "GK":
                        continue
                    # Per-minute yellow probability driven by individual player aggression
                    p_yellow = (p.aggression / 90.0) * ref_card_mult * pressure_ratio * fatigue_card_mult * late_desperation
                    if random.random() < p_yellow:
                        p.yellows += 1
                        if side_name == "H":
                            h_yellows += 1
                        else:
                            a_yellows += 1
                        # Second yellow -> Red card
                        if p.yellows >= 2:
                            p.red_card = True
                            if side_name == "H":
                                h_reds += 1
                            else:
                                a_reds += 1
                            continue

                    # Direct straight red card (rare tactical/reckless foul)
                    p_straight_red = (p.aggression * 0.032 / 90.0) * ref_red_mult * fatigue_card_mult
                    if random.random() < p_straight_red:
                        p.red_card = True
                        if side_name == "H":
                            h_reds += 1
                        else:
                            a_reds += 1

            # 2. Compute Minute-by-Minute Expected Goal Rate (Lambda)
            # Matchup: Attack + Midfield control vs Opponent Defense + Goalkeeper
            h_matchup = ((h_u["FWD"] * 0.58 + h_u["MID"] * 0.42) / max(55.0, a_u["DEF"] * 0.68 + a_u["GK"] * 0.32)) ** 2.3
            a_matchup = ((a_u["FWD"] * 0.58 + a_u["MID"] * 0.42) / max(55.0, h_u["DEF"] * 0.68 + h_u["GK"] * 0.32)) ** 2.3

            # Man-advantage / red-card impact
            h_men = sum(1 for p in h_active if not p.red_card)
            a_men = sum(1 for p in a_active if not p.red_card)
            h_man_mult = (1.28 ** (11 - a_men)) * (0.64 ** (11 - h_men))
            a_man_mult = (1.28 ** (11 - h_men)) * (0.64 ** (11 - a_men))

            # Game-state dynamics (trailing team pushes forward after 65'; low block frustrates)
            score_diff = h_goals - a_goals
            h_state_mult, a_state_mult = 1.0, 1.0
            if minute >= 65:
                if score_diff < 0:
                    h_state_mult *= 1.18  # Trailing home side pushes
                    a_state_mult *= 1.12  # Counter-attack space opens for away
                elif score_diff > 0:
                    a_state_mult *= 1.18
                    h_state_mult *= 1.12
                elif score_diff == 0 and self.away.elo - self.home.elo > 150 and self.home.style == "Low block":
                    # Frustrated favorite against parked bus
                    a_state_mult *= 0.92
                    h_state_mult *= 1.14

            # Stoppage-time urgency bump
            time_mult = 1.22 if minute > 88 else (1.08 if minute > 75 else 1.0)

            h_lambda_min = (
                ((self.home.base_xg_for * 0.55 + self.away.base_xga_against * 0.45) / 95.0)
                * self.ctx.venue_factor
                * h_elo_mult
                * h_rest_mult
                * h_continuity
                * h_matchup
                * h_man_mult
                * h_state_mult
                * time_mult
            )

            a_lambda_min = (
                ((self.away.base_xg_for * 0.55 + self.home.base_xga_against * 0.45) / 95.0)
                * (1.0 / (self.ctx.venue_factor ** 0.45))
                * a_elo_mult
                * a_rest_mult
                * a_continuity
                * a_matchup
                * a_man_mult
                * a_state_mult
                * time_mult
            )

            # Penalty & Set-Piece Swing
            if random.random() < (0.0014 * (a_u["FWD"] / max(60.0, h_u["DEF"])) * self.ctx.weather_chaos):
                penalties += 1
                if random.random() < 0.78:
                    h_goals += 1
                    goal_events.append((minute, "H", "PEN"))
                    if first_goal_min is None:
                        first_goal_min = minute
            elif random.random() < h_lambda_min:
                h_goals += 1
                goal_events.append((minute, "H", "OPEN"))
                if first_goal_min is None:
                    first_goal_min = minute

            if random.random() < (0.0014 * (h_u["FWD"] / max(60.0, a_u["DEF"])) * self.ctx.weather_chaos):
                penalties += 1
                if random.random() < 0.78:
                    a_goals += 1
                    goal_events.append((minute, "A", "PEN"))
                    if first_goal_min is None:
                        first_goal_min = minute
            elif random.random() < a_lambda_min:
                a_goals += 1
                goal_events.append((minute, "A", "OPEN"))
                if first_goal_min is None:
                    first_goal_min = minute

        return {
            "h_goals": h_goals,
            "a_goals": a_goals,
            "h_yellows": h_yellows,
            "a_yellows": a_yellows,
            "h_reds": h_reds,
            "a_reds": a_reds,
            "penalties": penalties,
            "first_goal_min": first_goal_min,
        }

    def run(self) -> None:
        results = [self.simulate_single_match() for _ in range(self.sims)]
        n = float(self.sims)

        h_wins = sum(1 for r in results if r["h_goals"] > r["a_goals"])
        draws = sum(1 for r in results if r["h_goals"] == r["a_goals"])
        a_wins = sum(1 for r in results if r["h_goals"] < r["a_goals"])

        avg_h_xg = sum(r["h_goals"] for r in results) / n
        avg_a_xg = sum(r["a_goals"] for r in results) / n
        avg_yellows = sum(r["h_yellows"] + r["a_yellows"] for r in results) / n
        red_card_matches = sum(1 for r in results if (r["h_reds"] + r["a_reds"]) > 0)
        penalty_matches = sum(1 for r in results if r["penalties"] > 0)

        score_counts = Counter((r["h_goals"], r["a_goals"]) for r in results)
        top_scores = score_counts.most_common(10)

        def pct(count):
            return (count / n) * 100.0

        def fair_odds(prob_pct):
            return round(100.0 / max(0.5, prob_pct), 2)

        print(f"\n{'='*72}")
        print(f" V7.0 REAL-LIFE PLAYER & CHAOS SIMULATION ({self.sims:,} Matches)")
        print(f" {self.home.name} vs. {self.away.name} | {self.ctx.league}")
        print(f"{'='*72}")
        print(f" Simulated Expected Goals: {self.home.name} {avg_h_xg:.2f} — {avg_a_xg:.2f} {self.away.name}")
        print(f" Avg Total Yellow Cards:   {avg_yellows:.2f} | Red Card Prob: {pct(red_card_matches):.1f}% | Penalty Prob: {pct(penalty_matches):.1f}%")

        print(f"\n--- 1. CORE 1X2, DOUBLE CHANCE & DRAW NO BET ---")
        markets = [
            (f"{self.home.name} Win (1)", pct(h_wins)),
            ("Draw (X)", pct(draws)),
            (f"{self.away.name} Win (2)", pct(a_wins)),
            ("Double Chance 1X", pct(h_wins + draws)),
            ("Double Chance X2", pct(a_wins + draws)),
            ("Double Chance 12", pct(h_wins + a_wins)),
            (f"{self.away.name} Win to Nil", pct(sum(1 for r in results if r["a_goals"] > 0 and r["h_goals"] == 0))),
            (f"{self.home.name} Win to Nil", pct(sum(1 for r in results if r["h_goals"] > 0 and r["a_goals"] == 0))),
        ]
        for label, p in markets:
            print(f" {label:<30}: {p:5.1f}%  (Fair Odds: {fair_odds(p)})")

        print(f"\n--- 2. GOALS, BTTS & ASIAN HANDICAP LINES ---")
        goal_markets = [
            ("Over 1.5 Goals", pct(sum(1 for r in results if r["h_goals"] + r["a_goals"] >= 2))),
            ("Over 2.5 Goals", pct(sum(1 for r in results if r["h_goals"] + r["a_goals"] >= 3))),
            ("Over 3.5 Goals", pct(sum(1 for r in results if r["h_goals"] + r["a_goals"] >= 4))),
            ("Under 4.5 Goals", pct(sum(1 for r in results if r["h_goals"] + r["a_goals"] <= 4))),
            ("BTTS — Yes", pct(sum(1 for r in results if r["h_goals"] >= 1 and r["a_goals"] >= 1))),
            ("BTTS — No", pct(sum(1 for r in results if r["h_goals"] == 0 or r["a_goals"] == 0))),
            (f"{self.home.name} +1.5 AH", pct(sum(1 for r in results if (r["h_goals"] + 1.5) > r["a_goals"]))),
            (f"{self.away.name} -1.5 AH", pct(sum(1 for r in results if (r["a_goals"] - 1.5) > r["h_goals"]))),
        ]
        for label, p in goal_markets:
            print(f" {label:<30}: {p:5.1f}%  (Fair Odds: {fair_odds(p)})")

        print(f"\n--- 3. TOP 10 EXACT SCORELINE PROBABILITIES ---")
        for (hg, ag), cnt in top_scores:
            p = pct(cnt)
            print(f" {hg} - {ag}  : {p:5.1f}%  (Fair Odds: {fair_odds(p)})")

        print(f"\n--- 4. MATCH SCENARIO TREE (REAL-LIFE SCRIPTS) ---")
        routine_away = sum(1 for r in results if r["a_goals"] > r["h_goals"] and (r["a_goals"] - r["h_goals"]) <= 2 and r["a_reds"] == 0)
        stalemate_frust = sum(1 for r in results if r["h_goals"] == r["a_goals"] and (r["h_goals"] + r["a_goals"]) <= 2)
        chaos_swing = sum(1 for r in results if (r["h_reds"] + r["a_reds"] + r["penalties"]) > 0 and r["a_goals"] <= r["h_goals"])
        upset_clean = sum(1 for r in results if r["h_goals"] > r["a_goals"] and r["h_reds"] == 0)
        blowout = sum(1 for r in results if (r["h_goals"] + r["a_goals"]) >= 4 and abs(r["h_goals"] - r["a_goals"]) >= 2)

        print(f" Script A (Away Controlled Win):      {pct(routine_away):5.1f}%")
        print(f" Script B (Low-Block Draw / 0-0, 1-1): {pct(stalemate_frust):5.1f}%")
        print(f" Script C (Red Card / Penalty Swing):  {pct(chaos_swing):5.1f}%")
        print(f" Script D (Home Counter-Attack Upset): {pct(upset_clean):5.1f}%")
        print(f" Script E (High-Scoring Blowout 4+):   {pct(blowout):5.1f}%")
        print(f"{'='*72}\n")


if __name__ == "__main__":
    # EXAMPLE CALIBRATION: Hamburger SV vs. Bayern Munich (showing real-life adjustments)
    hsv_squad = [
        Player("Daniel Heuer Fernandes", "GK", "Starter", 73, 0.5, 95, 0.04),
        Player("Zakaria El Ouahdi", "DEF", "Starter", 73, 0.0, 94, 0.22),
        Player("Sebastiaan Bornauw", "DEF", "Starter", 74, -0.5, 94, 0.26),
        Player("Mario Vuskovic", "DEF", "Starter", 74, 0.0, 94, 0.24),
        Player("David Moller Wolfe", "DEF", "Starter", 73, 0.0, 94, 0.25),
        Player("Warmed Omari", "MID", "Starter", 72, 0.0, 94, 0.24),
        Player("Nicolas Capaldo", "MID", "Starter", 73, 0.5, 94, 0.34),
        Player("Martin Adeline", "MID", "Starter", 72, 0.0, 94, 0.18),
        Player("Albert Gronbaek", "MID", "Starter", 75, 1.0, 95, 0.16),
        Player("Patson Daka", "FWD", "Starter", 74, 0.5, 94, 0.15),
        Player("Alexander Rossing-Lelesiit", "FWD", "Starter", 72, 0.0, 92, 0.14),
        Player("Terem Moffi", "FWD", "Substitute", 74, 0.0, 93, 0.14),
        Player("Yussuf Poulsen", "FWD", "Substitute", 73, 0.0, 92, 0.18),
    ]

    bayern_squad = [
        Player("Jonas Urbig", "GK", "Starter", 76, 0.0, 95, 0.04),
        Player("Konrad Laimer", "DEF", "Starter", 80, -0.5, 88, 0.28),
        Player("Dayot Upamecano", "DEF", "Starter", 83, -1.0, 88, 0.30),
        Player("Kim Min-jae", "DEF", "Starter", 82, -0.5, 88, 0.24),
        Player("Josip Stanisic", "DEF", "Starter", 79, 0.0, 90, 0.18),
        Player("Joshua Kimmich", "MID", "Starter", 86, 0.0, 87, 0.26),
        Player("Aleksandar Pavlovic", "MID", "Starter", 81, 0.0, 89, 0.22),
        Player("Tom Bischof", "MID", "Starter", 76, 0.0, 92, 0.18),
        Player("Tim Binder", "FWD", "Starter", 71, -1.0, 93, 0.14),
        Player("Lennart Karl", "FWD", "Starter", 73, -1.0, 93, 0.14),
        Player("Nathaniel Brown", "FWD", "Starter", 76, -0.5, 91, 0.18, out_of_position=True),
        Player("Luis Diaz", "FWD", "Substitute", 84, 0.5, 90, 0.20),
        Player("Serge Gnabry", "FWD", "Substitute", 79, -1.0, 90, 0.14),
        Player("Jonathan Tah", "DEF", "Substitute", 83, 0.0, 93, 0.20),
    ]

    hsv = TeamInput(
        name="Hamburger SV",
        elo=1683,
        base_xg_for=1.12,
        base_xga_against=2.05,
        style="Low block",
        pressing="Medium",
        def_line="Low",
        set_piece="Average",
        rest_days=6,
        squad=hsv_squad,
        unavailable_starters=2,
    )

    bayern = TeamInput(
        name="Bayern Munich",
        elo=2041,
        base_xg_for=2.65,
        base_xga_against=0.95,
        style="Possession",
        pressing="High",
        def_line="High",
        set_piece="Strong",
        rest_days=3,
        squad=bayern_squad,
        unavailable_starters=3,  # Kane, Musiala, Olise out
    )

    ctx = MatchContext(
        league="Bundesliga",
        importance="Regular",
        referee_yellows_pg=4.4,
        referee_reds_pg=0.22,
        venue_factor=1.08,
        weather_chaos=1.05,
    )

    sim = V7RealMatchSimulator(hsv, bayern, ctx, sims=10000)
    sim.run()
