"""UFC Matchup Grader: Live ESPN Tale of the Tape + NLP Scouting Reports + Live Odds."""

from __future__ import annotations

import math
import re
from typing import Any

from engines.probability_blend import blend_probabilities

TAPE_FLAG_WEIGHTS: dict[str, float] = {
    "Long Layoff / Ring Rust": -10.0,
    "Aging / Speed Drop": -7.5,
    "Chin / Damage Mileage": -6.5,
    "Cardio / Weight-Cut Risk": -5.5,
    "Style Nightmare": -6.0,
    "Active / Sharp Rhythm": +8.0,
    "Wrestling / Grappling Edge": +6.5,
    "Power / KO Upside": +5.0,
    "Elite Camp / Fight IQ": +4.0,
}

# Ordered fight-IQ rules for free-text scouting reports (patterns, delta %, label, reason)
FIGHT_NOTE_RULES: list[tuple[list[str], float, str, str]] = [
    (
        ["rumored injury", "rumoured injury", "injured", "injury", "staph", "torn ", "broken ", "hurt ", "banged up", "compromised", "surgery", "rib ", "knee ", "hand issue"],
        -8.5,
        "Injury / Health Red Flag",
        "Physical compromise or rumored injury materially raises finish/fade risk.",
    ),
    (
        ["short notice", "late replacement", "2 weeks notice", "week notice", "no full camp"],
        -7.0,
        "Short Notice / Limited Camp",
        "Truncated fight camp impacts game-planning, weight cut, and late-round cardio.",
    ),
    (
        ["missed weight", "rough weight cut", "bad weight cut", "drained", "depleted", "sunken", "rough weigh"],
        -6.5,
        "Weight-Cut / Durability Risk",
        "Severe weight cut hurts chin durability and cardio recovery.",
    ),
    (
        ["bad body language", "nervous", "shook", "intimidated", "tense at press", "off at press", "looks flat", "unfocused", "awkward body language", "shaky"],
        -5.5,
        "Negative Press / Weigh-In Body Language",
        "Visible stress or flat demeanor during fight week signals mental/physical red flag.",
    ),
    (
        ["confident body language", "calm at press", "relaxed at press", "locked in", "composed", "great body language", "good body language", "sharp at weigh", "looks great", "great camp", "dialed in"],
        +4.0,
        "Sharp Fight-Week Presence / Camp",
        "Calm, confident fight-week demeanor and clean camp preparation.",
    ),
    (
        ["more technical striker", "technical striker", "striking advantage", "better striker", "cleaner boxing", "sharper boxing", "kickboxing advantage", "faster hands", "speed advantage", "better footwork", "outstrike", "crisp jab"],
        +6.0,
        "Technical Striking Advantage",
        "Superior striking craft, speed, or footwork expected to control stand-up exchanges.",
    ),
    (
        ["wrestling advantage", "grappling advantage", "better wrestler", "better grappler", "bjj advantage", "submission threat", "chain wrestling", "takedown advantage", "ground game"],
        +6.0,
        "Wrestling / Grappling Advantage",
        "Control time and takedown/submission threat can neutralize opponent's rhythm.",
    ),
    (
        ["ko power", "power advantage", "touch of death", "heavy hands", "size advantage", "bigger fighter", "reach advantage", "cardio advantage", "better gas tank", "pressure fighter"],
        +4.5,
        "Physical / Power / Cardio Edge",
        "Physical or output edge creates fight-ending upside or late-round separation.",
    ),
    (
        ["chinny", "cracked chin", "been ko", "gasses", "gas tank issue", "cardio issue", "fades late", "ring rust", "long layoff", "aging", "slowed down", "washed", "bad defense", "hittable"],
        -6.5,
        "Durability / Cardio / Form Concern",
        "Tape shows fading output, defensive openings, or declining athletic durability.",
    ),
]


def parse_ufc_scouting_notes(notes: list[str] | None, fighter_name: str) -> tuple[float, list[dict[str, Any]]]:
    """Parses free-text scouting notes into scored signals + total % adjustment for one fighter."""
    if not notes:
        return 0.0, []

    signals: list[dict[str, Any]] = []
    total = 0.0

    for raw in notes:
        txt = str(raw or "").strip()
        if not txt:
            continue
        low = txt.lower()
        matched_any = False

        for keywords, delta, label, reason in FIGHT_NOTE_RULES:
            if any(kw in low for kw in keywords):
                matched_any = True
                total += delta
                signals.append({
                    "fighter": fighter_name,
                    "note": txt,
                    "category": label,
                    "delta": delta,
                    "reason": reason,
                })

        # Handle bare "body language" / "press conference" notes without an explicit positive/negative adjective
        if not matched_any and ("body language" in low or "press conference" in low or "faceoff" in low or "face-off" in low):
            delta = -3.5
            total += delta
            signals.append({
                "fighter": fighter_name,
                "note": txt,
                "category": "Fight-Week Body Language Flag",
                "delta": delta,
                "reason": "Flagged fight-week body language as a caution (add 'confident' or 'nervous' to tune direction).",
            })
        elif not matched_any and any(w in low for w in ("advantage", "edge", "better", "cleaner", "stronger", "dominant")):
            delta = +3.5
            total += delta
            signals.append({
                "fighter": fighter_name,
                "note": txt,
                "category": "General Matchup Edge",
                "delta": delta,
                "reason": "Positive qualitative matchup edge noted by scout.",
            })
        elif not matched_any and any(w in low for w in ("concern", "risk", "weak", "struggles", "vulnerable", "bad ", "issue", "problem")):
            delta = -4.0
            total += delta
            signals.append({
                "fighter": fighter_name,
                "note": txt,
                "category": "General Risk / Vulnerability",
                "delta": delta,
                "reason": "Qualitative red flag noted by scout.",
            })

    capped = round(max(-22.0, min(22.0, total)), 1)
    return capped, signals


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _height_to_inches(val: Any) -> int:
    s = str(val or "").strip()
    m = re.search(r"(\d+)\s*'\s*(\d+)", s)
    if m:
        return int(m.group(1)) * 12 + int(m.group(2))
    m2 = re.search(r"\d+", s)
    return int(m2.group(0)) if m2 else 0


def _weight_to_lbs(val: Any) -> int:
    m = re.search(r"\d+", str(val or ""))
    return int(m.group(0)) if m else 0


def _auto_context_delta(fa: dict[str, Any], fb: dict[str, Any]) -> tuple[float, list[dict[str, str]]]:
    m_a = float(fa.get("months_inactive", 6))
    m_b = float(fb.get("months_inactive", 6))
    age_a = int(fa.get("age") or 30)
    age_b = int(fb.get("age") or 30)

    rust_a = min(16.0, max(0.0, (m_a - 12.0) * 0.45))
    rust_b = min(16.0, max(0.0, (m_b - 12.0) * 0.45))
    rust_edge_a = round(rust_b - rust_a, 1)

    age_pen_a = max(0.0, (age_a - 35) * 1.8)
    age_pen_b = max(0.0, (age_b - 35) * 1.8)
    age_edge_a = round(age_pen_b - age_pen_a, 1)

    rows = [
        {
            "factor": "Cage Activity / Ring Rust",
            "numbers_view": "Ignored by career averages",
            "human_view": f"{fa['name']}: {int(m_a)} mos inactive vs. {fb['name']}: {int(m_b)} mos inactive",
            "edge": (
                f"{fa['name']} ({rust_edge_a:+.1f}%)" if rust_edge_a > 1.5
                else (f"{fb['name']} ({-rust_edge_a:+.1f}%)" if rust_edge_a < -1.5 else "Even")
            ),
            "winner": "a" if rust_edge_a > 1.5 else ("b" if rust_edge_a < -1.5 else "even"),
        },
        {
            "factor": "Age & Athletic Prime Curve",
            "numbers_view": f"Age {age_a} vs. Age {age_b}",
            "human_view": "Post-36 reflex/speed drop-off vs. prime durability",
            "edge": (
                f"{fa['name']} ({age_edge_a:+.1f}%)" if age_edge_a > 1.5
                else (f"{fb['name']} ({-age_edge_a:+.1f}%)" if age_edge_a < -1.5 else "Even")
            ),
            "winner": "a" if age_edge_a > 1.5 else ("b" if age_edge_a < -1.5 else "even"),
        },
    ]
    return round(rust_edge_a + age_edge_a, 1), rows


def analyze_ufc_matchup(
    fa: dict[str, Any],
    fb: dict[str, Any],
    rounds: int = 3,
    human_prob_a: float | None = None,
    numbers_weight: float = 0.55,
    flags_a: list[str] | None = None,
    flags_b: list[str] | None = None,
    notes_a: list[str] | None = None,
    notes_b: list[str] | None = None,
    live_odds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    flags_a = flags_a or []
    flags_b = flags_b or []

    # 1. PURE NUMBERS MODEL
    slpm_a, slpm_b = float(fa.get("slpm") or 0), float(fb.get("slpm") or 0)
    sapm_a, sapm_b = float(fa.get("sapm") or 0), float(fb.get("sapm") or 0)
    acc_a, acc_b = float(fa.get("str_acc") or 0), float(fb.get("str_acc") or 0)
    def_a, def_b = float(fa.get("str_def") or 0), float(fb.get("str_def") or 0)
    td_a, td_b = float(fa.get("td_avg") or 0), float(fb.get("td_avg") or 0)
    td_acc_a, td_acc_b = float(fa.get("td_acc") or 0), float(fb.get("td_acc") or 0)
    td_def_a, td_def_b = float(fa.get("td_def") or 0), float(fb.get("td_def") or 0)
    sub_a, sub_b = float(fa.get("sub_avg") or 0), float(fb.get("sub_avg") or 0)

    str_diff = ((slpm_a - sapm_a) - (slpm_b - sapm_b)) if (sapm_a > 0 and sapm_b > 0) else (slpm_a - slpm_b)
    acc_diff = (acc_a - acc_b) / 10.0 if (acc_a > 0 and acc_b > 0) else 0.0
    def_diff = (def_a - def_b) / 10.0 if (def_a > 0 and def_b > 0) else 0.0
    td_diff = (td_a - td_b) * 0.40 + (((td_acc_a - td_acc_b) / 25.0) if (td_acc_a > 0 and td_acc_b > 0) else 0.0)
    if td_def_a > 0 and td_def_b > 0:
        td_diff += (td_def_a - td_def_b) / 25.0
    sub_diff = (sub_a - sub_b) * 0.30

    reach_a, reach_b = int(fa.get("reach") or 0), int(fb.get("reach") or 0)
    reach_diff = ((reach_a - reach_b) * 0.06) if (reach_a > 0 and reach_b > 0) else 0.0
    h_in_a, h_in_b = _height_to_inches(fa.get("height")), _height_to_inches(fb.get("height"))
    height_diff = ((h_in_a - h_in_b) * 0.04) if (h_in_a > 0 and h_in_b > 0) else 0.0

    logit = (0.34 * str_diff) + (0.24 * acc_diff) + (0.20 * def_diff) + (0.28 * td_diff) + sub_diff + reach_diff + height_diff
    prob_a = round(_sigmoid(logit) * 100.0, 1)
    prob_b = round(100.0 - prob_a, 1)

    # 2. HUMAN / SCOUTING REPORT MODEL (Context + Tags + Free-Text Reports)
    auto_delta_a, context_rows = _auto_context_delta(fa, fb)
    tape_delta_a = sum(TAPE_FLAG_WEIGHTS.get(f, 0.0) for f in flags_a)
    tape_delta_b = sum(TAPE_FLAG_WEIGHTS.get(f, 0.0) for f in flags_b)
    net_tape_a = round(tape_delta_a - tape_delta_b, 1)

    notes_delta_a, signals_a = parse_ufc_scouting_notes(notes_a, fa["name"])
    notes_delta_b, signals_b = parse_ufc_scouting_notes(notes_b, fb["name"])
    net_notes_a = round(notes_delta_a - notes_delta_b, 1)

    suggested_human_a = round(max(5.0, min(95.0, prob_a + auto_delta_a + net_tape_a + net_notes_a)), 1)
    used_human_a = suggested_human_a if human_prob_a is None else max(0.0, min(100.0, float(human_prob_a)))
    used_human_b = round(100.0 - used_human_a, 1)

    blend_a = blend_probabilities(
        numbers_prob=prob_a,
        human_prob=used_human_a,
        numbers_weight=numbers_weight,
        flags=flags_a + flags_b,
    )
    blended_prob_b = round(100.0 - blend_a["blended_prob"], 1)

    # 3. MATCHUP GRADER
    gap = blend_a["divergence_gap"]
    opposite = (prob_a >= 54.0 and used_human_a <= 46.0) or (prob_a <= 46.0 and used_human_a >= 54.0)
    fav_name = fa["name"] if blend_a["blended_prob"] >= 50.0 else fb["name"]
    fav_blended = max(blend_a["blended_prob"], blended_prob_b)
    num_fav = fa["name"] if prob_a >= 50.0 else fb["name"]
    hum_fav = fa["name"] if used_human_a >= 50.0 else fb["name"]

    if opposite:
        matchup_grade, grade_level = "SPLIT — CAUTION", "HIGH_CAUTION"
        grade_reason = f"Direct clash ({gap}% gap): Numbers back {num_fav}, but Scouting Reports & Tape flip to {hum_fav}."
    elif gap >= 15.0:
        matchup_grade, grade_level = "B- (DIVERGENT)", "CAUTION"
        grade_reason = f"Both lean {fav_name}, but a {gap}% gap separates career stats from current tape & notes."
    elif fav_blended >= 64.0:
        matchup_grade, grade_level = "A+ STRONG EDGE", "ALIGNED"
        grade_reason = f"Strong alignment on {fav_name} ({fav_blended}%) across Numbers and Scouting Reports."
    elif fav_blended >= 57.0:
        matchup_grade, grade_level = "A- SOLID LEAN", "ALIGNED"
        grade_reason = f"Numbers and Human scouting agree cleanly on {fav_name} ({fav_blended}%)."
    else:
        matchup_grade, grade_level = "C / TOSS-UP", "NEUTRAL"
        grade_reason = f"Close fight ({fav_name} {fav_blended}%) — pass or target round/strike props instead."

    # 4. NUMBERS VS HUMAN VS LIVE MARKET COMPARISON
    str_winner = "a" if (str_diff + acc_diff * 0.5) > 0.25 else ("b" if (str_diff + acc_diff * 0.5) < -0.25 else "even")
    grp_winner = "a" if td_diff > 0.2 else ("b" if td_diff < -0.2 else "even")
    total_human_edge_a = round(net_tape_a + net_notes_a, 1)

    comparison = [
        {
            "factor": "Career Striking Efficiency",
            "numbers_view": f"{fa['name']} ({slpm_a:.2f} SLpM, {acc_a:.1f}% acc) vs. {fb['name']} ({slpm_b:.2f} SLpM, {acc_b:.1f}% acc)",
            "human_view": "Career averages lag behind recent wars or technical evolution",
            "edge": fa["name"] if str_winner == "a" else (fb["name"] if str_winner == "b" else "Even"),
            "winner": str_winner,
        },
        {
            "factor": "Wrestling & Submissions",
            "numbers_view": f"{td_a:.2f} TD/15m ({td_acc_a:.1f}% acc, {sub_a:.2f} sub) vs. {td_b:.2f} TD/15m ({td_acc_b:.1f}% acc, {sub_b:.2f} sub)",
            "human_view": "Check tape for chain wrestling & cardio drain",
            "edge": fa["name"] if grp_winner == "a" else (fb["name"] if grp_winner == "b" else "Even"),
            "winner": grp_winner,
        },
        *context_rows,
        {
            "factor": "Typed Scouting Reports & Tape Tags",
            "numbers_view": "Not captured in statistical databases",
            "human_view": f"{fa['name']}: {len(signals_a)} report signal(s) ({notes_delta_a:+.1f}%) | {fb['name']}: {len(signals_b)} report signal(s) ({notes_delta_b:+.1f}%)",
            "edge": (
                f"{fa['name']} ({total_human_edge_a:+.1f}%)" if total_human_edge_a > 0
                else (f"{fb['name']} ({-total_human_edge_a:+.1f}%)" if total_human_edge_a < 0 else "Neutral")
            ),
            "winner": "a" if total_human_edge_a > 0 else ("b" if total_human_edge_a < 0 else "even"),
        },
    ]

    if live_odds and live_odds.get("available"):
        mkt_a = float(live_odds["fair_prob_a"])
        edge_vs_mkt = round(blend_a["blended_prob"] - mkt_a, 1)
        val_txt = (
            f"Value on {fa['name']} ({edge_vs_mkt:+.1f}% vs mkt)" if edge_vs_mkt >= 3.0
            else (f"Value on {fb['name']} ({-edge_vs_mkt:+.1f}% vs mkt)" if edge_vs_mkt <= -3.0 else "In line with market")
        )
        comparison.append({
            "factor": "Live Sportsbook Odds & Movement",
            "numbers_view": f"{fa['name']} {live_odds['shift_a_text']} ({mkt_a}% no-vig) vs. {fb['name']} {live_odds['shift_b_text']}",
            "human_view": live_odds.get("steam_summary") or "Tracking live shifts",
            "edge": val_txt,
            "winner": "a" if edge_vs_mkt >= 3.0 else ("b" if edge_vs_mkt <= -3.0 else "even"),
        })

    exp_mins = round(min(rounds * 5.0, rounds * 3.85), 1)
    def_adj_b = 1.0 - ((def_b - 50.0) / 200.0) if def_b > 0 else 1.0
    def_adj_a = 1.0 - ((def_a - 50.0) / 200.0) if def_a > 0 else 1.0
    proj_sig_a = round(slpm_a * exp_mins * def_adj_b, 1) if slpm_a > 0 else 0.0
    proj_sig_b = round(slpm_b * exp_mins * def_adj_a, 1) if slpm_b > 0 else 0.0

    def fmt_num(v: float, suffix: str = "") -> str:
        return f"{v:.2f}{suffix}" if v > 0 else "--"

    tape = [
        {"metric": "HEIGHT", "a": h_in_a, "b": h_in_b, "a_disp": fa.get("height") or "--", "b_disp": fb.get("height") or "--", "better": "high"},
        {"metric": "WEIGHT", "a": _weight_to_lbs(fa.get("weight")), "b": _weight_to_lbs(fb.get("weight")), "a_disp": fa.get("weight") or "--", "b_disp": fb.get("weight") or "--", "better": "none"},
        {"metric": "AGE", "a": fa.get("age") or 0, "b": fb.get("age") or 0, "a_disp": str(fa["age"]) if fa.get("age") else "--", "b_disp": str(fb["age"]) if fb.get("age") else "--", "better": "low"},
        {"metric": "REACH", "a": reach_a, "b": reach_b, "a_disp": f'{reach_a}"' if reach_a else "--", "b_disp": f'{reach_b}"' if reach_b else "--", "better": "high"},
        {"metric": "STANCE", "a": 0, "b": 0, "a_disp": fa.get("stance") or "--", "b_disp": fb.get("stance") or "--", "better": "none"},
        {"metric": "SIG STR LPM", "a": slpm_a, "b": slpm_b, "a_disp": fmt_num(slpm_a), "b_disp": fmt_num(slpm_b), "better": "high"},
        {"metric": "SIG STR ACC", "a": acc_a, "b": acc_b, "a_disp": fmt_num(acc_a, "%"), "b_disp": fmt_num(acc_b, "%"), "better": "high"},
        {"metric": "TD AVG", "a": td_a, "b": td_b, "a_disp": fmt_num(td_a), "b_disp": fmt_num(td_b), "better": "high"},
        {"metric": "TD ACC", "a": td_acc_a, "b": td_acc_b, "a_disp": fmt_num(td_acc_a, "%"), "b_disp": fmt_num(td_acc_b, "%"), "better": "high"},
        {"metric": "SUB AVG", "a": sub_a, "b": sub_b, "a_disp": fmt_num(sub_a), "b_disp": fmt_num(sub_b), "better": "high"},
        {"metric": "MONTHS OUT OF CAGE", "a": fa.get("months_inactive", 6), "b": fb.get("months_inactive", 6), "a_disp": str(fa.get("months_inactive", 6)), "b_disp": str(fb.get("months_inactive", 6)), "better": "low"},
    ]

    return {
        "fighter_a": fa,
        "fighter_b": fb,
        "rounds": rounds,
        "numbers_prob_a": prob_a,
        "numbers_prob_b": prob_b,
        "suggested_human_a": suggested_human_a,
        "suggested_human_b": round(100.0 - suggested_human_a, 1),
        "human_prob_a": round(used_human_a, 1),
        "human_prob_b": used_human_b,
        "blend_a": blend_a,
        "blended_prob_b": blended_prob_b,
        "matchup_grade": matchup_grade,
        "grade_level": grade_level,
        "grade_reason": grade_reason,
        "fav_name": fav_name,
        "fav_blended": fav_blended,
        "comparison": comparison,
        "scouting_signals_a": signals_a,
        "scouting_signals_b": signals_b,
        "live_odds": live_odds or {"available": False},
        "projected_props": {
            "expected_fight_mins": exp_mins,
            "fighter_a_sig_strikes": proj_sig_a,
            "fighter_b_sig_strikes": proj_sig_b,
        },
        "tape": tape,
        "flag_weights": TAPE_FLAG_WEIGHTS,
    }