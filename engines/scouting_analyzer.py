"""Independent Human Scouting Report Analyzer & Prop Grader for NBA & NFL."""

from __future__ import annotations

import re
from typing import Any

from engines.probability_blend import blend_probabilities

# (regex, label, delta_toward_MORE, sports, stats_or_None, reason, caution_if_side)
TEXT_RULES: list[tuple[str, str, float, set[str], set[str] | None, str, str | None]] = [
    (
        r"\b(heavy wind|high wind|windy|winds?\b|\d+\s*mph|gusts?|blizzard|heavy rain|snow|pouring|storm)\b",
        "Severe Weather / Wind",
        -12.0,
        {"NFL"},
        {"PASS_YDS", "PASS_ATT", "COMP", "PASS_TD", "REC_YDS", "REC", "TARGETS"},
        "High wind or bad weather suppresses passing accuracy and deep attempts.",
        "MORE",
    ),
    (
        r"\b(heavy wind|high wind|windy|winds?\b|\d+\s*mph|snow|heavy rain)\b",
        "Weather Favors Run Game",
        +6.5,
        {"NFL"},
        {"RUSH_YDS", "CARRIES", "RUSH_REC"},
        "Bad weather shifts offensive play-calling toward rushing volume.",
        None,
    ),
    (
        r"\b(teammate out|star out|ruled out|is out|missing|without |primary option|usage bump|starting tonight|more minutes|heavy minutes)\b",
        "Usage / Opportunity Boost",
        +9.0,
        {"NBA", "NFL"},
        None,
        "Missing teammates or an expanded role increases expected touches and volume.",
        None,
    ),
    (
        r"\b(minutes? restriction|minute limit|limited snaps|snap count|pitch count|questionable|banged up|playing hurt|nursing|ankle|hamstring|rib injury|back spasm|knee)\b",
        "Injury / Minutes Restriction",
        -11.0,
        {"NBA", "NFL"},
        None,
        "Limited availability or playing through pain caps ceiling and late-game volume.",
        "MORE",
    ),
    (
        r"\b(teammate back|star active|returning tonight|full roster|crowded rotation|luka active|lebron active)\b",
        "Teammate Return (Usage Dip)",
        -7.0,
        {"NBA", "NFL"},
        None,
        "A key playmaker returning trims secondary usage and shot volume.",
        None,
    ),
    (
        r"\b(back[- ]to[- ]back|b2b|tired|fatigue|3 in 4|4 in 6|short rest|road trip)\b",
        "Fatigue / Rest Disadvantage",
        -7.5,
        {"NBA", "NFL"},
        None,
        "Tired legs and short rest drag down shooting efficiency and pace.",
        "MORE",
    ),
    (
        r"\b(blowout|double[- ]digit spread|bench risk|garbage time|big favorite|big underdog|10\+\s*point)\b",
        "Blowout / Game-Script Risk",
        -8.5,
        {"NBA", "NFL"},
        None,
        "A lopsided game script threatens 4th-quarter benching or abandoned play-calling.",
        "MORE",
    ),
    (
        r"\b(tough defense|elite defense|lockdown|rim protection|top[- ]?5 defense|slow pace|low total|grind|shadow corner)\b",
        "Tough Defensive Matchup",
        -7.5,
        {"NBA", "NFL"},
        None,
        "Strong opposing defense or slow pace limits clean scoring and yardage chances.",
        "MORE",
    ),
    (
        r"\b(weak defense|bad defense|fast pace|high total|shootout|revenge game|allows? the most|terrible defense|no rim protection)\b",
        "Favorable Matchup / Pace Up",
        +7.5,
        {"NBA", "NFL"},
        None,
        "Soft defensive matchup or high-tempo environment boosts production upside.",
        None,
    ),
]

FLAG_DELTAS_MORE: dict[str, tuple[float, str]] = {
    "Regression Spot": (-7.5, "Mean-reversion risk after unsustainable recent efficiency."),
    "Fatigue / B2B": (-7.0, "Short rest / back-to-back legs penalty."),
    "Star Teammate Active": (-6.5, "Shared usage with primary star available."),
    "Injury Usage Bump": (+8.5, "Expanded role due to teammate absence."),
    "Blowout Risk": (-8.0, "Late-game benching / script risk."),
    "Bad Weather / Wind": (-10.0, "Environmental drag on passing and efficiency."),
    "Pace / Matchup Boost": (+7.0, "High-tempo or weak-defense spot."),
}


def analyze_scouting_report(
    sport: str,
    stat: str,
    side: str,
    numbers_prob: float,
    notes: list[str] | None = None,
    flags: list[str] | None = None,
    numbers_weight: float = 0.60,
    manual_human_prob: float | None = None,
) -> dict[str, Any]:
    sp = sport.upper()
    st = stat.upper()
    active_side = "MORE" if side.upper() == "MORE" else "LESS"
    notes = [n.strip() for n in (notes or []) if n.strip()]
    flags = [f.strip() for f in (flags or []) if f.strip()]

    signals: list[dict[str, Any]] = []
    cautions: list[str] = []
    more_shift = 0.0
    matched_labels: set[str] = set()

    # 1. Score clicked scouting tags
    for fl in flags:
        if fl in FLAG_DELTAS_MORE:
            delta_more, reason = FLAG_DELTAS_MORE[fl]
            more_shift += delta_more
            side_delta = delta_more if active_side == "MORE" else -delta_more
            signals.append({
                "source": f"Tag: {fl}",
                "direction": "Favors MORE" if delta_more > 0 else "Favors LESS",
                "delta_selected": round(side_delta, 1),
                "reason": reason,
            })

    # 2. Parse free-text scouting notes
    for note in notes:
        low = note.lower()

        over_streak = (
            re.search(r"\b(over|cleared|hit|more).{0,25}\b(\d+)\s*(straight|in a row|last|games?|of)", low)
            or re.search(r"\blast\s*(\d+)\s*games?.{0,20}\b(over|hit|cleared)", low)
        )
        under_streak = (
            re.search(r"\b(under|missed|less|cold).{0,25}\b(\d+)\s*(straight|in a row|last|games?|of)", low)
            or re.search(r"\blast\s*(\d+)\s*games?.{0,20}\b(under|missed|less)", low)
        )

        if over_streak:
            nums = [int(x) for x in over_streak.groups() if x and x.isdigit()]
            streak_len = nums[0] if nums else 4
            delta_more = min(10.0, 4.0 + streak_len * 0.9)
            more_shift += delta_more
            side_delta = delta_more if active_side == "MORE" else -delta_more
            signals.append({
                "source": f'Note: "{note[:55]}"',
                "direction": "Favors MORE (Momentum)",
                "delta_selected": round(side_delta, 1),
                "reason": f"Sustained {streak_len}-game over streak detected in notes.",
            })
            if streak_len >= 5:
                cautions.append(
                    f"REGRESSION / LINE-INFLATION CAUTION: {streak_len}-game over streak noted — books often inflate hot streaks; verify line value before chasing MORE."
                )

        if under_streak:
            nums = [int(x) for x in under_streak.groups() if x and x.isdigit()]
            streak_len = nums[0] if nums else 4
            delta_more = -min(10.0, 4.0 + streak_len * 0.9)
            more_shift += delta_more
            side_delta = delta_more if active_side == "MORE" else -delta_more
            signals.append({
                "source": f'Note: "{note[:55]}"',
                "direction": "Favors LESS (Cold Trend)",
                "delta_selected": round(side_delta, 1),
                "reason": f"{streak_len}-game under trend detected in scouting notes.",
            })

        for pattern, label, delta_more, sports_set, stats_set, reason, caution_side in TEXT_RULES:
            if sp not in sports_set:
                continue
            if stats_set is not None and st not in stats_set:
                continue
            if label in matched_labels:
                continue
            if re.search(pattern, low):
                matched_labels.add(label)
                more_shift += delta_more
                side_delta = delta_more if active_side == "MORE" else -delta_more
                signals.append({
                    "source": label,
                    "direction": "Favors MORE" if delta_more > 0 else "Favors LESS",
                    "delta_selected": round(side_delta, 1),
                    "reason": reason,
                })
                if caution_side and caution_side == active_side:
                    cautions.append(
                        f"CONFLICT CAUTION: '{label}' works against {active_side} {st} — consider flipping sides or passing."
                    )

    # 3. Independent Human Probability (starts at neutral 50%, separate from Numbers)
    selected_shift = more_shift if active_side == "MORE" else -more_shift
    auto_human_prob = round(max(10.0, min(90.0, 50.0 + selected_shift)), 1)
    used_human_prob = (
        auto_human_prob
        if manual_human_prob is None
        else round(max(0.0, min(100.0, float(manual_human_prob))), 1)
    )

    blend = blend_probabilities(
        numbers_prob=numbers_prob,
        human_prob=used_human_prob,
        numbers_weight=numbers_weight,
        flags=flags,
    )

    # 4. Separate Caution Status & Prop Grade
    num_p = blend["numbers_prob"]
    hum_p = blend["human_prob"]
    blended_p = blend["blended_prob"]
    gap = blend["divergence_gap"]

    opposite_sides = (num_p >= 55.0 and hum_p <= 45.0) or (num_p <= 45.0 and hum_p >= 55.0)
    if opposite_sides:
        cautions.insert(
            0,
            f"DIRECT SPLIT ({gap}% GAP): Pure Numbers ({num_p}%) and Human Analyzer ({hum_p}%) point in opposite directions on {active_side}.",
        )
    elif gap >= 15.0:
        cautions.insert(
            0,
            f"DIVERGENCE CAUTION ({gap}% GAP): Numbers ({num_p}%) and Human ({hum_p}%) disagree — double-check before locking.",
        )

    if len(cautions) >= 2 or opposite_sides:
        caution_level = "HIGH_CAUTION"
        status_badge = "HIGH CAUTION — CONFLICTING SIGNALS"
        grade = "D / CAUTION"
    elif cautions:
        caution_level = "CAUTION"
        status_badge = "CAUTION — REVIEW SIGNALS"
        grade = "C (CAUTION)"
    elif blended_p >= 63.0 and num_p >= 58.0 and hum_p >= 56.0:
        caution_level = "ALIGNED"
        status_badge = "ALIGNED EDGE — NUMBERS & HUMAN AGREE"
        grade = "A+"
    elif blended_p >= 58.0 and num_p >= 54.0 and hum_p >= 54.0:
        caution_level = "ALIGNED"
        status_badge = "ALIGNED LEAN — SOLID AGREEMENT"
        grade = "A-"
    elif blended_p >= 54.0:
        caution_level = "NEUTRAL"
        status_badge = "MILD LEAN — MODERATE EDGE"
        grade = "B"
    else:
        caution_level = "NEUTRAL"
        status_badge = "NEUTRAL / PASS — NO STRONG EDGE"
        grade = "C / PASS"

    return {
        "side": active_side,
        "numbers_prob": num_p,
        "auto_human_prob": auto_human_prob,
        "human_prob": hum_p,
        "blended_prob": blended_p,
        "verdict": blend["verdict"],
        "grade": grade,
        "divergence_gap": gap,
        "caution_level": caution_level,
        "status_badge": status_badge,
        "cautions": cautions,
        "signals": signals,
        "notes_analyzed": len(notes),
    }