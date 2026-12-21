"""Combines quantitative Numbers Probability with qualitative Human Probability."""

from __future__ import annotations

from typing import Any


def blend_probabilities(
    numbers_prob: float,
    human_prob: float,
    numbers_weight: float = 0.65,
    flags: list[str] | None = None,
) -> dict[str, Any]:
    num_p = max(0.0, min(100.0, float(numbers_prob)))
    hum_p = max(0.0, min(100.0, float(human_prob)))
    w = max(0.0, min(1.0, float(numbers_weight)))

    blended = round((w * num_p) + ((1.0 - w) * hum_p), 1)
    gap = round(abs(num_p - hum_p), 1)
    split_alert = gap >= 15.0

    if blended >= 60.0:
        verdict = "STRONG PLAY"
    elif blended >= 54.0:
        verdict = "LEAN PLAY"
    else:
        verdict = "PASS / FADE"

    return {
        "numbers_prob": round(num_p, 1),
        "human_prob": round(hum_p, 1),
        "numbers_weight": round(w, 2),
        "blended_prob": blended,
        "divergence_gap": gap,
        "split_alert": split_alert,
        "split_message": (
            f"Numbers vs. Eye-Test Split ({gap}% gap) — review tape before locking."
            if split_alert
            else "Numbers and Eye-Test aligned."
        ),
        "verdict": verdict,
        "flags": flags or [],
    }