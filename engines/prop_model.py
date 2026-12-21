"""Walk-forward Ridge Regression prop projection engine (NBA & NFL)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

STAT_FORMULAS = {
    # NBA
    "PRA": lambda df: df["pts"] + df["reb"] + df["ast"],
    "PTS": lambda df: df["pts"],
    "REB": lambda df: df["reb"],
    "AST": lambda df: df["ast"],
    "FG3M": lambda df: df["fg3m"],
    "PR": lambda df: df["pts"] + df["reb"],
    "PA": lambda df: df["pts"] + df["ast"],
    "RA": lambda df: df["reb"] + df["ast"],
    "FGA": lambda df: df["fga"],
    # NFL
    "PASS_YDS": lambda df: df["pass_yds"],
    "PASS_ATT": lambda df: df["pass_att"],
    "COMP": lambda df: df["comp"],
    "PASS_TD": lambda df: df["pass_td"],
    "RUSH_YDS": lambda df: df["rush_yds"],
    "CARRIES": lambda df: df["carries"],
    "REC_YDS": lambda df: df["rec_yds"],
    "REC": lambda df: df["rec"],
    "TARGETS": lambda df: df["targets"],
    "RUSH_REC": lambda df: df["rush_yds"] + df["rec_yds"],
}

FEATURE_COLS = [
    "stat_l3", "stat_l5", "stat_l10", "stat_exp",
    "min_l5", "fga_l5", "fg3a_l5", "is_home_int", "is_b2b",
]

FEATURE_LABELS = {
    "stat_l3": "L3 Form",
    "stat_l5": "L5 Avg",
    "stat_l10": "L10 Avg",
    "stat_exp": "Season Baseline",
    "min_l5": "L5 Minutes / Snaps",
    "fga_l5": "L5 Volume",
    "fg3a_l5": "L5 3PA / Targets",
    "is_home_int": "Home Split",
    "is_b2b": "Short Rest / B2B",
}


def _parse_date(val: str) -> pd.Timestamp:
    for fmt in ("%b %d, %Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.Timestamp(datetime.strptime(val.strip(), fmt))
        except ValueError:
            continue
    return pd.NaT


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def predict_prop(
    games: list[dict[str, Any]],
    stat: str = "PTS",
    line: float = 20.5,
    next_home: bool = True,
    next_b2b: bool = False,
) -> dict[str, Any]:
    if not games:
        return {"status": "insufficient_data", "projected_value": None, "prob_less": 50.0, "prob_more": 50.0}

    df = pd.DataFrame(games).copy()
    df["parsed_date"] = df["date"].apply(_parse_date)
    if df["parsed_date"].notna().all():
        df = df.sort_values(["parsed_date", "game_id"]).reset_index(drop=True)
    else:
        df = df.iloc[::-1].reset_index(drop=True)

    df = df[df["min"] > 0].reset_index(drop=True)
    if len(df) < 3:
        return {"status": "insufficient_data", "projected_value": None, "prob_less": 50.0, "prob_more": 50.0}

    stat = stat.upper()
    df["target"] = STAT_FORMULAS.get(stat, STAT_FORMULAS["PTS"])(df).astype(float)
    df["is_home_int"] = df["is_home"].astype(float)
    if df["parsed_date"].notna().all():
        diff_days = df["parsed_date"].diff().dt.days.fillna(3.0)
        df["is_b2b"] = (diff_days == 1).astype(float)
    else:
        df["is_b2b"] = 0.0

    # Lagged features so game t never leaks into its own prediction
    t_shift = df["target"].shift(1)
    df["stat_l3"] = t_shift.rolling(3, min_periods=1).mean()
    df["stat_l5"] = t_shift.rolling(5, min_periods=1).mean()
    df["stat_l10"] = t_shift.rolling(10, min_periods=1).mean()
    df["stat_exp"] = t_shift.expanding(min_periods=1).mean()
    df["min_l5"] = df["min"].astype(float).shift(1).rolling(5, min_periods=1).mean()
    df["fga_l5"] = df["fga"].astype(float).shift(1).rolling(5, min_periods=1).mean()
    df["fg3a_l5"] = df["fg3a"].astype(float).shift(1).rolling(5, min_periods=1).mean()

    l5_avg = float(df["target"].tail(5).mean())
    l10_avg = float(df["target"].tail(10).mean())
    season_avg = float(df["target"].mean())

    train_df = df.iloc[3:].dropna(subset=FEATURE_COLS + ["target"]).reset_index(drop=True)
    if len(train_df) < 10:
        proj = (0.5 * l5_avg + 0.3 * l10_avg + 0.2 * season_avg) * (0.96 if next_b2b else 1.0)
        sigma = max(float(df["target"].std(ddof=1)), 1.5)
        prob_less = _normal_cdf((line - proj) / sigma) * 100.0
        return {
            "status": "fallback_weighted",
            "model_type": "Weighted Rolling Baseline",
            "sample_size": len(df),
            "projected_value": round(proj, 2),
            "baseline_avg": round(l10_avg, 2),
            "edge_vs_line": round(proj - line, 2),
            "prob_less": round(prob_less, 1),
            "prob_more": round(100.0 - prob_less, 1),
            "model_mae": None,
            "baseline_mae": None,
            "residual_std": round(sigma, 2),
            "top_drivers": [{"feature": "L5 Form", "value": round(l5_avg, 1), "impact": "Primary"}],
        }

    X_all, y_all = train_df[FEATURE_COLS], train_df["target"].to_numpy()
    start_idx = max(8, len(train_df) // 2)
    wf_preds, wf_actuals, wf_base = [], [], []
    for i in range(start_idx, len(train_df)):
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
        pipe.fit(X_all.iloc[:i], y_all[:i])
        wf_preds.append(max(0.0, float(pipe.predict(X_all.iloc[[i]])[0])))
        wf_actuals.append(float(y_all[i]))
        wf_base.append(float(train_df["stat_exp"].iloc[i]))

    residuals = np.array(wf_actuals) - np.array(wf_preds)
    model_mae = float(np.mean(np.abs(residuals)))
    base_mae = float(np.mean(np.abs(np.array(wf_actuals) - np.array(wf_base))))

    final_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
    final_pipe.fit(X_all, y_all)

    next_X = pd.DataFrame([{
        "stat_l3": float(df["target"].tail(3).mean()),
        "stat_l5": l5_avg,
        "stat_l10": l10_avg,
        "stat_exp": season_avg,
        "min_l5": float(df["min"].tail(5).mean()),
        "fga_l5": float(df["fga"].tail(5).mean()),
        "fg3a_l5": float(df["fg3a"].tail(5).mean()),
        "is_home_int": 1.0 if next_home else 0.0,
        "is_b2b": 1.0 if next_b2b else 0.0,
    }], columns=FEATURE_COLS)

    raw_proj = max(0.0, float(final_pipe.predict(next_X)[0]))
    shrink = min(0.85, len(train_df) / 40.0)
    proj = shrink * raw_proj + (1.0 - shrink) * l10_avg
    sigma = max(float(np.std(residuals, ddof=1)) if len(residuals) >= 5 else float(df["target"].std(ddof=1)), 1.25)

    prob_less = _normal_cdf((line - proj) / sigma) * 100.0
    scaled_next = final_pipe.named_steps["scaler"].transform(next_X)[0]
    contribs = scaled_next * final_pipe.named_steps["ridge"].coef_

    drivers = sorted(
        [
            {
                "feature": FEATURE_LABELS[col],
                "value": round(float(val), 1),
                "impact": f"{'+' if c >= 0 else ''}{c:.2f}",
                "_abs": abs(float(c)),
            }
            for col, c, val in zip(FEATURE_COLS, contribs, next_X.iloc[0].to_list())
        ],
        key=lambda r: r["_abs"],
        reverse=True,
    )[:4]
    for d in drivers:
        d.pop("_abs", None)

    return {
        "status": "ok",
        "model_type": "Ridge Regression (Walk-Forward)",
        "sample_size": len(df),
        "backtest_games": len(wf_actuals),
        "projected_value": round(proj, 2),
        "baseline_avg": round(l10_avg, 2),
        "edge_vs_line": round(proj - line, 2),
        "prob_less": round(prob_less, 1),
        "prob_more": round(100.0 - prob_less, 1),
        "model_mae": round(model_mae, 2),
        "baseline_mae": round(base_mae, 2),
        "residual_std": round(sigma, 2),
        "top_drivers": drivers,
    }