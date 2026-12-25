"""Live shifting odds, instant UFC card refresh & fight scouting report routes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, Field

from engines.ufc_matchup import analyze_ufc_matchup
from providers.live_odds_tracker import get_ufc_bout_live_odds, track_prop_line_shift
from providers.ufc_provider import get_fighter, get_ufc_catalog

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"


class UFCMatchupRequest(BaseModel):
    fighter_a: str
    fighter_b: str
    rounds: int = 3
    numbers_weight: float = 0.55
    human_prob_a: float | None = None
    flags_a: list[str] = Field(default_factory=list)
    flags_b: list[str] = Field(default_factory=list)
    notes_a: list[str] = Field(default_factory=list)
    notes_b: list[str] = Field(default_factory=list)
    force_odds: bool = False


class PropShiftRequest(BaseModel):
    sport: str
    player_name: str
    stat: str
    line: float


def _evaluate_ufc(
    fighter_a: str,
    fighter_b: str,
    rounds: int = 3,
    numbers_weight: float = 0.55,
    human_prob_a: float | None = None,
    flags_a: list[str] | None = None,
    flags_b: list[str] | None = None,
    notes_a: list[str] | None = None,
    notes_b: list[str] | None = None,
    force_odds: bool = False,
) -> dict[str, Any]:
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_a = pool.submit(get_fighter, fighter_a)
            f_b = pool.submit(get_fighter, fighter_b)
            fa, fb = f_a.result(), f_b.result()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    live_odds = get_ufc_bout_live_odds(fa["name"], fb["name"], force=force_odds)
    return analyze_ufc_matchup(
        fa=fa,
        fb=fb,
        rounds=rounds,
        human_prob_a=human_prob_a,
        numbers_weight=numbers_weight,
        flags_a=flags_a or [],
        flags_b=flags_b or [],
        notes_a=notes_a or [],
        notes_b=notes_b or [],
        live_odds=live_odds,
    )


def attach_live_upgrades(app: FastAPI) -> None:
    """Upgrades UFC routes and attaches live odds shift & refresh endpoints safely."""
    # Replace older UFC catalog & matchup handlers so the upgraded routes take priority
    app.router.routes[:] = [
        r for r in app.router.routes
        if getattr(r, "path", None) not in {"/api/ufc/catalog", "/api/ufc/matchup"}
    ]

    if not any(
        getattr(r, "path", None) == "/" and "HEAD" in (getattr(r, "methods", None) or set())
        for r in app.router.routes
    ):
        @app.head("/", include_in_schema=False)
        def health_head() -> Response:
            return Response(status_code=200)

    @app.get("/api/ufc/catalog")
    def ufc_catalog_live(refresh: bool = Query(False)) -> dict[str, Any]:
        return get_ufc_catalog(force_refresh=refresh)

    @app.get("/api/ufc/matchup")
    def ufc_matchup_get(
        fighter_a: str,
        fighter_b: str,
        rounds: int = 3,
        numbers_weight: float = 0.55,
        human_prob_a: float | None = None,
        flags_a: str = "",
        flags_b: str = "",
        force_odds: bool = False,
    ) -> dict[str, Any]:
        fa_list = [f.strip() for f in flags_a.split(",") if f.strip()]
        fb_list = [f.strip() for f in flags_b.split(",") if f.strip()]
        return _evaluate_ufc(
            fighter_a=fighter_a,
            fighter_b=fighter_b,
            rounds=rounds,
            numbers_weight=numbers_weight,
            human_prob_a=human_prob_a,
            flags_a=fa_list,
            flags_b=fb_list,
            force_odds=force_odds,
        )

    @app.post("/api/ufc/matchup")
    def ufc_matchup_post(body: UFCMatchupRequest) -> dict[str, Any]:
        return _evaluate_ufc(
            fighter_a=body.fighter_a,
            fighter_b=body.fighter_b,
            rounds=body.rounds,
            numbers_weight=body.numbers_weight,
            human_prob_a=body.human_prob_a,
            flags_a=body.flags_a,
            flags_b=body.flags_b,
            notes_a=body.notes_a,
            notes_b=body.notes_b,
            force_odds=body.force_odds,
        )

    @app.post("/api/props/track-shift")
    def prop_track_shift(body: PropShiftRequest) -> dict[str, Any]:
        return track_prop_line_shift(body.sport, body.player_name, body.stat, body.line)

    @app.post("/api/props/refresh-odds")
    def props_refresh_odds() -> dict[str, Any]:
        cleared = 0
        if CACHE_DIR.exists():
            for fp in CACHE_DIR.glob("odds_*.json"):
                try:
                    fp.unlink()
                    cleared += 1
                except OSError:
                    pass
        try:
            import providers.odds_provider as op

            for attr in dir(op):
                if "CACHE" in attr.upper():
                    obj = getattr(op, attr, None)
                    if isinstance(obj, dict):
                        obj.clear()
        except Exception:
            pass
        return {"ok": True, "cleared_files": cleared}