"""FastAPI server wiring the NBA/NFL Scouting Analyzer & UFC Matchup Grader."""

from __future__ import annotations

import inspect
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from engines.prop_model import predict_prop
from engines.scouting_analyzer import analyze_scouting_report
from engines.ufc_matchup import analyze_ufc_matchup
from providers.nba_provider import get_nba_gamelog, search_nba_players
from providers.nfl_provider import get_nfl_gamelog, search_nfl_players
from providers.odds_provider import get_sportsbook_props
from providers.ufc_provider import get_fighter, get_ufc_catalog, search_ufc

try:
    from providers.odds_provider import get_active_slate, get_game_prop_players
except ImportError:
    get_active_slate = None
    get_game_prop_players = None

try:
    from providers.ufc_provider import get_ufc_card_bouts
except ImportError:
    get_ufc_card_bouts = None

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Multi-Sport Prop Engine", version="3.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ScoutingAnalyzeRequest(BaseModel):
    sport: str
    stat: str
    side: str = "LESS"
    numbers_prob: float = 50.0
    notes: list[str] = []
    flags: list[str] = []
    numbers_weight: float = 0.60
    manual_human_prob: float | None = None


@app.get("/")
def serve_ui():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "live", "sports": ["NBA", "NFL", "UFC"]}


@app.get("/api/{sport}/active-board")
def active_board(sport: str):
    sp = sport.upper()
    if sp not in ("NBA", "NFL"):
        raise HTTPException(status_code=400, detail="Unsupported sport")
    if get_active_slate is None:
        return {"sport": sp, "has_odds_key": False, "games": []}
    return get_active_slate(sp)


@app.get("/api/{sport}/game-props/{odds_event_id}")
def game_props(sport: str, odds_event_id: str, stat: str = Query("PTS")):
    sp = sport.upper()
    if sp not in ("NBA", "NFL"):
        raise HTTPException(status_code=400, detail="Unsupported sport")
    if get_game_prop_players is None:
        return {"error": "Update providers/odds_provider.py to load game prop boards.", "players": []}
    return get_game_prop_players(sp, odds_event_id, stat)


@app.get("/api/{sport}/search")
def search_players(sport: str, q: str = Query("", min_length=1)):
    sp = sport.upper()
    if sp == "NBA":
        return search_nba_players(q)
    if sp == "NFL":
        return search_nfl_players(q)
    raise HTTPException(status_code=400, detail="Unsupported sport")


@app.get("/api/{sport}/player/{player_id}/gamelog")
def player_gamelog(sport: str, player_id: str):
    sp = sport.upper()
    try:
        if sp == "NBA":
            return get_nba_gamelog(int(player_id))
        if sp == "NFL":
            return get_nfl_gamelog(player_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail="Unsupported sport")


@app.get("/api/{sport}/player/{player_id}/predict")
def player_predict(
    sport: str,
    player_id: str,
    stat: str = Query("PTS"),
    line: float = Query(20.5, ge=0.0),
    side: str = Query("LESS"),
    next_home: bool = Query(True),
    next_b2b: bool = Query(False),
):
    sp = sport.upper()
    data = get_nba_gamelog(int(player_id)) if sp == "NBA" else get_nfl_gamelog(player_id)
    ml = predict_prop(data["games"], stat=stat, line=line, next_home=next_home, next_b2b=next_b2b)
    active_side = "MORE" if side.upper() == "MORE" else "LESS"
    num_prob = ml["prob_more"] if active_side == "MORE" else ml["prob_less"]

    sig = inspect.signature(get_sportsbook_props)
    if "team" in sig.parameters:
        books = get_sportsbook_props(
            sport=sp,
            player_name=data["player"]["name"],
            stat=stat,
            baseline_avg=ml.get("baseline_avg") or line,
            team=data["player"].get("team", ""),
        )
    else:
        books = get_sportsbook_props(sp, data["player"]["name"], stat, ml.get("baseline_avg") or line)

    return {
        "player": data["player"],
        "stat": stat.upper(),
        "line": line,
        "side": active_side,
        "numbers_prob": num_prob,
        "ml": ml,
        "sportsbooks": books,
    }


@app.post("/api/analyze-scouting")
def run_scouting_analyzer(req: ScoutingAnalyzeRequest):
    return analyze_scouting_report(
        sport=req.sport,
        stat=req.stat,
        side=req.side,
        numbers_prob=req.numbers_prob,
        notes=req.notes,
        flags=req.flags,
        numbers_weight=req.numbers_weight,
        manual_human_prob=req.manual_human_prob,
    )


@app.get("/api/ufc/catalog")
def ufc_catalog():
    return get_ufc_catalog()


@app.get("/api/ufc/card/{event_id}")
def ufc_card_details(event_id: str):
    if get_ufc_card_bouts is not None:
        try:
            return get_ufc_card_bouts(event_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    for c in get_ufc_catalog().get("cards", []):
        if c.get("id") == event_id:
            return c
    raise HTTPException(status_code=404, detail="UFC card not found")


@app.get("/api/ufc/search")
def ufc_search(q: str = Query("", min_length=1)):
    return search_ufc(q)


@app.get("/api/ufc/matchup")
def ufc_matchup(
    fighter_a: str = Query(...),
    fighter_b: str = Query(...),
    rounds: int = Query(3, ge=3, le=5),
    human_prob_a: float | None = Query(None, ge=0.0, le=100.0),
    numbers_weight: float = Query(0.55, ge=0.0, le=1.0),
    flags_a: str = Query(""),
    flags_b: str = Query(""),
):
    try:
        fa, fb = get_fighter(fighter_a), get_fighter(fighter_b)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    fa_list = [f.strip() for f in flags_a.split(",") if f.strip()]
    fb_list = [f.strip() for f in flags_b.split(",") if f.strip()]
    return analyze_ufc_matchup(
        fa,
        fb,
        rounds=rounds,
        human_prob_a=human_prob_a,
        numbers_weight=numbers_weight,
        flags_a=fa_list,
        flags_b=fb_list,
    )
from live_upgrades import attach_live_upgrades
attach_live_upgrades(app)
