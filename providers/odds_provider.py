"""Live PrizePicks & Sportsbook prop provider via The Odds API (team-filtered & cached)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)

EVENT_CACHE_TTL = 1500  # 25 minutes per game+market to preserve free credits
EVENTS_LIST_TTL = 600   # 10 minutes for free /events slate list
EVENTS_MEM: dict[str, tuple[float, list[dict[str, Any]]]] = {}
ODDS_MEM: dict[str, tuple[float, dict[str, Any]]] = {}

ODDS_API_MARKETS = {
    "NBA": {
        "PTS": "player_points",
        "REB": "player_rebounds",
        "AST": "player_assists",
        "PRA": "player_points_rebounds_assists",
        "FG3M": "player_threes",
        "PR": "player_points_rebounds",
        "PA": "player_points_assists",
        "RA": "player_rebounds_assists",
    },
    "NFL": {
        "PASS_YDS": "player_pass_yds",
        "PASS_ATT": "player_pass_attempts",
        "COMP": "player_pass_completions",
        "PASS_TD": "player_pass_tds",
        "RUSH_YDS": "player_rush_yds",
        "REC_YDS": "player_reception_yds",
        "REC": "player_receptions",
    },
}

NBA_TEAMS = {
    "ATL": "atlanta hawks", "BOS": "boston celtics", "BKN": "brooklyn nets", "BRK": "brooklyn nets",
    "CHA": "charlotte hornets", "CHI": "chicago bulls", "CLE": "cleveland cavaliers", "DAL": "dallas mavericks",
    "DEN": "denver nuggets", "DET": "detroit pistons", "GS": "golden state warriors", "GSW": "golden state warriors",
    "HOU": "houston rockets", "IND": "indiana pacers", "LAC": "los angeles clippers", "LAL": "los angeles lakers",
    "MEM": "memphis grizzlies", "MIA": "miami heat", "MIL": "milwaukee bucks", "MIN": "minnesota timberwolves",
    "NO": "new orleans pelicans", "NOP": "new orleans pelicans", "NY": "new york knicks", "NYK": "new york knicks",
    "OKC": "oklahoma city thunder", "ORL": "orlando magic", "PHI": "philadelphia 76ers", "PHX": "phoenix suns",
    "PHO": "phoenix suns", "POR": "portland trail blazers", "SAC": "sacramento kings", "SA": "san antonio spurs",
    "SAS": "san antonio spurs", "TOR": "toronto raptors", "UTAH": "utah jazz", "UTA": "utah jazz",
    "WSH": "washington wizards", "WAS": "washington wizards",
}

NFL_TEAMS = {
    "ARI": "arizona cardinals", "ATL": "atlanta falcons", "BAL": "baltimore ravens", "BUF": "buffalo bills",
    "CAR": "carolina panthers", "CHI": "chicago bears", "CIN": "cincinnati bengals", "CLE": "cleveland browns",
    "DAL": "dallas cowboys", "DEN": "denver broncos", "DET": "detroit lions", "GB": "green bay packers",
    "HOU": "houston texans", "IND": "indianapolis colts", "JAX": "jacksonville jaguars", "JAC": "jacksonville jaguars",
    "KC": "kansas city chiefs", "LV": "las vegas raiders", "LAC": "los angeles chargers", "LAR": "los angeles rams",
    "LA": "los angeles rams", "MIA": "miami dolphins", "MIN": "minnesota vikings", "NE": "new england patriots",
    "NO": "new orleans saints", "NYG": "new york giants", "NYJ": "new york jets", "PHI": "philadelphia eagles",
    "PIT": "pittsburgh steelers", "SF": "san francisco 49ers", "SEA": "seattle seahawks",
    "TB": "tampa bay buccaneers", "TEN": "tennessee titans", "WSH": "washington commanders", "WAS": "washington commanders",
}

BOOK_PRIORITY = {
    "prizepicks": 0,
    "underdog": 1,
    "draftkings": 2,
    "fanduel": 3,
    "betmgm": 4,
    "williamhill_us": 5,
    "espnbet": 6,
    "fanatics": 7,
    "pick6": 8,
}


def _norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _get_api_key() -> str:
    env_val = os.getenv("ODDS_API_KEY", "").strip()
    if env_val:
        return env_val
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "ODDS_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""


def _american_to_prob(price: int) -> float:
    return (-price) / (-price + 100.0) if price < 0 else 100.0 / (price + 100.0)


def _no_vig_probs(over_price: int | None, under_price: int | None) -> tuple[float | None, float | None]:
    if over_price is None or under_price is None:
        return None, None
    po = _american_to_prob(over_price)
    pu = _american_to_prob(under_price)
    tot = po + pu
    if tot <= 0:
        return None, None
    return round((po / tot) * 100.0, 1), round((pu / tot) * 100.0, 1)


def _get_sport_events(sport_slug: str, api_key: str) -> list[dict[str, Any]]:
    now = time.time()
    if sport_slug in EVENTS_MEM and (now - EVENTS_MEM[sport_slug][0]) < EVENTS_LIST_TTL:
        return EVENTS_MEM[sport_slug][1]

    resp = requests.get(
        f"https://api.the-odds-api.com/v4/sports/{sport_slug}/events",
        params={"apiKey": api_key},
        timeout=8,
    )
    resp.raise_for_status()
    evs = resp.json()
    if not isinstance(evs, list):
        return []
    EVENTS_MEM[sport_slug] = (now, evs)
    return evs


def _get_event_odds(sport_slug: str, event_id: str, mkt_key: str, api_key: str) -> tuple[dict[str, Any], str]:
    now = time.time()
    cache_key = f"{sport_slug}_{event_id}_{mkt_key}"

    if cache_key in ODDS_MEM and (now - ODDS_MEM[cache_key][0]) < EVENT_CACHE_TTL:
        return ODDS_MEM[cache_key][1], ""

    disk_file = CACHE_DIR / f"odds_{cache_key}.json"
    if disk_file.exists() and (now - disk_file.stat().st_mtime) < EVENT_CACHE_TTL:
        payload = json.loads(disk_file.read_text(encoding="utf-8"))
        ODDS_MEM[cache_key] = (now, payload)
        return payload, ""

    resp = requests.get(
        f"https://api.the-odds-api.com/v4/sports/{sport_slug}/events/{event_id}/odds",
        params={
            "apiKey": api_key,
            "regions": "us,us_dfs",
            "markets": mkt_key,
            "oddsFormat": "american",
        },
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    remaining = resp.headers.get("x-requests-remaining", "")

    ODDS_MEM[cache_key] = (now, payload)
    disk_file.write_text(json.dumps(payload), encoding="utf-8")
    return payload, remaining


def _find_team_event(evs: list[dict[str, Any]], sport: str, team_abbr: str) -> dict[str, Any] | None:
    if not team_abbr:
        return None
    full_name = (NBA_TEAMS if sport == "NBA" else NFL_TEAMS).get(team_abbr.upper(), "")
    if not full_name:
        return None
    for ev in evs:
        home = str(ev.get("home_team") or "").lower()
        away = str(ev.get("away_team") or "").lower()
        if full_name in home or full_name in away:
            return ev
    return None


def get_sportsbook_props(
    sport: str,
    player_name: str,
    stat: str,
    baseline_avg: float,
    team: str = "",
) -> dict[str, Any]:
    sport = sport.upper()
    stat = stat.upper()
    mkt_key = ODDS_API_MARKETS.get(sport, {}).get(stat)
    api_key = _get_api_key()

    if not api_key:
        est = max(0.5, round(baseline_avg * 2) / 2)
        if float(est).is_integer():
            est += 0.5
        return {
            "is_live": False,
            "mode": "No ODDS_API_KEY in .env yet (showing L10 estimate — add free key from the-odds-api.com)",
            "prizepicks_live_line": None,
            "books": [{"book": "L10 Estimate (Not Live Book)", "line": est, "odds": "Add .env key or type line", "is_pp": False}],
        }

    if not mkt_key:
        return {
            "is_live": False,
            "mode": f"{stat} is not a standard sportsbook prop market — type custom line above",
            "prizepicks_live_line": None,
            "books": [],
        }

    sport_slug = "basketball_nba" if sport == "NBA" else "americanfootball_nfl"
    try:
        evs = _get_sport_events(sport_slug, api_key)
        ev = _find_team_event(evs, sport, team)
        if not ev:
            return {
                "is_live": False,
                "mode": f"No upcoming {team or sport} game posted on sportsbooks right now",
                "prizepicks_live_line": None,
                "books": [],
            }

        payload, remaining = _get_event_odds(sport_slug, ev["id"], mkt_key, api_key)
        target_norm = _norm(player_name)
        last_name = _norm(player_name.split()[-1]) if player_name.strip() else ""

        books: list[dict[str, Any]] = []
        over_probs: list[float] = []
        under_probs: list[float] = []

        for bk in payload.get("bookmakers") or []:
            bk_key = str(bk.get("key") or "").lower()
            bk_title = str(bk.get("title") or bk_key)
            over_out, under_out = None, None

            for m in bk.get("markets") or []:
                for out in m.get("outcomes") or []:
                    desc = _norm(str(out.get("description") or ""))
                    if desc == target_norm or target_norm in desc or (len(last_name) >= 5 and desc.endswith(last_name)):
                        nm = str(out.get("name") or "").lower()
                        if nm == "over":
                            over_out = out
                        elif nm == "under":
                            under_out = out

            if over_out or under_out:
                pt = float((over_out or under_out).get("point") or 0)
                o_price = int(over_out["price"]) if over_out and over_out.get("price") is not None else None
                u_price = int(under_out["price"]) if under_out and under_out.get("price") is not None else None
                nv_o, nv_u = _no_vig_probs(o_price, u_price)

                if bk_key not in ("prizepicks", "underdog", "pick6") and nv_o is not None and nv_u is not None:
                    over_probs.append(nv_o)
                    under_probs.append(nv_u)

                parts = []
                if o_price is not None:
                    parts.append(f"O {o_price:+d}")
                if u_price is not None:
                    parts.append(f"U {u_price:+d}")
                odds_str = " / ".join(parts) if parts else "Standard"
                if nv_u is not None and bk_key not in ("prizepicks", "underdog", "pick6"):
                    odds_str += f" · Fair U {nv_u}%"

                books.append({
                    "book": bk_title,
                    "line": pt,
                    "odds": odds_str,
                    "is_pp": bk_key == "prizepicks",
                    "_prio": BOOK_PRIORITY.get(bk_key, 50),
                })

        books.sort(key=lambda b: (b["_prio"], b["book"]))
        for b in books:
            b.pop("_prio", None)

        if not books:
            return {
                "is_live": False,
                "mode": f"Game found ({ev.get('away_team')} @ {ev.get('home_team')}), but {player_name} {stat} line isn't posted yet",
                "prizepicks_live_line": None,
                "books": [],
            }

        pp_line = next((b["line"] for b in books if b["is_pp"]), books[0]["line"])
        fair_tag = ""
        if under_probs:
            avg_u = round(sum(under_probs) / len(under_probs), 1)
            avg_o = round(100.0 - avg_u, 1)
            fair_tag = f" · Market Fair: {avg_u}% Less / {avg_o}% More"
        cred_tag = f" · {remaining} credits left" if remaining else ""

        return {
            "is_live": True,
            "mode": f"Live Sportsbooks ({ev.get('away_team')} @ {ev.get('home_team')}){fair_tag}{cred_tag}",
            "prizepicks_live_line": pp_line,
            "books": books[:7],
        }
    except Exception as exc:
        return {
            "is_live": False,
            "mode": f"Sportsbook API error: {exc}",
            "prizepicks_live_line": None,
            "books": [],
        }