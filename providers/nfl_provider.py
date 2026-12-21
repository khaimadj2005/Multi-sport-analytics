"""Live NFL data provider (ESPN Web v3) with ALL 32 teams & 6-season H2H matchup history."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
CACHE_TTL = 180
MEM_CACHE: dict[str, tuple[float, Any]] = {}
PAST_SEASONS = [2025, 2024, 2023, 2022, 2021]

ALL_NFL_TEAMS: list[str] = [
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
    "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
    "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WSH",
]

TEAM_ALIASES: dict[str, str] = {
    "WAS": "WSH", "JAC": "JAX", "LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LV",
}

QUICK_GSIS_TO_NAME = {
    "00-0033873": "Patrick Mahomes",
    "00-0034857": "Josh Allen",
    "00-0037834": "Brock Purdy",
    "00-0039910": "Jayden Daniels",
    "00-0038134": "Kenneth Walker III",
    "00-0038542": "Bijan Robinson",
    "00-0039139": "Jahmyr Gibbs",
    "00-0032764": "Derrick Henry",
    "00-0038543": "Jaxon Smith-Njigba",
    "00-0036900": "Ja'Marr Chase",
    "00-0030506": "Travis Kelce",
    "00-0036970": "Kyle Pitts",
}


def _norm_team(abbr: str) -> str:
    code = str(abbr or "").strip().upper()
    return TEAM_ALIASES.get(code, code)


def _now_est() -> datetime:
    try:
        return datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=-5)))


def _to_int(val: Any) -> int:
    try:
        return int(float(str(val).replace(",", "").strip()))
    except (ValueError, TypeError):
        return 0


def _extract_espn_id(item: dict[str, Any]) -> str | None:
    uid = str(item.get("uid") or "")
    m = re.search(r"a:(\d+)", uid)
    if m:
        return m.group(1)
    web_link = str((item.get("link") or {}).get("web") or "")
    m = re.search(r"/id/(\d+)", web_link)
    if m:
        return m.group(1)
    raw_id = str(item.get("id") or "")
    return raw_id if raw_id.isdigit() else None


def search_nfl_players(query: str, limit: int = 12) -> list[dict[str, Any]]:
    term = query.strip()
    if not term:
        return []
    url = "https://site.web.api.espn.com/apis/search/v2"
    resp = requests.get(url, params={"query": term, "limit": 20}, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for block in data.get("results") or []:
        if block.get("type") != "player":
            continue
        for item in block.get("contents") or []:
            uid = str(item.get("uid") or "")
            sport = str(item.get("sport") or "").lower()
            sub = str(item.get("subtitle") or "")
            if "l:28" not in uid and not (sport == "football" and "ncaa" not in sub.lower() and "college" not in sub.lower()):
                continue
            eid = _extract_espn_id(item)
            if not eid or eid in seen:
                continue
            seen.add(eid)
            found.append({"id": eid, "name": str(item.get("displayName") or ""), "sub": sub or "NFL"})
            if len(found) >= limit:
                return found
    return found


def _resolve_espn_nfl_id(player_id: str) -> str:
    if player_id.isdigit():
        return player_id
    name = QUICK_GSIS_TO_NAME.get(player_id, player_id)
    hits = search_nfl_players(name, limit=5)
    if not hits:
        raise ValueError(f"Could not find live ESPN NFL profile for {name}")
    return hits[0]["id"]


def _fetch_nfl_profile(espn_id: str) -> dict[str, str]:
    url = f"https://site.web.api.espn.com/apis/common/v3/sports/football/nfl/athletes/{espn_id}"
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    ath = resp.json().get("athlete") or {}
    return {
        "id": espn_id,
        "name": str(ath.get("displayName") or f"NFL Player {espn_id}"),
        "team": _norm_team(str((ath.get("team") or {}).get("abbreviation") or "NFL")),
        "jersey": str(ath.get("jersey") or "--"),
        "position": str((ath.get("position") or {}).get("abbreviation") or "NFL"),
        "headshot": str((ath.get("headshot") or {}).get("href") or f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"),
    }


def _parse_date_est(raw: str) -> tuple[str, str]:
    if not raw:
        return "", ""
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        try:
            dt_est = dt.astimezone(ZoneInfo("America/New_York"))
        except Exception:
            dt_est = dt.astimezone(timezone(timedelta(hours=-5)))
        return dt_est.strftime("%b %d, %Y"), dt_est.strftime("%Y-%m-%d")
    except ValueError:
        return raw[:10], raw[:10]


def _parse_nfl_payload(payload: dict[str, Any], default_team: str, season_label: str) -> list[dict[str, Any]]:
    top_names = payload.get("names") or []
    events_meta = payload.get("events") or {}
    out: list[dict[str, Any]] = []

    for st in payload.get("seasonTypes") or []:
        if "preseason" in str(st.get("displayName") or "").lower():
            continue
        for cat in st.get("categories") or []:
            col_names = cat.get("names") or top_names
            for ev in cat.get("events") or []:
                eid = str(ev.get("eventId") or "")
                stats_arr = ev.get("stats") or []
                if not eid or not stats_arr:
                    continue
                sm = dict(zip(col_names, stats_arr))
                meta = events_meta.get(eid) or {}
                date_disp, sort_key = _parse_date_est(str(meta.get("gameDate") or ""))
                week_num = meta.get("week")
                label_date = f"Wk {week_num} ({date_disp[:6]})" if week_num else date_disp
                at_vs = str(meta.get("atVs") or "vs").strip()
                is_home = at_vs != "@"
                opp = _norm_team(str((meta.get("opponent") or {}).get("abbreviation") or "OPP"))
                tm = _norm_team(str((meta.get("team") or {}).get("abbreviation") or default_team))

                pass_yds = _to_int(sm.get("passingYards"))
                pass_att = _to_int(sm.get("passingAttempts"))
                comp = _to_int(sm.get("completions"))
                pass_td = _to_int(sm.get("passingTouchdowns"))
                rush_yds = _to_int(sm.get("rushingYards"))
                carries = _to_int(sm.get("rushingAttempts"))
                rec_yds = _to_int(sm.get("receivingYards"))
                recs = _to_int(sm.get("receptions"))
                targets = _to_int(sm.get("receivingTargets"))

                out.append({
                    "game_id": eid,
                    "_sort": sort_key,
                    "season": season_label,
                    "date": label_date,
                    "team": tm,
                    "opp": opp,
                    "matchup": f"{tm} {'vs.' if is_home else '@'} {opp}",
                    "is_home": is_home,
                    "wl": str(meta.get("gameResult") or "-"),
                    "min": 60.0,
                    "pass_yds": pass_yds,
                    "pass_att": pass_att,
                    "comp": comp,
                    "pass_td": pass_td,
                    "rush_yds": rush_yds,
                    "carries": carries,
                    "rec_yds": rec_yds,
                    "rec": recs,
                    "targets": targets,
                    "fga": pass_att + carries + targets,
                    "fg3a": targets,
                })
    return out


def _fetch_past_nfl_season(espn_id: str, season_year: int, default_team: str) -> list[dict[str, Any]]:
    disk = CACHE_DIR / f"nfl_espn_{espn_id}_{season_year}.json"
    if disk.exists():
        return json.loads(disk.read_text(encoding="utf-8"))
    try:
        url = f"https://site.web.api.espn.com/apis/common/v3/sports/football/nfl/athletes/{espn_id}/gamelog"
        resp = requests.get(url, params={"season": season_year}, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        rows = _parse_nfl_payload(resp.json(), default_team, str(season_year))
        disk.write_text(json.dumps(rows), encoding="utf-8")
        return rows
    except Exception:
        return []


def get_nfl_gamelog(player_id: str) -> dict[str, Any]:
    espn_id = _resolve_espn_nfl_id(player_id)
    now = time.time()
    cache_key = f"nfl_live_{espn_id}"

    if cache_key in MEM_CACHE and (now - MEM_CACHE[cache_key][0]) < CACHE_TTL:
        return MEM_CACHE[cache_key][1]

    profile = _fetch_nfl_profile(espn_id)
    url = f"https://site.web.api.espn.com/apis/common/v3/sports/football/nfl/athletes/{espn_id}/gamelog"
    resp = requests.get(url, headers=HEADERS, timeout=12)
    resp.raise_for_status()

    games_by_id: dict[str, dict[str, Any]] = {}
    for g in _parse_nfl_payload(resp.json(), profile["team"], "2026"):
        games_by_id[g["game_id"]] = g

    for yr in PAST_SEASONS:
        for g in _fetch_past_nfl_season(espn_id, yr, profile["team"]):
            if g["game_id"] not in games_by_id:
                games_by_id[g["game_id"]] = g

    games = sorted(games_by_id.values(), key=lambda g: g.get("_sort", ""), reverse=True)
    for g in games:
        g.pop("_sort", None)

    ts = _now_est().strftime("%I:%M %p %Z").lstrip("0")
    result = {
        "sport": "NFL",
        "player": profile,
        "source": f"Live ESPN NFL Box Scores (All 32 Teams · 6-Season H2H · Updated {ts})",
        "opponents": ALL_NFL_TEAMS,
        "games": games,
    }
    MEM_CACHE[cache_key] = (now, result)
    return result