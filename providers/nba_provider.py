"""Live NBA data provider (ESPN Web v3) with multi-season H2H history & EST timestamps."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
from nba_api.stats.static import players as nba_static_players

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
CACHE_TTL = 180
MEM_CACHE: dict[str, tuple[float, Any]] = {}
ALL_NBA_STATIC = nba_static_players.get_players()
PAST_SEASONS = [2026, 2025]  # 2025-26 and 2024-25 for deep Player vs. Team history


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


def _to_float(val: Any) -> float:
    try:
        return round(float(str(val).replace(",", "").strip()), 1)
    except (ValueError, TypeError):
        return 0.0


def _split_made_att(val: Any) -> tuple[int, int]:
    text = str(val or "").strip()
    if "-" in text:
        parts = text.split("-", 1)
        return _to_int(parts[0]), _to_int(parts[1])
    return 0, 0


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


def _espn_search_nba(query: str, limit: int = 12) -> list[dict[str, Any]]:
    url = "https://site.web.api.espn.com/apis/search/v2"
    resp = requests.get(url, params={"query": query, "limit": 20}, headers=HEADERS, timeout=10)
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
            if "l:46" not in uid and not (sport == "basketball" and "wnba" not in sub.lower() and "ncaa" not in sub.lower()):
                continue
            eid = _extract_espn_id(item)
            if not eid or eid in seen:
                continue
            seen.add(eid)
            found.append({"id": eid, "name": str(item.get("displayName") or ""), "sub": sub or "NBA"})
            if len(found) >= limit:
                return found
    return found


def search_nba_players(query: str, limit: int = 12) -> list[dict[str, Any]]:
    term = query.strip()
    if not term:
        return []
    try:
        live = _espn_search_nba(term, limit=limit)
        if live:
            return live
    except Exception:
        pass

    low = term.lower()
    matches = [p for p in ALL_NBA_STATIC if low in p["full_name"].lower()]
    matches.sort(key=lambda p: (not p["is_active"], not p["full_name"].lower().startswith(low), p["full_name"]))
    return [{"id": str(p["id"]), "name": p["full_name"], "sub": "NBA"} for p in matches[:limit]]


def _resolve_espn_id(player_id: int) -> str:
    static_match = nba_static_players.find_player_by_id(player_id)
    if not static_match:
        return str(player_id)

    map_file = CACHE_DIR / f"nba_to_espn_{player_id}.txt"
    if map_file.exists():
        return map_file.read_text(encoding="utf-8").strip()

    hits = _espn_search_nba(static_match["full_name"], limit=5)
    if not hits:
        raise ValueError(f"Could not find live ESPN profile for {static_match['full_name']}")
    espn_id = hits[0]["id"]
    map_file.write_text(espn_id, encoding="utf-8")
    return espn_id


def _fetch_espn_profile(espn_id: str) -> dict[str, str]:
    url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{espn_id}"
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    ath = resp.json().get("athlete") or {}
    return {
        "id": espn_id,
        "name": str(ath.get("displayName") or f"Player {espn_id}"),
        "team": str((ath.get("team") or {}).get("abbreviation") or "NBA"),
        "jersey": str(ath.get("jersey") or "--"),
        "position": str((ath.get("position") or {}).get("abbreviation") or "NBA"),
        "headshot": str((ath.get("headshot") or {}).get("href") or f"https://a.espncdn.com/i/headshots/nba/players/full/{espn_id}.png"),
    }


def _parse_espn_date_est(raw: str) -> tuple[str, str]:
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


def _parse_gamelog_payload(payload: dict[str, Any], default_team: str, season_label: str) -> list[dict[str, Any]]:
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
                stat_map = dict(zip(col_names, stats_arr))
                meta = events_meta.get(eid) or {}
                date_disp, sort_key = _parse_espn_date_est(str(meta.get("gameDate") or ""))
                at_vs = str(meta.get("atVs") or "vs").strip()
                is_home = at_vs != "@"
                opp = str((meta.get("opponent") or {}).get("abbreviation") or "OPP")
                tm = str((meta.get("team") or {}).get("abbreviation") or default_team)

                fgm, fga = _split_made_att(stat_map.get("fieldGoalsMade-fieldGoalsAttempted"))
                fg3m, fg3a = _split_made_att(stat_map.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))

                out.append({
                    "game_id": eid,
                    "_sort": sort_key,
                    "season": season_label,
                    "date": date_disp,
                    "team": tm,
                    "opp": opp,
                    "matchup": f"{tm} {'vs.' if is_home else '@'} {opp}",
                    "is_home": is_home,
                    "wl": str(meta.get("gameResult") or "-"),
                    "min": _to_float(stat_map.get("minutes")),
                    "pts": _to_int(stat_map.get("points")),
                    "reb": _to_int(stat_map.get("totalRebounds")),
                    "ast": _to_int(stat_map.get("assists")),
                    "fg3m": fg3m,
                    "fg3a": fg3a,
                    "fgm": fgm,
                    "fga": fga,
                    "stl": _to_int(stat_map.get("steals")),
                    "blk": _to_int(stat_map.get("blocks")),
                    "tov": _to_int(stat_map.get("turnovers")),
                })
    return out


def _fetch_past_season(espn_id: str, season_year: int, default_team: str) -> list[dict[str, Any]]:
    disk = CACHE_DIR / f"nba_espn_{espn_id}_{season_year}.json"
    if disk.exists():
        return json.loads(disk.read_text(encoding="utf-8"))
    try:
        url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{espn_id}/gamelog"
        resp = requests.get(url, params={"season": season_year}, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        label = f"{season_year - 1}-{str(season_year)[-2:]}"
        rows = _parse_gamelog_payload(resp.json(), default_team, label)
        disk.write_text(json.dumps(rows), encoding="utf-8")
        return rows
    except Exception:
        return []


def get_nba_gamelog(player_id: int, include_prev: bool = True) -> dict[str, Any]:
    espn_id = _resolve_espn_id(player_id)
    now = time.time()
    cache_key = f"nba_live_{espn_id}"

    if cache_key in MEM_CACHE and (now - MEM_CACHE[cache_key][0]) < CACHE_TTL:
        return MEM_CACHE[cache_key][1]

    profile = _fetch_espn_profile(espn_id)
    url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{espn_id}/gamelog"
    resp = requests.get(url, headers=HEADERS, timeout=12)
    resp.raise_for_status()

    games_by_id: dict[str, dict[str, Any]] = {}
    for g in _parse_gamelog_payload(resp.json(), profile["team"], "2026-27"):
        games_by_id[g["game_id"]] = g

    if include_prev:
        for yr in PAST_SEASONS:
            for g in _fetch_past_season(espn_id, yr, profile["team"]):
                if g["game_id"] not in games_by_id:
                    games_by_id[g["game_id"]] = g

    games = sorted(games_by_id.values(), key=lambda g: g.get("_sort", ""), reverse=True)
    for g in games:
        g.pop("_sort", None)

    ts = _now_est().strftime("%I:%M %p %Z").lstrip("0")
    result = {
        "sport": "NBA",
        "player": profile,
        "source": f"Live ESPN Box Scores (3-Season H2H · Updated {ts})",
        "opponents": sorted({g["opp"] for g in games if g.get("opp")}),
        "games": games,
    }
    MEM_CACHE[cache_key] = (now, result)
    return result