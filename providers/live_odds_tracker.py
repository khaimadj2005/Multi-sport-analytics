"""Live shifting odds tracker (SQLite snapshots + The Odds API v4 UFC moneylines & no-vig math)."""

from __future__ import annotations

import os
import re
import sqlite3
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)
DB_PATH = CACHE_DIR / "odds_history.db"

ODDS_TTL = 300  # 5-minute smart cache so live shifts show quickly without burning free credits
MEM_CACHE: dict[str, tuple[float, Any]] = {}


def _now_est() -> str:
    try:
        dt = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        dt = datetime.now(timezone(timedelta(hours=-5)))
    return dt.strftime("%I:%M %p %Z").lstrip("0")


def _get_api_key() -> str:
    key = os.getenv("ODDS_API_KEY", "").strip()
    if key:
        return key
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ODDS_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    clean = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", clean.lower())).strip()


def _init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS odds_snapshots (
            snap_key TEXT PRIMARY KEY,
            sport TEXT,
            open_val REAL,
            open_odds_a INTEGER,
            open_odds_b INTEGER,
            last_val REAL,
            last_odds_a INTEGER,
            last_odds_b INTEGER,
            first_seen TEXT,
            updated_at TEXT
        )
        """
    )
    return conn


def american_to_implied(odds: int | float) -> float:
    o = float(odds)
    if o < 0:
        return (-o) / (-o + 100.0)
    return 100.0 / (o + 100.0)


def no_vig_two_way(odds_a: int, odds_b: int) -> tuple[float, float]:
    raw_a = american_to_implied(odds_a)
    raw_b = american_to_implied(odds_b)
    tot = raw_a + raw_b
    if tot <= 0:
        return 50.0, 50.0
    fair_a = round((raw_a / tot) * 100.0, 1)
    return fair_a, round(100.0 - fair_a, 1)


def fmt_american(odds: int | None) -> str:
    if odds is None:
        return "--"
    return f"+{odds}" if odds > 0 else str(odds)


def track_prop_line_shift(sport: str, player_name: str, stat: str, line: float) -> dict[str, Any]:
    """Records opening vs. latest NBA/NFL prop line and returns any shift."""
    now_str = _now_est()
    key = f"prop:{sport.lower()}:{_norm(player_name)}:{stat.upper()}"
    conn = _init_db()
    try:
        row = conn.execute(
            "SELECT open_val, last_val, first_seen FROM odds_snapshots WHERE snap_key=?",
            (key,),
        ).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO odds_snapshots VALUES (?, ?, ?, NULL, NULL, ?, NULL, NULL, ?, ?)",
                (key, sport.upper(), line, line, now_str, now_str),
            )
            conn.commit()
            return {"open_line": line, "current_line": line, "delta": 0.0, "shifted": False, "label": f"Opened {line}", "updated_at": now_str}

        open_val = float(row[0])
        conn.execute(
            "UPDATE odds_snapshots SET last_val=?, updated_at=? WHERE snap_key=?",
            (line, now_str, key),
        )
        conn.commit()
        delta = round(line - open_val, 1)
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "")
        label = f"{open_val} → {line} {arrow} ({delta:+.1f})" if delta != 0 else f"Steady at {line} (since {row[2]})"
        return {"open_line": open_val, "current_line": line, "delta": delta, "shifted": delta != 0, "label": label, "updated_at": now_str}
    finally:
        conn.close()


def _track_ufc_odds_shift(name_a: str, name_b: str, odds_a: int, odds_b: int) -> dict[str, Any]:
    now_str = _now_est()
    pair = sorted([_norm(name_a), _norm(name_b)])
    key = f"ufc:{pair[0]}_vs_{pair[1]}"
    flipped = _norm(name_a) != pair[0]
    store_a, store_b = (odds_b, odds_a) if flipped else (odds_a, odds_b)

    conn = _init_db()
    try:
        row = conn.execute(
            "SELECT open_odds_a, open_odds_b, first_seen FROM odds_snapshots WHERE snap_key=?",
            (key,),
        ).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO odds_snapshots VALUES (?, 'UFC', 0, ?, ?, 0, ?, ?, ?, ?)",
                (key, store_a, store_b, store_a, store_b, now_str, now_str),
            )
            conn.commit()
            open_a, open_b, first_seen = odds_a, odds_b, now_str
        else:
            conn.execute(
                "UPDATE odds_snapshots SET last_odds_a=?, last_odds_b=?, updated_at=? WHERE snap_key=?",
                (store_a, store_b, now_str, key),
            )
            conn.commit()
            open_a = int(row[1] if flipped else row[0])
            open_b = int(row[0] if flipped else row[1])
            first_seen = str(row[2])
    finally:
        conn.close()

    open_fair_a, _ = no_vig_two_way(open_a, open_b)
    curr_fair_a, curr_fair_b = no_vig_two_way(odds_a, odds_b)
    prob_shift_a = round(curr_fair_a - open_fair_a, 1)
    shifted = (open_a != odds_a) or (open_b != odds_b)

    if abs(prob_shift_a) >= 1.0:
        steam = f"Steam on {name_a} ({prob_shift_a:+.1f}%)" if prob_shift_a > 0 else f"Steam on {name_b} ({-prob_shift_a:+.1f}%)"
    elif shifted:
        steam = "Minor juice shift"
    else:
        steam = f"Steady since {first_seen}"

    return {
        "open_odds_a": fmt_american(open_a),
        "open_odds_b": fmt_american(open_b),
        "odds_a": fmt_american(odds_a),
        "odds_b": fmt_american(odds_b),
        "odds_a_num": odds_a,
        "odds_b_num": odds_b,
        "fair_prob_a": curr_fair_a,
        "fair_prob_b": curr_fair_b,
        "prob_shift_a": prob_shift_a,
        "shifted": shifted,
        "shift_a_text": f"{fmt_american(open_a)} → {fmt_american(odds_a)}" if open_a != odds_a else fmt_american(odds_a),
        "shift_b_text": f"{fmt_american(open_b)} → {fmt_american(odds_b)}" if open_b != odds_b else fmt_american(odds_b),
        "steam_summary": steam,
        "updated_at": now_str,
    }


def fetch_ufc_odds_slate(force: bool = False) -> dict[str, Any]:
    """Fetches all live UFC moneylines in a single 1-credit call to The Odds API v4."""
    now = time.time()
    if not force and "ufc_slate" in MEM_CACHE and (now - MEM_CACHE["ufc_slate"][0]) < ODDS_TTL:
        return MEM_CACHE["ufc_slate"][1]

    api_key = _get_api_key()
    if not api_key:
        return {"is_live": False, "events": [], "updated_at": _now_est(), "error": "ODDS_API_KEY not set"}

    try:
        resp = requests.get(
            "https://api.the-odds-api.com/v4/sports/mma_mixed_martial_arts/odds",
            params={"regions": "us", "markets": "h2h", "oddsFormat": "american", "apiKey": api_key},
            timeout=10,
        )
        resp.raise_for_status()
        payload = {
            "is_live": True,
            "events": resp.json() or [],
            "updated_at": _now_est(),
            "credits_remaining": resp.headers.get("x-requests-remaining"),
        }
        MEM_CACHE["ufc_slate"] = (now, payload)
        return payload
    except Exception as exc:
        if "ufc_slate" in MEM_CACHE:
            return MEM_CACHE["ufc_slate"][1]
        return {"is_live": False, "events": [], "updated_at": _now_est(), "error": str(exc)}


def _name_matches(target: str, candidate: str) -> bool:
    t, c = _norm(target), _norm(candidate)
    if not t or not c:
        return False
    if t == c or t in c or c in t:
        return True
    tw, cw = t.split(), c.split()
    return len(tw) >= 2 and len(cw) >= 2 and tw[-1] == cw[-1] and tw[0][:3] == cw[0][:3]


def get_ufc_bout_live_odds(name_a: str, name_b: str, force: bool = False) -> dict[str, Any]:
    """Returns consensus + per-book American odds, no-vig win %, and live line shifts for a bout."""
    slate = fetch_ufc_odds_slate(force=force)
    if not slate.get("is_live"):
        return {"available": False, "reason": slate.get("error") or "Live odds offline", "updated_at": slate.get("updated_at")}

    for ev in slate.get("events") or []:
        home = str(ev.get("home_team") or "")
        away = str(ev.get("away_team") or "")
        if not ((_name_matches(name_a, home) and _name_matches(name_b, away)) or (_name_matches(name_a, away) and _name_matches(name_b, home))):
            continue

        books: list[dict[str, Any]] = []
        a_prices: list[int] = []
        b_prices: list[int] = []

        for bm in ev.get("bookmakers") or []:
            title = str(bm.get("title") or bm.get("key") or "Book")
            for mkt in bm.get("markets") or []:
                if mkt.get("key") != "h2h":
                    continue
                oa = ob = None
                for oc in mkt.get("outcomes") or []:
                    oname = str(oc.get("name") or "")
                    price = int(round(float(oc.get("price") or 0)))
                    if _name_matches(name_a, oname):
                        oa = price
                    elif _name_matches(name_b, oname):
                        ob = price
                if oa is not None and ob is not None:
                    a_prices.append(oa)
                    b_prices.append(ob)
                    books.append({"book": title, "odds_a": fmt_american(oa), "odds_b": fmt_american(ob)})

        if not a_prices or not b_prices:
            continue

        med_a = int(round(median(a_prices)))
        med_b = int(round(median(b_prices)))
        tracked = _track_ufc_odds_shift(name_a, name_b, med_a, med_b)
        return {
            "available": True,
            "books": books[:6],
            "credits_remaining": slate.get("credits_remaining"),
            **tracked,
        }

    return {
        "available": False,
        "reason": "Books have not posted lines for this matchup yet",
        "updated_at": slate.get("updated_at"),
        "credits_remaining": slate.get("credits_remaining"),
    }