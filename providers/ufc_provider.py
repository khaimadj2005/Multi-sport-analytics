"""Live-first ESPN MMA / UFC provider: Tale of the Tape, headshots, flags, bout logs & 240-day card auto-refresh."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
CACHE_TTL = 1800
CARDS_TTL = 900  # Auto-check ESPN for newly announced UFC cards every 15 minutes
MEM_CACHE: dict[str, tuple[float, Any]] = {}
UFCSTATS_DOWN_UNTIL = 0.0

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def _now_est_str() -> str:
    try:
        dt = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        dt = datetime.now(timezone(timedelta(hours=-5)))
    return dt.strftime("%I:%M %p %Z").lstrip("0")


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    clean = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", clean.lower())).strip()


def _get_json(url: str, params: dict[str, Any] | None = None, timeout: int = 8) -> dict[str, Any]:
    if not url:
        return {}
    url = url.replace("http://", "https://")
    try:
        r = SESSION.get(url, params=params, timeout=timeout)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {}


def _to_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "" or val == "--":
        return default
    m = re.search(r"-?\d+(\.\d+)?", str(val).replace(",", ""))
    return float(m.group(0)) if m else default


def _to_int(val: Any, default: int | None = None) -> int | None:
    f = _to_float(val, None)
    return int(round(f)) if f is not None else default


def _format_height(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s or s == "--":
        return "--"
    m = re.search(r"(\d+)\s*'\s*(\d+)", s)
    if m:
        return f"{int(m.group(1))}' {int(m.group(2))}\""
    inches = _to_int(s, None)
    if inches and 48 <= inches <= 90:
        return f"{inches // 12}' {inches % 12}\""
    return s


def _format_weight(raw: Any) -> str:
    w = _to_int(raw, None)
    if w and 90 <= w <= 350:
        return f"{w} lbs"
    s = str(raw or "").strip()
    return s if s and s != "--" else "--"


def _calc_age_from_iso(dob: str) -> int | None:
    if not dob:
        return None
    try:
        dt = datetime.fromisoformat(dob.replace("Z", "+00:00"))
        today = datetime.now()
        return today.year - dt.year - ((today.month, today.day) < (dt.month, dt.day))
    except ValueError:
        return None


def _months_since_iso(iso_date: str) -> int | None:
    if not iso_date:
        return None
    try:
        dt = datetime.fromisoformat(iso_date.replace("Z", "+00:00")).replace(tzinfo=None)
        return max(0, round(max(0, (datetime.now() - dt).days) / 30.4))
    except ValueError:
        return None


def _parse_clock_mins(rd: int, clock: str) -> float:
    rd = max(1, rd)
    if ":" in str(clock or ""):
        parts = str(clock).split(":", 1)
        mm, ss = _to_int(parts[0], 0) or 0, _to_int(parts[1], 0) or 0
        return round((rd - 1) * 5.0 + min(5.0, mm + ss / 60.0), 1)
    return round(rd * 5.0, 1)


def _search_espn_mma(query: str, limit: int = 18) -> list[dict[str, Any]]:
    data = _get_json(
        "https://site.web.api.espn.com/apis/search/v2",
        params={"query": query, "limit": 25},
        timeout=8,
    )
    norm_q = _norm(query)
    found: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()

    for block in data.get("results") or []:
        if block.get("type") != "player":
            continue
        for item in block.get("contents") or []:
            sport = str(item.get("sport") or "").lower()
            uid = str(item.get("uid") or "")
            sub = str(item.get("subtitle") or "")
            web_url = str((item.get("link") or {}).get("web") or "")
            if sport != "mma" and "s:3301" not in uid and "/mma/" not in web_url and "ufc" not in sub.lower():
                continue
            m = re.search(r"a:(\d+)", uid) or re.search(r"/id/(\d+)", web_url)
            eid = m.group(1) if m else str(item.get("id") or "")
            name = str(item.get("displayName") or "").strip()
            if not eid or not eid.isdigit() or not name or eid in seen:
                continue
            seen.add(eid)
            rn = _norm(name)
            score = 0 if rn == norm_q else (1 if norm_q in rn else 2)
            found.append((
                score,
                {
                    "id": f"espn:{eid}|{name}",
                    "espn_id": eid,
                    "name": name,
                    "division": sub or "UFC",
                    "record": "UFC / MMA",
                },
            ))

    found.sort(key=lambda x: (x[0], x[1]["name"]))
    return [row for _, row in found[:limit]]


def _collect_stats_dict(node: Any, out: dict[str, float]) -> None:
    """Recursively extracts numeric stat pairs from any ESPN statistics JSON shape."""
    if isinstance(node, list):
        for item in node:
            _collect_stats_dict(item, out)
    elif isinstance(node, dict):
        name = str(node.get("name") or "").strip().lower()
        abbr = str(node.get("abbreviation") or "").strip().lower()
        val = node.get("value")
        if val is None:
            val = node.get("displayValue")
        fval = _to_float(val, None)
        if fval is not None:
            if name and name not in out:
                out[name] = fval
            if abbr and abbr not in out:
                out[abbr] = fval
        for k in ("splits", "categories", "stats", "statistics", "items"):
            if k in node:
                _collect_stats_dict(node[k], out)


def _pick_stat(stats: dict[str, float], keys: list[str]) -> float | None:
    for k in keys:
        if k in stats:
            return stats[k]
    return None


def _fetch_single_espn_bout(item: dict[str, Any], espn_id: str) -> dict[str, Any] | None:
    comp_ref = (item.get("competition") or {}).get("$ref")
    if not comp_ref:
        return None
    comp = _get_json(comp_ref, timeout=6)
    if not comp:
        return None

    status_ref = (comp.get("status") or {}).get("$ref")
    status = _get_json(status_ref, timeout=5) if status_ref else (comp.get("status") or {})
    st_type = status.get("type") or {}
    if st_type.get("completed") is False or str(st_type.get("state") or "").lower() == "pre":
        return None

    competitors = comp.get("competitors") or []
    me = next((c for c in competitors if str(c.get("id") or "") == str(espn_id)), None)
    opp_c = next((c for c in competitors if str(c.get("id") or "") != str(espn_id)), None)
    if not me:
        return None

    opp_name = "Opponent"
    if opp_c:
        opp_ref = (opp_c.get("athlete") or {}).get("$ref")
        opp_data = _get_json(opp_ref, timeout=5) if opp_ref else (opp_c.get("athlete") or {})
        opp_name = str(opp_data.get("displayName") or opp_data.get("fullName") or opp_name)

    stats_ref = (me.get("statistics") or {}).get("$ref") or (item.get("statistics") or {}).get("$ref")
    bout_stats: dict[str, float] = {}
    if stats_ref:
        _collect_stats_dict(_get_json(stats_ref, timeout=5), bout_stats)

    opp_stats: dict[str, float] = {}
    if opp_c:
        opp_sref = (opp_c.get("statistics") or {}).get("$ref")
        if opp_sref:
            _collect_stats_dict(_get_json(opp_sref, timeout=5), opp_stats)

    raw_date = str(comp.get("date") or "")
    try:
        dt_disp = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).strftime("%b %Y")
        dt_full = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).strftime("%b %d, %Y")
    except ValueError:
        dt_disp, dt_full = raw_date[:10], raw_date[:10]

    winner = me.get("winner")
    wl = "W" if winner is True else ("L" if winner is False else "D")
    result_desc = str((status.get("result") or {}).get("shortDisplayName") or (status.get("result") or {}).get("displayName") or st_type.get("shortDetail") or "Final")
    rd = _to_int(status.get("period"), 3) or 3
    clock = str(status.get("displayClock") or "5:00")
    mins = _parse_clock_mins(rd, clock)

    sig_landed = _to_int(_pick_stat(bout_stats, ["sigstrikeslanded", "significantstrikeslanded", "ssl", "strikeland"]), 0) or 0
    sig_att = _to_int(_pick_stat(bout_stats, ["sigstrikesattempted", "significantstrikesattempted", "ssa"]), 0) or 0
    opp_sig_landed = _to_int(_pick_stat(opp_stats, ["sigstrikeslanded", "significantstrikeslanded", "ssl"]), 0) or 0
    opp_sig_att = _to_int(_pick_stat(opp_stats, ["sigstrikesattempted", "significantstrikesattempted", "ssa"]), 0) or 0
    td_landed = _to_int(_pick_stat(bout_stats, ["takedownslanded", "tdl", "takedowns"]), 0) or 0
    td_att = _to_int(_pick_stat(bout_stats, ["takedownsattempted", "tda"]), 0) or 0
    sub_att = _to_int(_pick_stat(bout_stats, ["submissions", "submissionattempts", "subattempts", "sm"]), 0) or 0

    return {
        "id": str(comp.get("id") or f"{espn_id}_{raw_date[:10]}"),
        "opp": opp_name,
        "date": dt_disp,
        "full_date": dt_full,
        "iso_date": raw_date,
        "wl": wl,
        "res": f"{wl} ({result_desc.split()[0][:6]})",
        "sig": sig_landed,
        "sig_att": sig_att,
        "opp_sig": opp_sig_landed,
        "opp_sig_att": opp_sig_att,
        "td": td_landed,
        "td_att": td_att,
        "sub_att": sub_att,
        "mins": mins,
    }


def _enrich_ufcstats_nonblocking(name: str, profile: dict[str, Any]) -> None:
    """Optional fast secondary enrichment for SApM / Str Def / TD Def only; never blocks."""
    global UFCSTATS_DOWN_UNTIL
    if time.time() < UFCSTATS_DOWN_UNTIL:
        return
    words = [w for w in _norm(name).split() if w not in {"jr", "sr", "ii", "iii"}]
    if not words:
        return
    ch = words[-1][0]
    try:
        r = SESSION.get("http://ufcstats.com/statistics/fighters", params={"char": ch, "page": "all"}, timeout=3)
        if not r.ok:
            UFCSTATS_DOWN_UNTIL = time.time() + 600
            return
        soup = BeautifulSoup(r.text, "html.parser")
        target = _norm(name)
        fid = None
        for tr in soup.select("tr.b-statistics__table-row"):
            tds = tr.select("td")
            if len(tds) < 2:
                continue
            fn = _norm(f"{tds[0].get_text(strip=True)} {tds[1].get_text(strip=True)}")
            if fn == target:
                a = tds[0].select_one("a") or tds[1].select_one("a")
                m = re.search(r"/fighter-details/([a-zA-Z0-9]+)", str((a or {}).get("href") or ""))
                if m:
                    fid = m.group(1)
                    break
        if not fid:
            return
        r2 = SESSION.get(f"http://ufcstats.com/fighter-details/{fid}", timeout=3)
        if not r2.ok:
            return
        s2 = BeautifulSoup(r2.text, "html.parser")
        kv: dict[str, str] = {}
        for li in s2.select("li.b-list__box-list-item"):
            txt = re.sub(r"\s+", " ", li.get_text(" ", strip=True))
            if ":" in txt:
                k, v = txt.split(":", 1)
                kv[k.strip().lower().rstrip(".")] = v.strip()
        if not profile.get("sapm") and kv.get("sapm"):
            profile["sapm"] = _to_float(kv["sapm"], 0.0) or 0.0
        if not profile.get("str_def") and kv.get("str. def"):
            profile["str_def"] = _to_int(kv["str. def"], 0) or 0
        if not profile.get("td_def") and kv.get("td def"):
            profile["td_def"] = _to_int(kv["td def"], 0) or 0
        if not profile.get("slpm") and kv.get("slpm"):
            profile["slpm"] = _to_float(kv["slpm"], 0.0) or 0.0
        if not profile.get("str_acc") and kv.get("str. acc"):
            profile["str_acc"] = _to_float(kv["str. acc"], 0.0) or 0.0
        if not profile.get("td_avg") and kv.get("td avg"):
            profile["td_avg"] = _to_float(kv["td avg"], 0.0) or 0.0
        if not profile.get("td_acc") and kv.get("td acc"):
            profile["td_acc"] = _to_float(kv["td acc"], 0.0) or 0.0
        if not profile.get("sub_avg") and kv.get("sub. avg"):
            profile["sub_avg"] = _to_float(kv["sub. avg"], 0.0) or 0.0
        profile["stats_source"] = "Live ESPN MMA + UFCStats"
    except Exception:
        UFCSTATS_DOWN_UNTIL = time.time() + 600


def _fetch_espn_fighter(espn_id: str, fallback_name: str = "") -> dict[str, Any]:
    now = time.time()
    cache_key = f"espn_fighter_v2_{espn_id}"
    if cache_key in MEM_CACHE and (now - MEM_CACHE[cache_key][0]) < CACHE_TTL:
        return MEM_CACHE[cache_key][1]
    disk = CACHE_DIR / f"ufc_{cache_key}.json"
    if disk.exists() and (now - disk.stat().st_mtime) < CACHE_TTL:
        data = json.loads(disk.read_text(encoding="utf-8"))
        MEM_CACHE[cache_key] = (now, data)
        return data

    core_url = f"https://sports.core.api.espn.com/v2/sports/mma/athletes/{espn_id}"
    web_url = f"https://site.web.api.espn.com/apis/common/v3/sports/mma/athletes/{espn_id}"
    stats_url = f"https://sports.core.api.espn.com/v2/sports/mma/athletes/{espn_id}/statistics"
    rec_url = f"https://sports.core.api.espn.com/v2/sports/mma/athletes/{espn_id}/records"
    evlog_url = f"https://sports.core.api.espn.com/v2/sports/mma/athletes/{espn_id}/eventlog?limit=10"

    with ThreadPoolExecutor(max_workers=5) as pool:
        f_core = pool.submit(_get_json, core_url, None, 8)
        f_web = pool.submit(_get_json, web_url, None, 8)
        f_stats = pool.submit(_get_json, stats_url, None, 8)
        f_rec = pool.submit(_get_json, rec_url, None, 8)
        f_evlog = pool.submit(_get_json, evlog_url, None, 8)
        core = f_core.result()
        web = f_web.result()
        stats_raw = f_stats.result()
        rec_raw = f_rec.result()
        evlog_raw = f_evlog.result()

    ath_web = web.get("athlete") or {}
    name = str(core.get("displayName") or ath_web.get("displayName") or fallback_name or f"Fighter {espn_id}")
    nickname = str(core.get("nickname") or ath_web.get("nickname") or "")

    if not stats_raw and (core.get("statistics") or {}).get("$ref"):
        stats_raw = _get_json(core["statistics"]["$ref"], timeout=6)
    if not rec_raw and (core.get("records") or {}).get("$ref"):
        rec_raw = _get_json(core["records"]["$ref"], timeout=6)
    if not evlog_raw and (core.get("eventlog") or {}).get("$ref"):
        evlog_raw = _get_json(core["eventlog"]["$ref"], timeout=6)

    record = "N/A"
    rec_items = rec_raw.get("items") or []
    if rec_items:
        record = str(rec_items[0].get("summary") or rec_items[0].get("displayValue") or record)
    elif ath_web.get("record"):
        record = str(ath_web["record"])

    age = _to_int(core.get("age") or ath_web.get("age"), None) or _calc_age_from_iso(str(core.get("dateOfBirth") or "")) or 0
    height = _format_height(core.get("displayHeight") or ath_web.get("displayHeight") or core.get("height") or ath_web.get("height"))
    weight = _format_weight(core.get("displayWeight") or ath_web.get("displayWeight") or core.get("weight") or ath_web.get("weight"))
    reach = _to_int(core.get("displayReach") or ath_web.get("displayReach") or core.get("reach") or ath_web.get("reach"), 0) or 0
    stance_obj = core.get("stance") or ath_web.get("stance") or {}
    stance = str(stance_obj.get("text") if isinstance(stance_obj, dict) else stance_obj or "Orthodox")
    wc_obj = core.get("weightClass") or ath_web.get("weightClass") or {}
    division = str((wc_obj.get("text") if isinstance(wc_obj, dict) else wc_obj) or weight or "UFC")

    flag_obj = core.get("flag") or ath_web.get("flag") or {}
    flag_url = str(flag_obj.get("href") or "") if isinstance(flag_obj, dict) else ""
    country = str(core.get("citizenship") or (flag_obj.get("alt") if isinstance(flag_obj, dict) else "") or "")

    hs_obj = core.get("headshot") or ath_web.get("headshot") or {}
    headshot = str(hs_obj.get("href") if isinstance(hs_obj, dict) else hs_obj or f"https://a.espncdn.com/i/headshots/mma/players/full/{espn_id}.png")

    flat_stats: dict[str, float] = {}
    _collect_stats_dict(stats_raw, flat_stats)
    _collect_stats_dict(ath_web.get("statsSummary"), flat_stats)
    _collect_stats_dict(web.get("statistics"), flat_stats)

    slpm = _pick_stat(flat_stats, ["sigstrikeslandedpermin", "strikeslandedpermin", "slpm", "sigstrlpm"])
    str_acc = _pick_stat(flat_stats, ["sigstrikeaccuracy", "strikeaccuracy", "sigstracc", "stracc", "strikingaccuracy"])
    sapm = _pick_stat(flat_stats, ["sigstrikesabsorbedpermin", "strikesabsorbedpermin", "sapm"])
    str_def = _pick_stat(flat_stats, ["strikedefense", "sigstrikedefense", "strdef"])
    td_avg = _pick_stat(flat_stats, ["takedownavg", "takedownsper15min", "tdavg", "takedownaverage"])
    td_acc = _pick_stat(flat_stats, ["takedownaccuracy", "tdacc"])
    td_def = _pick_stat(flat_stats, ["takedowndefense", "tddef"])
    sub_avg = _pick_stat(flat_stats, ["submissionavg", "submissionsper15min", "subavg", "submissionaverage"])

    if str_acc is not None and 0 < str_acc <= 1.0:
        str_acc = round(str_acc * 100.0, 2)
    if td_acc is not None and 0 < td_acc <= 1.0:
        td_acc = round(td_acc * 100.0, 2)
    if str_def is not None and 0 < str_def <= 1.0:
        str_def = round(str_def * 100.0, 1)
    if td_def is not None and 0 < td_def <= 1.0:
        td_def = round(td_def * 100.0, 1)

    ev_items = ((evlog_raw.get("events") or {}).get("items") or [])[:8]
    bouts: list[dict[str, Any]] = []
    if ev_items:
        with ThreadPoolExecutor(max_workers=6) as pool:
            fetched = list(pool.map(lambda it: _fetch_single_espn_bout(it, espn_id), ev_items))
        bouts = [b for b in fetched if b is not None]
        bouts.sort(key=lambda b: b.get("iso_date", ""), reverse=True)

    tot_mins = sum(b["mins"] for b in bouts)
    if tot_mins > 0:
        tot_sig = sum(b["sig"] for b in bouts)
        tot_sig_att = sum(b["sig_att"] for b in bouts)
        tot_opp_sig = sum(b["opp_sig"] for b in bouts)
        tot_opp_att = sum(b["opp_sig_att"] for b in bouts)
        tot_td = sum(b["td"] for b in bouts)
        tot_td_att = sum(b["td_att"] for b in bouts)
        tot_sub = sum(b["sub_att"] for b in bouts)
        if slpm is None and tot_sig > 0:
            slpm = round(tot_sig / tot_mins, 2)
        if str_acc is None and tot_sig_att > 0:
            str_acc = round((tot_sig / tot_sig_att) * 100.0, 2)
        if sapm is None and tot_opp_sig > 0:
            sapm = round(tot_opp_sig / tot_mins, 2)
        if str_def is None and tot_opp_att > 0:
            str_def = round((1.0 - (tot_opp_sig / tot_opp_att)) * 100.0, 1)
        if td_avg is None:
            td_avg = round((tot_td / tot_mins) * 15.0, 2)
        if td_acc is None and tot_td_att > 0:
            td_acc = round((tot_td / tot_td_att) * 100.0, 2)
        if sub_avg is None:
            sub_avg = round((tot_sub / tot_mins) * 15.0, 2)

    months_inactive = _months_since_iso(bouts[0]["iso_date"]) if bouts else None
    last_fight = f"{bouts[0]['full_date']} (vs. {bouts[0]['opp']})" if bouts else "No completed UFC bouts found"
    recent_w = sum(1 for b in bouts[:4] if b["wl"] == "W")
    recent_l = sum(1 for b in bouts[:4] if b["wl"] == "L")
    n_rec = len(bouts[:4])

    if months_inactive is None:
        act_note = "No recent completed UFC fight date on file — weigh tape scouting carefully."
    elif months_inactive >= 18:
        act_note = f"Extended layoff ({months_inactive} mos since last bout) — high ring-rust & timing risk."
    elif months_inactive <= 5:
        act_note = f"Active rhythm ({months_inactive} mos since last bout); L{n_rec} form: {recent_w}-{recent_l}."
    else:
        act_note = f"Standard turnaround ({months_inactive} mos since last bout); L{n_rec} form: {recent_w}-{recent_l}."

    profile: dict[str, Any] = {
        "id": f"espn:{espn_id}|{name}",
        "espn_id": espn_id,
        "name": name,
        "nickname": nickname,
        "division": division,
        "weight": weight,
        "record": record,
        "age": age,
        "height": height,
        "reach": reach,
        "stance": stance,
        "headshot": headshot,
        "flag_url": flag_url,
        "country": country,
        "slpm": round(slpm, 2) if slpm is not None else 0.0,
        "str_acc": round(str_acc, 2) if str_acc is not None else 0.0,
        "sapm": round(sapm, 2) if sapm is not None else 0.0,
        "str_def": round(str_def, 1) if str_def is not None else 0.0,
        "td_avg": round(td_avg, 2) if td_avg is not None else 0.0,
        "td_acc": round(td_acc, 2) if td_acc is not None else 0.0,
        "td_def": round(td_def, 1) if td_def is not None else 0.0,
        "sub_avg": round(sub_avg, 2) if sub_avg is not None else 0.0,
        "last_fight": last_fight,
        "months_inactive": months_inactive if months_inactive is not None else 6,
        "recent_form": f"{recent_w}-{recent_l} L{n_rec}" if n_rec else "N/A",
        "activity_note": act_note,
        "stats_source": "Live ESPN MMA",
        "bouts": bouts,
    }

    if not profile["sapm"] or not profile["str_def"] or not profile["slpm"]:
        _enrich_ufcstats_nonblocking(name, profile)

    MEM_CACHE[cache_key] = (now, profile)
    disk.write_text(json.dumps(profile), encoding="utf-8")
    return profile


def _fetch_espn_upcoming_cards(force_refresh: bool = False) -> list[dict[str, Any]]:
    now = time.time()
    if not force_refresh and "upcoming_cards" in MEM_CACHE and (now - MEM_CACHE["upcoming_cards"][0]) < CARDS_TTL:
        return MEM_CACHE["upcoming_cards"][1]

    start = datetime.now().strftime("%Y%m%d")
    end = (datetime.now() + timedelta(days=240)).strftime("%Y%m%d")
    data = _get_json(
        "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard",
        params={"dates": f"{start}-{end}", "limit": 200},
        timeout=10,
    )

    cards: list[dict[str, Any]] = []
    for ev in data.get("events") or []:
        ev_id = f"espn_{ev.get('id', '')}"
        name = str(ev.get("name") or ev.get("shortName") or "UFC Event")
        raw_dt = str(ev.get("date") or "")
        try:
            dt_label = datetime.fromisoformat(raw_dt.replace("Z", "+00:00")).strftime("%b %d, %Y")
        except ValueError:
            dt_label = raw_dt[:10] or "Upcoming"

        bouts: list[dict[str, Any]] = []
        comps = ev.get("competitions") or []
        for idx, comp in enumerate(reversed(comps)):
            athletes = comp.get("competitors") or []
            if len(athletes) < 2:
                continue
            c0, c1 = athletes[0], athletes[1]
            a0, a1 = c0.get("athlete") or {}, c1.get("athlete") or {}
            n0 = str(a0.get("displayName") or a0.get("fullName") or "").strip()
            n1 = str(a1.get("displayName") or a1.get("fullName") or "").strip()
            if not n0 or not n1:
                continue
            id0 = str(c0.get("id") or a0.get("id") or "")
            id1 = str(c1.get("id") or a1.get("id") or "")
            div = str((comp.get("type") or {}).get("abbreviation") or (comp.get("type") or {}).get("text") or "UFC Bout")
            rds = int(((comp.get("format") or {}).get("regulation") or {}).get("periods") or (5 if idx == 0 else 3))
            bouts.append({
                "fighter_a": f"espn:{id0}|{n0}" if id0 else f"name:{n0}",
                "fighter_a_name": n0,
                "fighter_b": f"espn:{id1}|{n1}" if id1 else f"name:{n1}",
                "fighter_b_name": n1,
                "division": div,
                "rounds": 5 if rds >= 5 else 3,
            })

        venue = (comps[0].get("venue") or {}) if comps else {}
        addr = venue.get("address") or {}
        loc = ", ".join(p for p in [addr.get("city"), addr.get("state") or addr.get("country")] if p) or str(venue.get("fullName") or "TBA")
        cards.append({"id": ev_id, "name": name, "date": dt_label, "location": loc, "source": "Live ESPN UFC", "bouts": bouts})

    if cards:
        MEM_CACHE["upcoming_cards"] = (now, cards)
    return cards or (MEM_CACHE["upcoming_cards"][1] if "upcoming_cards" in MEM_CACHE else [])


def get_ufc_catalog(force_refresh: bool = False) -> dict[str, Any]:
    cards = _fetch_espn_upcoming_cards(force_refresh=force_refresh)
    dropdown_bouts: list[dict[str, Any]] = []
    for c in cards:
        for b in c.get("bouts") or []:
            dropdown_bouts.append({
                "card_id": c["id"],
                "card_name": c["name"],
                "date": c["date"],
                "label": f"{c['name']} ({c['date']}) — {b['fighter_a_name']} vs. {b['fighter_b_name']}",
                **b,
            })
    return {
        "cards": cards,
        "dropdown_bouts": dropdown_bouts,
        "refreshed_at": _now_est_str(),
    }


def get_ufc_card_bouts(event_id: str) -> dict[str, Any]:
    for c in _fetch_espn_upcoming_cards():
        if c["id"] == event_id:
            return c
    raise ValueError("UFC card not found")


def search_ufc(query: str) -> dict[str, Any]:
    term = query.strip().lower()
    cards = [
        c for c in _fetch_espn_upcoming_cards()
        if term in c["name"].lower() or term in c["location"].lower() or term in c["date"].lower()
    ]
    fighters = _search_espn_mma(query, limit=18)
    return {"cards": cards, "fighters": fighters}


def get_fighter(fighter_id: str) -> dict[str, Any]:
    espn_id, lookup_name = "", ""
    if fighter_id.startswith("espn:"):
        body = fighter_id.split(":", 1)[1]
        parts = body.split("|", 1)
        espn_id = parts[0].strip()
        lookup_name = parts[1].strip() if len(parts) > 1 else ""
    elif fighter_id.startswith("name:"):
        lookup_name = fighter_id.split(":", 1)[1].strip()
    elif fighter_id.isdigit():
        espn_id = fighter_id
    else:
        lookup_name = fighter_id.replace("-", " ").title()

    if not espn_id and lookup_name:
        hits = _search_espn_mma(lookup_name, limit=5)
        if hits:
            espn_id = hits[0]["espn_id"]
            lookup_name = hits[0]["name"]

    if not espn_id:
        raise ValueError(f"Could not find ESPN MMA profile for '{fighter_id}'")

    return _fetch_espn_fighter(espn_id, fallback_name=lookup_name)