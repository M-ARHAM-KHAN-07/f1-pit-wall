"""Extract + load: OpenF1 (2023+, lap-level) and Jolpica (results history) into DuckDB staging tables.

Every API response is saved under data/raw/ first (the landing zone), and staging tables are loaded
from those files. Loads are incremental and idempotent:
  - a session that is already in `etl_loaded` is skipped (pass --refresh to reload it)
  - each session's rows are deleted and re-inserted in one transaction, so a re-run never duplicates
  - only sessions that have finished are loaded

Run:  python -m app.ingest            (then python -m app.models to build the marts)
"""
import json
import sys
import time
from datetime import datetime, timezone

import duckdb
import httpx

from app.config import DB_PATH, HISTORY_FROM, JOLPICA, OPENF1, RAW_DIR, SEASONS, USER_AGENT

ENDPOINTS = ["drivers", "laps", "stints", "pit", "weather", "race_control", "session_result"]

STAGING_DDL = """
CREATE SCHEMA IF NOT EXISTS staging;
CREATE TABLE IF NOT EXISTS staging.sessions (session_key INT PRIMARY KEY, meeting_key INT, year INT, session_name VARCHAR,
  date_start TIMESTAMPTZ, date_end TIMESTAMPTZ, circuit VARCHAR, country VARCHAR, location VARCHAR, meeting_name VARCHAR);
CREATE TABLE IF NOT EXISTS staging.drivers (session_key INT, driver_number INT, code VARCHAR, full_name VARCHAR,
  team VARCHAR, team_colour VARCHAR);
CREATE TABLE IF NOT EXISTS staging.laps (session_key INT, driver_number INT, lap_number INT, date_start TIMESTAMPTZ,
  lap_duration DOUBLE, s1 DOUBLE, s2 DOUBLE, s3 DOUBLE, i1_speed INT, i2_speed INT, st_speed INT, is_pit_out_lap BOOLEAN);
CREATE TABLE IF NOT EXISTS staging.stints (session_key INT, driver_number INT, stint_number INT, compound VARCHAR,
  lap_start INT, lap_end INT, tyre_age_at_start INT);
CREATE TABLE IF NOT EXISTS staging.pit (session_key INT, driver_number INT, lap_number INT, lane_duration DOUBLE,
  stop_duration DOUBLE);
CREATE TABLE IF NOT EXISTS staging.weather (session_key INT, ts TIMESTAMPTZ, air_temperature DOUBLE,
  track_temperature DOUBLE, humidity DOUBLE, rainfall DOUBLE, wind_speed DOUBLE);
CREATE TABLE IF NOT EXISTS staging.race_control (session_key INT, ts TIMESTAMPTZ, lap_number INT, category VARCHAR,
  flag VARCHAR, message VARCHAR, driver_number INT);
CREATE TABLE IF NOT EXISTS staging.results (session_key INT, driver_number INT, position INT, points DOUBLE,
  number_of_laps INT, dnf BOOLEAN, dns BOOLEAN, dsq BOOLEAN, duration DOUBLE, gap_to_leader VARCHAR);
CREATE TABLE IF NOT EXISTS staging.history_results (season INT, round INT, race_name VARCHAR, date DATE,
  circuit_id VARCHAR, circuit_name VARCHAR, country VARCHAR, driver_id VARCHAR, driver_code VARCHAR,
  driver_name VARCHAR, constructor VARCHAR, grid INT, position INT, position_text VARCHAR, points DOUBLE,
  laps INT, status VARCHAR);
CREATE TABLE IF NOT EXISTS staging.etl_loaded (source VARCHAR, key VARCHAR, rows INT, loaded_at TIMESTAMPTZ,
  PRIMARY KEY (source, key));
"""


class Api:
    """Polite HTTP client: one request at a time, a pause between calls, backoff on 429/5xx, raw files kept."""

    def __init__(self, min_interval: float = 0.5):
        self.http = httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT})
        self.min_interval = min_interval
        self.last = 0.0
        self.calls = 0

    def get(self, url: str, params: dict, cache_file) -> list | dict:
        if cache_file.exists():
            return json.loads(cache_file.read_text())
        for attempt in range(8):
            wait = self.min_interval - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            try:
                r = self.http.get(url, params=params)
            except httpx.TransportError:  # flaky network: wait and retry instead of failing the whole run
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            self.calls += 1
            if r.status_code == 404:  # OpenF1 answers 404 "No results found" for empty endpoints
                data = []
                break
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(r.headers.get("retry-after", 0)) or min(60, 2 ** attempt))
                continue
            r.raise_for_status()
            data = r.json()
            break
        else:
            raise RuntimeError(f"Gave up on {url} {params}")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data))
        return data


def _ts(v):
    return datetime.fromisoformat(v) if v else None


def load_session(con, api: Api, s: dict, meeting_names: dict) -> int:
    """Fetch every endpoint for one session and replace its staging rows in a single transaction."""
    key = s["session_key"]
    raw = {ep: api.get(f"{OPENF1}/{ep}", {"session_key": key}, RAW_DIR / "openf1" / ep / f"{key}.json")
           for ep in ENDPOINTS}
    rows = {
        "drivers": [(key, d["driver_number"], d.get("name_acronym"), d.get("full_name"), d.get("team_name"),
                     d.get("team_colour")) for d in raw["drivers"]],
        "laps": [(key, l["driver_number"], l["lap_number"], _ts(l.get("date_start")), l.get("lap_duration"),
                  l.get("duration_sector_1"), l.get("duration_sector_2"), l.get("duration_sector_3"),
                  l.get("i1_speed"), l.get("i2_speed"), l.get("st_speed"), l.get("is_pit_out_lap"))
                 for l in raw["laps"]],
        "stints": [(key, t["driver_number"], t["stint_number"], t.get("compound"), t.get("lap_start"),
                    t.get("lap_end"), t.get("tyre_age_at_start")) for t in raw["stints"]],
        "pit": [(key, p["driver_number"], p.get("lap_number"), p.get("lane_duration", p.get("pit_duration")),
                 p.get("stop_duration")) for p in raw["pit"]],
        "weather": [(key, _ts(w["date"]), w.get("air_temperature"), w.get("track_temperature"), w.get("humidity"),
                     w.get("rainfall"), w.get("wind_speed")) for w in raw["weather"]],
        "race_control": [(key, _ts(m["date"]), m.get("lap_number"), m.get("category"), m.get("flag"),
                          m.get("message"), m.get("driver_number")) for m in raw["race_control"]],
        "results": [(key, r["driver_number"], r.get("position"), r.get("points"), r.get("number_of_laps"),
                     r.get("dnf"), r.get("dns"), r.get("dsq"),
                     r["duration"][-1] if isinstance(r.get("duration"), list) else r.get("duration"),
                     None if r.get("gap_to_leader") is None else str(r["gap_to_leader"]))
                    for r in raw["session_result"]],
    }
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM staging.sessions WHERE session_key = ?", [key])
        con.execute("INSERT INTO staging.sessions VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [key, s["meeting_key"], s["year"], s["session_name"], _ts(s["date_start"]), _ts(s["date_end"]),
                     s.get("circuit_short_name"), s.get("country_name"), s.get("location"),
                     meeting_names.get(s["meeting_key"])])
        for table, data in rows.items():
            con.execute(f"DELETE FROM staging.{table} WHERE session_key = ?", [key])
            if data:
                marks = ",".join("?" * len(data[0]))
                con.executemany(f"INSERT INTO staging.{table} VALUES ({marks})", data)
        total = sum(len(v) for v in rows.values())
        con.execute("INSERT OR REPLACE INTO staging.etl_loaded VALUES ('openf1', ?, ?, now())", [str(key), total])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return total


def load_history(con, api: Api, refresh_current: bool = True) -> int:
    """Jolpica (Ergast-compatible) race results per season. Past seasons are loaded once."""
    now_year = datetime.now(timezone.utc).year
    total = 0
    for season in range(HISTORY_FROM, now_year + 1):
        done = con.execute("SELECT 1 FROM staging.etl_loaded WHERE source='jolpica' AND key=?", [str(season)]).fetchone()
        if done and season < now_year:
            continue
        races, offset = [], 0
        while True:
            cache = RAW_DIR / "jolpica" / f"{season}_{offset}.json"
            if season >= now_year and refresh_current and cache.exists():
                cache.unlink()
            page = api.get(f"{JOLPICA}/{season}/results.json", {"limit": 100, "offset": offset}, cache)["MRData"]
            races += page["RaceTable"]["Races"]
            offset += 100
            if offset >= int(page["total"]):
                break
        rows = []
        for race in races:
            for r in race["Results"]:
                d, c = r["Driver"], r["Constructor"]
                rows.append((season, int(race["round"]), race["raceName"], race["date"], race["Circuit"]["circuitId"],
                             race["Circuit"]["circuitName"], race["Circuit"]["Location"]["country"], d["driverId"],
                             d.get("code"), f'{d["givenName"]} {d["familyName"]}', c["name"],
                             int(r["grid"]) if r.get("grid") else None,
                             int(r["position"]) if r.get("position") else None, r.get("positionText"),
                             float(r.get("points", 0)), int(r.get("laps", 0)), r.get("status")))
        # Several races of a season share one page, so merge pages by race before inserting
        con.execute("BEGIN")
        con.execute("DELETE FROM staging.history_results WHERE season = ?", [season])
        if rows:
            con.executemany(f"INSERT INTO staging.history_results VALUES ({','.join('?' * 17)})", rows)
        con.execute("INSERT OR REPLACE INTO staging.etl_loaded VALUES ('jolpica', ?, ?, now())", [str(season), len(rows)])
        con.execute("COMMIT")
        total += len(rows)
        print(f"  history {season}: {len(rows)} results", flush=True)
    return total


def run(refresh: bool = False, limit: int | None = None) -> dict:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(STAGING_DDL)
    api = Api()
    now = datetime.now(timezone.utc)
    loaded = skipped = rows = 0
    for year in SEASONS:
        meetings = api.get(f"{OPENF1}/meetings", {"year": year}, RAW_DIR / "openf1" / "meetings" / f"{year}.json")
        names = {m["meeting_key"]: m["meeting_name"] for m in meetings}
        sessions = api.get(f"{OPENF1}/sessions", {"year": year}, RAW_DIR / "openf1" / "sessions" / f"{year}.json")
        races = [s for s in sessions if s["session_type"] == "Race" and _ts(s["date_end"]) < now]
        for s in sorted(races, key=lambda s: s["date_start"]):
            if limit is not None and loaded >= limit:
                break
            done = con.execute("SELECT 1 FROM staging.etl_loaded WHERE source='openf1' AND key=?",
                               [str(s["session_key"])]).fetchone()
            if done and not refresh:
                skipped += 1
                continue
            n = load_session(con, api, s, names)
            loaded += 1
            rows += n
            print(f"  {year} {names.get(s['meeting_key'], s['location'])} {s['session_name']}: {n:,} rows", flush=True)
    history = load_history(con, api) if limit is None else 0
    con.close()
    return {"sessions_loaded": loaded, "sessions_skipped": skipped, "rows": rows, "history_rows": history,
            "api_calls": api.calls}


if __name__ == "__main__":
    lim = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limit=")), None)
    print(run(refresh="--refresh" in sys.argv, limit=lim))
