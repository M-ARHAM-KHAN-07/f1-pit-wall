"""FastAPI app: race explorer, strategy lab, ask-the-engineer (text-to-SQL), AI debriefs, data quality.

Run:   uvicorn app.main:app --reload
Then open http://localhost:8000 (UI) or http://localhost:8000/docs (API docs)
"""
import json
import time
from collections import defaultdict, deque

import duckdb
import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import analytics
from app.config import DATA_DIR, DB_PATH, DEMO_MODE, RATE_LIMIT, ROOT, SQL_MODEL
from app.debrief import debrief
from app.sql_agent import ask

app = FastAPI(title="F1 Pit Wall")
_calls: dict[str, deque] = defaultdict(deque)
DEBRIEF_DIR = DATA_DIR / "debriefs"


def rate_limit(request: Request) -> None:
    if not DEMO_MODE:
        return
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    now, recent = time.time(), _calls[ip]
    while recent and now - recent[0] > 3600:
        recent.popleft()
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(429, f"Demo limit reached ({RATE_LIMIT} AI requests per hour).")
    recent.append(now)


def db():
    if not DB_PATH.exists():
        raise HTTPException(503, "Warehouse not built yet: run python -m app.ingest && python -m app.models")
    return duckdb.connect(str(DB_PATH), read_only=True)


def rows(con, sql: str, params=()) -> list[dict]:
    cur = con.execute(sql, list(params))
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, [v.isoformat() if hasattr(v, "isoformat") else v for v in r])) for r in cur.fetchall()]


@app.exception_handler(openai.RateLimitError)
def llm_quota(request: Request, exc: openai.RateLimitError):
    # The free LLM tier has per-minute and per-day token limits; say so instead of a bare 500.
    return JSONResponse(status_code=429, content={"detail": "The AI model's free usage limit is used up for now. "
                                                            "Try again in a few minutes; the charts still work."})


@app.exception_handler(openai.APIError)
def llm_error(request: Request, exc: openai.APIError):
    return JSONResponse(status_code=502, content={"detail": "The AI model did not respond. Try again shortly."})


@app.get("/health")
def health():
    return {"status": "ok", "model": SQL_MODEL, "demo": DEMO_MODE, "warehouse": DB_PATH.exists()}


@app.get("/races")
def races():
    con = db()
    try:
        return rows(con, """SELECT session_key, year, round, grand_prix, session_type, date, winner
                            FROM races ORDER BY date DESC""")
    finally:
        con.close()


@app.get("/races/{session_key}")
def race(session_key: int):
    con = db()
    try:
        info = rows(con, "SELECT * FROM races WHERE session_key = ?", [session_key])
        if not info:
            raise HTTPException(404, "Unknown session")
        results = rows(con, """SELECT r.position, r.driver, r.driver_name, r.team, d.team_colour, r.points,
                r.laps_completed, r.status, r.gap_to_leader,
                (SELECT count(*) FROM pit_stops p WHERE p.session_key = r.session_key AND p.driver = r.driver
                 AND p.tyre_change) AS stops
            FROM results r LEFT JOIN drivers d USING (session_key, driver)
            WHERE r.session_key = ? ORDER BY r.position NULLS LAST, r.laps_completed DESC""", [session_key])
        stints = rows(con, """SELECT driver, stint_number, compound, lap_start, lap_end, laps, tyre_age_at_start
            FROM stints WHERE session_key = ? ORDER BY driver, stint_number""", [session_key])
        fastest = rows(con, """SELECT driver, lap_number, lap_time_s FROM laps WHERE session_key = ?
            AND lap_time_s IS NOT NULL ORDER BY lap_time_s LIMIT 1""", [session_key])
        deg = rows(con, "SELECT compound, stints, deg_s_per_lap FROM tyre_degradation WHERE session_key = ?",
                   [session_key])
        return {"race": info[0], "results": results, "stints": stints,
                "fastest_lap": fastest[0] if fastest else None, "degradation": deg,
                "pit_loss_s": analytics.pit_loss(con, session_key)}
    finally:
        con.close()


@app.get("/races/{session_key}/laps")
def race_laps(session_key: int, drivers: str = ""):
    codes = [d.strip().upper() for d in drivers.split(",") if d.strip()][:4]
    con = db()
    try:
        if not codes:
            codes = [r[0] for r in con.execute("""SELECT driver FROM results WHERE session_key = ?
                AND position IS NOT NULL ORDER BY position LIMIT 3""", [session_key]).fetchall()]
        data = rows(con, f"""SELECT driver, lap_number, lap_time_s, compound, tyre_age_laps, is_clean, neutralised,
                is_pit_in_lap, is_pit_out_lap FROM laps WHERE session_key = ? AND driver IN ({','.join('?' * len(codes))})
            ORDER BY driver, lap_number""", [session_key, *codes])
        return {"drivers": codes, "laps": data}
    finally:
        con.close()


class SimRequest(BaseModel):
    pit_loss_s: float | None = Field(None, ge=5, le=60)
    deg: dict[str, float] | None = None


@app.post("/races/{session_key}/simulate")
def simulate(session_key: int, req: SimRequest):
    """One- and two-stop strategies from this race's measured tyre model; deg and pit loss can be overridden."""
    con = db()
    try:
        info = con.execute("SELECT laps, session_type FROM races WHERE session_key = ?", [session_key]).fetchone()
        if not info:
            raise HTTPException(404, "Unknown session")
        model = analytics.race_tyre_model(con, session_key)
        measured_loss = analytics.pit_loss(con, session_key)
        actual = rows(con, """SELECT r.position, r.driver, list(s.compound ORDER BY s.stint_number) AS compounds,
                list(s.lap_end ORDER BY s.stint_number) AS stint_ends
            FROM results r JOIN stints s USING (session_key, driver)
            WHERE r.session_key = ? AND r.position <= 5 GROUP BY 1, 2 ORDER BY 1""", [session_key])
    finally:
        con.close()
    if req.deg:
        model["deg"].update({k.upper(): max(0.0, min(v, 1.0)) for k, v in req.deg.items() if k.upper() in model["deg"]})
    loss = req.pit_loss_s or measured_loss or 22.0
    plans = analytics.simulate(info[0], model, loss)
    return {"laps": info[0], "pit_loss_s": loss, "measured_pit_loss_s": measured_loss, "model": model,
            "plans": plans[:8], "actual_top5": actual}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=300)


@app.post("/ask")
def ask_engineer(req: AskRequest, request: Request):
    rate_limit(request)
    if not DB_PATH.exists():
        raise HTTPException(503, "Warehouse not built yet")
    return ask(req.question)


@app.post("/races/{session_key}/debrief")
def race_debrief(session_key: int, request: Request):
    """AI debrief from computed facts; cached per race so it is generated once."""
    cache = DEBRIEF_DIR / f"{session_key}.json"
    if cache.exists():
        return json.loads(cache.read_text()) | {"cached": True}
    rate_limit(request)
    out = debrief(session_key)
    DEBRIEF_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out | {"cached": False}


@app.get("/quality")
def quality():
    con = db()
    try:
        checks = rows(con, "SELECT check_name, description, value, target, passed, checked_at::VARCHAR AS checked_at FROM staging.data_quality")
        counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                  for t in ("races", "results", "laps", "stints", "pit_stops", "history_results")}
        span = con.execute("SELECT min(season), max(season) FROM history_results").fetchone()
        return {"checks": checks, "counts": counts, "history_span": span}
    finally:
        con.close()


@app.get("/eval")
def eval_results():
    path = ROOT / "docs" / "eval_results.json"
    if not path.exists():
        raise HTTPException(404, "Run python -m tests.test_eval first")
    return json.loads(path.read_text())


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
