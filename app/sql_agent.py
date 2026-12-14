"""Ask the race engineer: plain-English questions -> SQL over the warehouse -> answer + table.

Guardrails (defence in depth; none relies on the model behaving):
  1. Parse with sqlglot: exactly one statement, and it must be a SELECT (CTEs and UNIONs allowed).
  2. Every table must be one of the analysis tables (staging and system tables are invisible).
  3. No file/network/system functions (read_csv, glob, getenv, ...), no string-literal tables.
  4. A LIMIT is added or capped.
  5. Executed on a read-only connection with external access disabled and settings locked,
     interrupted after a timeout.
The model gets one retry with the database error if its first query fails.
"""
import re
import threading
from decimal import Decimal
import time

import duckdb
import sqlglot
from sqlglot import exp

from app.config import DB_PATH, SQL_MODEL
from app.llm import chat

ALLOWED_TABLES = {"races", "drivers", "results", "stints", "laps", "pit_stops", "history_results",
                  "tyre_degradation", "stint_degradation"}
BLOCKED_FUNCS = re.compile(r"^(read_|glob$|getenv$|current_setting$|query$|query_table$|duckdb_|pragma_|"
                           r"sniff_|parquet_|iceberg_|delta_|sqlite_|postgres_|mysql_|http|load_|install_|"
                           r"from_csv|copy|attach|export_|import_|which_secret|set_)", re.I)
MAX_ROWS = 200
TIMEOUT_S = 5.0

SCHEMA_DOC = """Tables (DuckDB). Driver codes are 3 letters (VER, NOR, LEC, HAM...). Times are in seconds.

races(session_key, year, round, grand_prix, session_type, circuit, country, date, laps, winner, winning_team,
      air_temp_c, track_temp_c, rain, safety_cars, virtual_safety_cars, red_flags)
  One row per race session 2024-2026. session_type is 'Race' (Grand Prix) or 'Sprint'.
  grand_prix like 'Monaco Grand Prix'; round = Grand Prix round in that year; winner = driver code.
drivers(session_key, driver_number, driver, driver_name, team, team_colour)   -- who drove in each session
results(session_key, driver, driver_name, team, position, points, laps_completed, status, race_time_s, gap_to_leader)
  status is 'Finished', 'DNF', 'DNS' or 'DSQ'; position NULL if not classified.
stints(session_key, driver, team, stint_number, compound, lap_start, lap_end, laps, tyre_age_at_start)
  compound is 'SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE' or 'WET'.
laps(session_key, driver, team, lap_number, lap_time_s, sector1_s, sector2_s, sector3_s, speed_trap_kph,
     is_pit_out_lap, is_pit_in_lap, compound, stint_number, tyre_age_laps, neutralised, is_clean)
  neutralised = run behind a safety car / VSC / red flag. is_clean = representative racing lap
  (no lap 1, no pit laps, not neutralised, within 107% of the driver's median). Use is_clean for pace questions.
pit_stops(session_key, driver, team, lap_number, pit_lane_time_s, stationary_time_s, under_neutralisation, tyre_change)
  One row per pit-lane visit. A pit stop means tyre_change = true (drive-throughs are false): count stops with that.
  pit_lane_time_s = entry to exit, always present. stationary_time_s = time stood in the box, only recorded from
  late 2024 on; for averages or records of stationary time ignore rows where it is NULL.
tyre_degradation(session_key, compound, stints, deg_s_per_lap, median_clean_laps)
  deg_s_per_lap = median seconds lost per lap of tyre age (fuel-corrected) in that race.
stint_degradation(session_key, driver, team, stint_number, compound, clean_laps, deg_s_per_lap,
                  fuel_corrected_base_s, r2)
history_results(season, round, race_name, date, circuit_id, circuit_name, country, driver_code, driver_name,
                constructor, grid, position, points, laps, status)
  Grand Prix results 2000-2026 (no sprints). position NULL if not classified. Use this for questions
  before 2024 or across many seasons. race_name like 'Monaco Grand Prix'.
  driver_code is NOT unique across eras (MSC = both Michael and Mick Schumacher) and some older drivers have none,
  so for a named driver in history_results filter on driver_name ILIKE '%First%Last%' instead of guessing a code.

Join the 2024-2026 tables on session_key. Fastest lap = min(lap_time_s)."""

SYSTEM = f"""You write one DuckDB SQL SELECT query that answers a question about Formula 1 data.

{SCHEMA_DOC}

Rules:
- Return only the SQL in a ```sql block. One SELECT statement (CTEs allowed). Never modify data.
- Use only the tables above. Prefer the 2024-2026 tables for anything lap, tyre or pit related.
- Return the columns needed to answer, with readable names; round seconds to 3 decimals.
- "This year" / "latest season" means the most recent year in races. "Last race" means the latest race by date.
- If the question cannot be answered from these tables, return: SELECT 'not available' AS answer"""

ANSWER = """Answer the question in one to three sentences using ONLY the query result below.
Use the exact numbers from the result. If the result is empty or says 'not available', say the data does not
answer it. Do not mention SQL."""


class UnsafeQuery(ValueError):
    pass


def check_sql(sql: str) -> str:
    """Validate and normalise a query. Raises UnsafeQuery. Returns the SQL with a safe LIMIT."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeQuery(f"could not parse SQL: {str(e).splitlines()[0]}")
    if len(statements) != 1:
        raise UnsafeQuery("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeQuery(f"only SELECT queries are allowed, got {tree.key.upper()}")
    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command,
                             exp.Copy, exp.Attach, exp.Detach, exp.Pragma, exp.Set, exp.Use, exp.Merge)):
            raise UnsafeQuery(f"{node.key.upper()} is not allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise UnsafeQuery("tables must be named, not functions or file paths")
        if t.args.get("db") and t.db.lower() not in ("main",) or t.args.get("catalog"):
            raise UnsafeQuery(f"schema '{t.db}' is not allowed")
        name = t.name.lower()
        if name not in ALLOWED_TABLES and name not in ctes:
            raise UnsafeQuery(f"table '{t.name}' is not allowed")
    for f in tree.find_all(exp.Func):
        name = f.sql_name() if not isinstance(f, exp.Anonymous) else f.name
        if BLOCKED_FUNCS.match(name or ""):
            raise UnsafeQuery(f"function {name} is not allowed")
    limit = tree.args.get("limit")
    if limit is None or not isinstance(limit.expression, exp.Literal) or int(limit.expression.this) > MAX_ROWS:
        tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect="duckdb")


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
    except duckdb.InvalidInputException:
        # Connections in one process share the database instance, so an earlier connection may already
        # have locked it. That is only acceptable if file and network access are off.
        pass
    if con.execute("SELECT current_setting('enable_external_access')").fetchone()[0] is not False:
        con.close()
        raise UnsafeQuery("could not lock down the database connection")
    return con


def run_sql(sql: str, timeout: float = TIMEOUT_S) -> dict:
    """Run an already-checked query on a locked-down read-only connection."""
    con = _connect()
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
    except duckdb.InterruptException:
        raise UnsafeQuery(f"query took longer than {timeout:.0f} s")
    finally:
        timer.cancel()
        con.close()
    return {"columns": columns, "rows": [[_jsonable(v) for v in r] for r in rows]}


def _jsonable(v):
    if isinstance(v, Decimal):
        v = float(v)
    if isinstance(v, float):
        return round(v, 3)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def clean_text(text: str) -> str:
    """Normalise the odd spaces and hyphens some models emit (narrow no-break space, non-breaking hyphen)."""
    for bad, good in {"\u202f": " ", "\u00a0": " ", "\u2011": "-", "\u2009": " "}.items():
        text = text.replace(bad, good)
    return text.strip()


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";")


def ask(question: str, explain: bool = True) -> dict:
    """Question -> {sql, columns, rows, answer, error, attempts, metrics}."""
    started = time.perf_counter()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    tokens, attempts, sql, error = 0, 0, None, None
    result = None
    for attempt in range(2):
        attempts += 1
        reply = chat(messages, model=SQL_MODEL)
        tokens += reply["prompt_tokens"] + reply["completion_tokens"]
        sql = extract_sql(reply["text"])
        try:
            safe = check_sql(sql)
            result = run_sql(safe)
            sql, error = safe, None
            break
        except (UnsafeQuery, duckdb.Error) as e:
            error = f"{type(e).__name__}: {e}"
            if isinstance(e, UnsafeQuery) and "not allowed" in str(e):
                break  # a guardrail refusal is final: no retry that could probe around it
            messages += [{"role": "assistant", "content": reply["text"]},
                         {"role": "user", "content": f"That query failed: {str(e)[:400]}. Write a corrected query."}]
    answer = None
    if result is not None and explain:
        preview = "\n".join([" | ".join(result["columns"])] + [" | ".join(map(str, r)) for r in result["rows"][:30]])
        reply = chat([{"role": "system", "content": ANSWER},
                      {"role": "user", "content": f"Question: {question}\n\nResult:\n{preview}"}], model=SQL_MODEL)
        tokens += reply["prompt_tokens"] + reply["completion_tokens"]
        answer = clean_text(reply["text"])
    return {"question": question, "sql": sql, "columns": result["columns"] if result else [],
            "rows": result["rows"] if result else [], "answer": answer, "error": error, "attempts": attempts,
            "metrics": {"model": SQL_MODEL, "tokens": tokens, "ms": round((time.perf_counter() - started) * 1000)}}
