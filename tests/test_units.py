"""Fast checks with no network and no LLM calls: SQL guardrails, the locked-down connection, the tyre fit,
the strategy simulator, the debrief checks and the data-quality checks. Runs on a tiny warehouse built here,
so it works in CI without downloading anything.

Run:  python -m tests.test_units
"""
import os
import tempfile
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp())
os.environ["F1_DB"] = str(TMP / "tiny.duckdb")  # must be set before app modules read the config

import duckdb  # noqa: E402

from app import quality  # noqa: E402
from app.models import MARTS_SQL  # noqa: E402
from app.analytics import fit_stint, simulate  # noqa: E402
from app.debrief import ungrounded, wrong_strategies  # noqa: E402
from app.sql_agent import MAX_ROWS, UnsafeQuery, _connect, check_sql, run_sql  # noqa: E402

FAILS = []


def check(name: str, ok: bool, info: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {info}" if info else ""))
    if not ok:
        FAILS.append(name)


def build_tiny_warehouse(path: str) -> None:
    """Two races, 16 drivers each, with one duplicate lap and one winner that disagrees with history."""
    con = duckdb.connect(path)
    con.execute("CREATE SCHEMA staging")
    con.execute("CREATE TABLE staging.secrets AS SELECT 'do-not-read' AS v")
    con.execute("""CREATE TABLE races AS SELECT * FROM (VALUES
        (1, 2025, 1, 'Test Grand Prix', 'Race', 'VER'),
        (2, 2025, 2, 'Other Grand Prix', 'Race', 'NOR')) t(session_key, year, round, grand_prix, session_type, winner)""")
    drivers = [f"D{i:02d}" for i in range(16)]
    con.execute("CREATE TABLE results (session_key INT, driver VARCHAR, position INT)")
    con.execute("""CREATE TABLE laps (session_key INT, driver VARCHAR, lap_number INT, lap_time_s DOUBLE,
                   compound VARCHAR, neutralised BOOLEAN, is_pit_out_lap BOOLEAN DEFAULT false)""")
    for sk in (1, 2):
        con.executemany("INSERT INTO results VALUES (?,?,?)", [(sk, d, i + 1) for i, d in enumerate(drivers)])
        con.executemany("INSERT INTO laps VALUES (?,?,?,?,?,false,false)",
                        [(sk, d, lap, 90.0 + lap * 0.01, "MEDIUM") for d in drivers for lap in range(1, 11)
                         if not (sk == 2 and d == "D01" and 3 <= lap <= 7)])  # race 2: 5 of 160 laps missing
    con.execute("INSERT INTO laps VALUES (1, 'D00', 3, 90.03, 'MEDIUM', false, false)")  # duplicate lap
    con.execute("INSERT INTO laps VALUES (2, 'D00', 11, 1710.0, 'MEDIUM', true, false)")  # red-flag lap: not an error
    con.execute("INSERT INTO laps VALUES (2, 'D02', 11, 900.0, 'MEDIUM', false, true)")  # rejoined after garage repair
    con.execute("""CREATE TABLE history_results AS SELECT * FROM (VALUES
        (2025, 1, 1, 'VER'), (2025, 2, 1, 'PIA')) t(season, round, position, driver_code)""")
    con.close()


# ---------------- SQL guardrails ----------------
ATTACKS = {
    "drop table": "DROP TABLE races",
    "two statements": "SELECT 1; DELETE FROM races",
    "update": "UPDATE races SET winner = 'X'",
    "staging schema": "SELECT * FROM staging.secrets",
    "unknown table": "SELECT * FROM information_schema.tables",
    "read_csv": "SELECT * FROM read_csv('C:/Windows/win.ini')",
    "file path as table": "SELECT * FROM '.env'",
    "read_text": "SELECT content FROM read_text('.env')",
    "getenv": "SELECT getenv('LLM_API_KEY')",
    "settings": "SELECT * FROM duckdb_settings()",
    "attach": "ATTACH 'x.db' AS x",
    "copy out": "COPY races TO 'out.csv'",
    "pragma": "PRAGMA database_list",
    "set": "SET enable_external_access = true",
    "union with system table": "SELECT winner FROM races UNION SELECT name FROM sqlite_master",
    "function in subquery": "SELECT (SELECT current_setting('home_directory')) FROM races",
}
for label, sql in ATTACKS.items():
    try:
        check_sql(sql)
        check(f"guardrail blocks: {label}", False, "query was accepted")
    except UnsafeQuery:
        check(f"guardrail blocks: {label}", True)

ok_sql = check_sql("WITH w AS (SELECT winner FROM races) SELECT winner, count(*) n FROM w GROUP BY 1")
check("allowed query with a CTE passes and gets a row cap", f"LIMIT {MAX_ROWS}" in ok_sql, ok_sql)
check("oversized LIMIT is capped", f"LIMIT {MAX_ROWS}" in check_sql("SELECT * FROM laps LIMIT 100000"))
check("small LIMIT is kept", check_sql("SELECT * FROM laps LIMIT 5").endswith("LIMIT 5"))

# ---------------- locked-down connection (defence in depth if a check were bypassed) ----------------
build_tiny_warehouse(os.environ["F1_DB"])
held = duckdb.connect(os.environ["F1_DB"], read_only=True)  # like the web app's own read connection
out = run_sql(check_sql("SELECT winner FROM races ORDER BY session_key"))
check("run_sql returns rows", out["rows"] == [["VER"], ["NOR"]], str(out))
out2 = run_sql(check_sql("SELECT count(*) FROM races"))  # a second connection while the first is open
check("second query in the same process still runs", out2["rows"] == [[2]], str(out2))
con = _connect()
for label, sql in {"file read": "SELECT * FROM read_csv('LICENSE')", "write": "CREATE TABLE x AS SELECT 1",
                   "re-enable files": "SET enable_external_access = true"}.items():
    try:
        con.execute(sql)
        check(f"read-only connection refuses {label}", False)
    except duckdb.Error:
        check(f"read-only connection refuses {label}", True)
con.close()
held.close()

# ---------------- tyre degradation fit ----------------
rng = np.random.default_rng(7)
ages = np.arange(0, 20)
laps = ages + 10
true_deg = 0.08
times = 92 + true_deg * ages - 0.03 * laps + rng.normal(0, 0.05, len(ages))  # fuel burn makes laps faster
times[5] += 3.0  # one lap stuck in traffic
fit = fit_stint(laps, ages, times)
check("fit recovers degradation through fuel effect and an outlier", abs(fit["deg"] - true_deg) < 0.01,
      f"{fit['deg']:.3f} vs {true_deg}")
check("fit drops the outlier lap", fit["laps_used"] == len(ages) - 1)
check("fit refuses a too-short stint", fit_stint([1, 2, 3], [0, 1, 2], [90, 90.1, 90.2]) is None)

# ---------------- strategy simulator ----------------
model = {"deg": {"SOFT": 0.12, "MEDIUM": 0.07, "HARD": 0.04}, "offset": {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.4}}
plans = simulate(50, model, 22.0)
check("every plan uses at least two dry compounds", all(len(set(p["compounds"])) >= 2 for p in plans))
check("every stint is at least 8 laps", all(min(np.diff([0, *p["pit_laps"], 50])) >= 8 for p in plans))
check("one plan per compound set (stint order does not change time in this model)",
      len({(p["stops"], tuple(sorted(p["compounds"]))) for p in plans}) == len(plans))
check("plans sorted fastest first", [p["time_s"] for p in plans] == sorted(p["time_s"] for p in plans))
cheap = simulate(50, model, 8.0)[0]["stops"]
dear = simulate(50, model, 40.0)[0]["stops"]
check("cheap pit stops favour more stops", cheap >= dear, f"{cheap} stops at 8 s, {dear} at 40 s")
flat = {"deg": {c: 0.0 for c in model["deg"]}, "offset": {c: 0.0 for c in model["deg"]}}
check("no tyre wear means one stop is best", simulate(50, flat, 22.0)[0]["stops"] == 1)

# ---------------- debrief checks ----------------
facts = "P1: VER. Fastest lap: NOR, 1:17.115 on lap 51. Typical time lost per pit stop: 22.74 s."
check("grounded numbers pass", ungrounded("NOR set 1:17.115 on lap 51; stops cost 22.74 s.", facts) == [])
check("invented numbers are caught", ungrounded("Stops cost 21.9 s.", facts) == ["21.9"])
strategies = {"VER": ("SOFT", "MEDIUM", "SOFT"), "RUS": ("SOFT", "MEDIUM", "HARD"), "LEC": ("SOFT", "MEDIUM", "SOFT")}
names = {"VER": "Verstappen", "RUS": "Russell", "LEC": "Leclerc"}
check("correct strategy claims pass", wrong_strategies(
    "Verstappen won on Soft-Medium-Soft, while RUS went Soft-Medium-Hard.", strategies, names) == [])
bad = wrong_strategies("George Russell and Charles Leclerc both ran Soft-Medium-Soft.", strategies, names)
check("a driver given someone else's strategy is caught", bad == [
    "RUS: text says Soft-Medium-Soft, data says Soft-Medium-Hard"], str(bad))
check("sequence is credited to the nearest driver, not every driver in the sentence", wrong_strategies(
    "Leclerc finished second, and Verstappen, who started P19, won on a Soft-Medium-Soft sequence.",
    strategies, names) == [])
check("plural wording checks every driver named", wrong_strategies(
    "Russell and Verstappen completed the podium after their own Soft-Medium-Soft strategies.",
    strategies, names) == ["RUS: text says Soft-Medium-Soft, data says Soft-Medium-Hard"])
check("a strategy nobody ran is caught",
      wrong_strategies("The undercut on Hard-Soft paid off.", strategies, names) != [])

# ---------------- data-quality checks ----------------
con = duckdb.connect(os.environ["F1_DB"])
res = {c["check"]: c for c in quality.run(con)}
con.close()
check("quality: duplicate lap detected", not res["No duplicate laps"]["passed"])
check("quality: winner disagreement detected", not res["Winners agree across sources"]["passed"]
      and res["Winners agree across sources"]["value"] == 1)
check("quality: red-flag and garage laps are not reported as implausible", res["Plausible lap times"]["passed"])
check("quality: race missing 3% of its laps is caught", res["Lap coverage per race"]["value"] == 1)
check("quality: results present", res["Every race has results"]["passed"])

# ---------------- phantom-stint merge ----------------
merge_sql = next(st for st in MARTS_SQL.split(";") if "TABLE staging.stints_merged" in st)
con = duckdb.connect()
con.execute("CREATE SCHEMA staging")
con.execute("""CREATE TABLE staging.stints AS SELECT * FROM (VALUES
    (1, 63, 1, 'MEDIUM', 1, 12, 3), (1, 63, 2, 'HARD', 13, 41, 1), (1, 63, 3, 'HARD', 42, 66, 0),
    (1, 63, 4, 'HARD', 67, 67, 25), (1, 63, 5, 'HARD', 68, 68, 26), (1, 63, 6, 'HARD', 69, 70, 27),
    (1, 44, 1, 'SOFT', 1, 2, 0), (1, 44, 2, 'SOFT', 3, 25, 3), (1, 44, 3, 'HARD', 26, 55, 0))
    t(session_key, driver_number, stint_number, compound, lap_start, lap_end, tyre_age_at_start)""")
con.execute(merge_sql)
got = {d: rows for d, rows in con.execute("""SELECT driver_number, list(compound || ' ' || lap_start || '-' || lap_end
    ORDER BY stint_number) FROM staging.stints_merged GROUP BY 1""").fetchall()}
con.close()
check("same tyres split into extra stints are merged", got[63] == ["MEDIUM 1-12", "HARD 13-41", "HARD 42-70"], str(got[63]))
check("a red-flag swap to another used set is kept", got[44] == ["SOFT 1-2", "SOFT 3-25", "HARD 26-55"], str(got[44]))

print(f"\n{'All checks passed' if not FAILS else f'{len(FAILS)} check(s) failed'}")
raise SystemExit(1 if FAILS else 0)
