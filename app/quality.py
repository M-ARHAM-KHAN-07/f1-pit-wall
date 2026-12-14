"""Data-quality checks run after every build. Results are stored in data_quality and shown in the UI.

Includes a cross-source reconciliation: the race winner from OpenF1 must match the winner in
Jolpica's independent results for the same season and round.
"""
import duckdb

from app.config import DB_PATH

# Gaps that are in the source itself, re-checked against the live API (Dec 2026). Documented, not hidden.
KNOWN_GAPS = {10033: "2025 Miami Grand Prix: OpenF1 serves 559 lap rows, about 55% of the race"}

CHECKS = [
    ("Every race has results",
     "Each race session has at least 15 classified or retired drivers",
     """SELECT count(*) FROM races r WHERE (SELECT count(*) FROM results x WHERE x.session_key = r.session_key) < 15""",
     0),
    ("Every race has lap data",
     "Lap times exist for at least 15 drivers in each race",
     """SELECT count(*) FROM races r
        WHERE (SELECT count(DISTINCT driver) FROM laps l WHERE l.session_key = r.session_key) < 15""", 0),
    ("No duplicate laps",
     "One row per session, driver and lap",
     """SELECT count(*) FROM (SELECT session_key, driver, lap_number FROM laps GROUP BY ALL HAVING count(*) > 1)""", 0),
    ("Lap coverage per race",
     "Races missing more than 2% of their laps (gaps in each driver's lap numbers). Known source gaps are "
     "listed in KNOWN_GAPS and not counted",
     """SELECT count(*) FROM (SELECT session_key, sum(max_l - min_l + 1 - n) / sum(max_l - min_l + 1) AS missing
        FROM (SELECT session_key, driver, max(lap_number) max_l, min(lap_number) min_l, count(*) n FROM laps GROUP BY ALL)
        GROUP BY 1) WHERE missing > 0.02 AND session_key NOT IN ({known})""", 0),
    ("Laps matched to a tyre stint (%)",
     "Share of laps whose compound is known from the stint data (target: at least 97%)",
     """SELECT round(100.0 * count(compound) / count(*), 1) FROM laps""", ">=97"),
    ("Plausible lap times",
     "Green-flag laps between 55 s and 300 s (red-flag laps include the stoppage; pit-out laps can include garage repairs)",
     """SELECT count(*) FROM laps WHERE NOT neutralised AND NOT is_pit_out_lap AND lap_time_s IS NOT NULL
        AND lap_time_s NOT BETWEEN 55 AND 300""", 0),
    ("Winners agree across sources",
     "OpenF1 race winner = Jolpica winner for the same season and round (Grand Prix only)",
     """SELECT count(*) FROM races r JOIN history_results h ON h.season = r.year AND h.round = r.round
        AND h.position = 1 WHERE r.session_type = 'Race' AND r.winner <> h.driver_code""", 0),
]


def run(con=None) -> list[dict]:
    own = con is None
    con = con or duckdb.connect(str(DB_PATH))
    out = []
    for name, description, sql, target in CHECKS:
        value = con.execute(sql.replace("{known}", ",".join(map(str, KNOWN_GAPS)) or "NULL")).fetchone()[0]
        ok = float(value) >= float(target[2:]) if isinstance(target, str) else value == target
        out.append({"check": name, "description": description, "value": value, "target": target, "passed": ok})
    con.execute("CREATE OR REPLACE TABLE staging.data_quality (check_name VARCHAR, description VARCHAR, "
                "value DOUBLE, target VARCHAR, passed BOOLEAN, checked_at TIMESTAMPTZ)")
    con.executemany("INSERT INTO staging.data_quality VALUES (?,?,?,?,?, now())",
                    [(c["check"], c["description"], c["value"], str(c["target"]), c["passed"]) for c in out])
    if own:
        con.close()
    return out


if __name__ == "__main__":
    for c in run():
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['value']} (target {c['target']})")
