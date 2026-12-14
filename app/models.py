"""Transform: staging tables -> analysis tables ("marts") in the main schema.

The marts are what the charts, the analysis and the SQL assistant read. Staging stays in its own
schema and is never exposed to the assistant.

Run:  python -m app.models   (after python -m app.ingest)
"""
import duckdb

from app.config import DB_PATH

MARTS_SQL = """
-- Laps run behind a safety car, a virtual safety car or a red flag (plus the lap after it ends).
CREATE OR REPLACE TABLE staging.neutralised_laps AS
WITH ev AS (
    SELECT session_key, ts, lap_number,
        CASE WHEN message LIKE 'SAFETY CAR DEPLOYED%' THEN 'SC_START'
             WHEN message LIKE 'SAFETY CAR IN THIS LAP%' THEN 'SC_END'
             -- 2026 messages say 'VSC DEPLOYED' / 'RED FLAG - RACE SUSPENDED' (no flag field)
             WHEN message LIKE 'VIRTUAL SAFETY CAR DEPLOYED%' OR message LIKE 'VSC DEPLOYED%' THEN 'VSC_START'
             WHEN message LIKE 'VIRTUAL SAFETY CAR ENDING%' OR message LIKE 'VSC ENDING%' THEN 'VSC_END'
             WHEN flag = 'RED' OR message LIKE 'RED FLAG%' THEN 'RED' END AS ev
    FROM staging.race_control
    WHERE lap_number IS NOT NULL
), periods AS (
    SELECT s.session_key, split_part(s.ev, '_', 1) AS kind, s.lap_number AS start_lap,
        coalesce((SELECT min(e.lap_number) FROM ev e
                  WHERE e.session_key = s.session_key AND e.ev = replace(s.ev, 'START', 'END') AND e.ts > s.ts),
                 s.lap_number) AS end_lap
    FROM ev s WHERE s.ev IN ('SC_START', 'VSC_START')
    UNION ALL
    SELECT session_key, 'RED', lap_number, lap_number FROM ev WHERE ev = 'RED'
)
SELECT DISTINCT session_key, unnest(generate_series(start_lap, end_lap + 1)) AS lap_number, kind
FROM periods;

CREATE OR REPLACE TABLE races AS
WITH race_rounds AS (
    SELECT meeting_key, row_number() OVER (PARTITION BY year ORDER BY date_start) AS round
    FROM staging.sessions WHERE session_name = 'Race' AND session_key IN (SELECT session_key FROM staging.results)
    -- OpenF1 keeps scheduled races that did not take place (2026 Bahrain and Saudi Arabia) with no data;
    -- counting them would shift every later round number.
), w AS (
    SELECT session_key, round(avg(air_temperature), 1) AS air_temp_c, round(avg(track_temperature), 1) AS track_temp_c,
           coalesce(avg(rainfall::INT), 0) >= 0.05 AS rain  -- wet for at least 5% of readings, not one stray sample
    FROM staging.weather GROUP BY 1
), rc AS (
    SELECT session_key,
        count(*) FILTER (WHERE message LIKE 'SAFETY CAR DEPLOYED%') AS safety_cars,
        count(*) FILTER (WHERE message LIKE 'VIRTUAL SAFETY CAR DEPLOYED%' OR message LIKE 'VSC DEPLOYED%')
            AS virtual_safety_cars,
        count(*) FILTER (WHERE flag = 'RED' OR message LIKE 'RED FLAG%') AS red_flags
    FROM staging.race_control GROUP BY 1
), win AS (
    SELECT r.session_key, d.code AS winner, d.team AS winning_team
    FROM staging.results r JOIN staging.drivers d USING (session_key, driver_number) WHERE r.position = 1
)
SELECT s.session_key, s.year, rr.round, s.meeting_name AS grand_prix, s.session_name AS session_type,
       s.circuit, s.country, s.date_start::DATE AS date,
       (SELECT max(lap_number) FROM staging.laps l WHERE l.session_key = s.session_key) AS laps,
       win.winner, win.winning_team, w.air_temp_c, w.track_temp_c, coalesce(w.rain, false) AS rain,
       coalesce(rc.safety_cars, 0) AS safety_cars, coalesce(rc.virtual_safety_cars, 0) AS virtual_safety_cars,
       coalesce(rc.red_flags, 0) AS red_flags
FROM staging.sessions s
LEFT JOIN race_rounds rr USING (meeting_key)
LEFT JOIN w USING (session_key) LEFT JOIN rc USING (session_key) LEFT JOIN win USING (session_key)
WHERE s.session_key IN (SELECT session_key FROM staging.results)
ORDER BY s.date_start;

CREATE OR REPLACE TABLE drivers AS
-- OpenF1 writes surnames in capitals ('Max VERSTAPPEN'); store them as 'Max Verstappen'
SELECT session_key, driver_number, code AS driver, array_to_string(list_transform(string_split(full_name, ' '), lambda w: CASE WHEN length(w) > 1 AND w = upper(w) THEN upper(w[1]) || lower(w[2:]) ELSE w END), ' ') AS driver_name, team, team_colour
FROM staging.drivers;

CREATE OR REPLACE TABLE results AS
SELECT r.session_key, d.code AS driver, array_to_string(list_transform(string_split(d.full_name, ' '), lambda w: CASE WHEN length(w) > 1 AND w = upper(w) THEN upper(w[1]) || lower(w[2:]) ELSE w END), ' ') AS driver_name, d.team, r.position, r.points,
       r.number_of_laps AS laps_completed,
       CASE WHEN r.dsq THEN 'DSQ' WHEN r.dns THEN 'DNS' WHEN r.dnf THEN 'DNF' ELSE 'Finished' END AS status,
       r.duration AS race_time_s, r.gap_to_leader
FROM staging.results r JOIN staging.drivers d USING (session_key, driver_number);

-- OpenF1 sometimes splits one set of tyres into several stints (e.g. a race finishing behind the safety car:
-- 2025 Canada shows every driver "stopping" on laps 66-69). A stint on the same compound whose tyre age carries
-- on exactly from the previous one is the same set, so merge it. A fresh set starts at 0 and a used set from
-- qualifying at its own age, so real changes (red-flag swaps included) stay separate.
CREATE OR REPLACE TABLE staging.stints_merged AS
WITH s AS (
    SELECT session_key, driver_number, stint_number, compound, lap_start, lap_end, tyre_age_at_start,
        CASE WHEN compound = lag(compound) OVER w
              AND tyre_age_at_start = lag(tyre_age_at_start + lap_end - lap_start + 1) OVER w  -- age carries on exactly
             THEN 0 ELSE 1 END AS new_set
    FROM staging.stints WHERE lap_start IS NOT NULL AND lap_end IS NOT NULL
    WINDOW w AS (PARTITION BY session_key, driver_number ORDER BY stint_number)
), g AS (
    SELECT *, sum(new_set) OVER (PARTITION BY session_key, driver_number ORDER BY stint_number) AS set_no FROM s
)
SELECT session_key, driver_number, set_no AS stint_number, any_value(compound) AS compound,
       min(lap_start) AS lap_start, max(lap_end) AS lap_end, arg_min(tyre_age_at_start, stint_number) AS tyre_age_at_start
FROM g GROUP BY session_key, driver_number, set_no;

CREATE OR REPLACE TABLE stints AS
SELECT st.session_key, d.code AS driver, d.team, st.stint_number, st.compound, st.lap_start, st.lap_end,
       st.lap_end - st.lap_start + 1 AS laps, st.tyre_age_at_start
FROM staging.stints_merged st JOIN staging.drivers d USING (session_key, driver_number);

CREATE OR REPLACE TABLE laps AS
WITH base AS (
    SELECT l.session_key, d.code AS driver, d.team, l.lap_number, l.lap_duration AS lap_time_s,
           l.s1 AS sector1_s, l.s2 AS sector2_s, l.s3 AS sector3_s, l.st_speed AS speed_trap_kph,
           coalesce(l.is_pit_out_lap, false) AS is_pit_out_lap,
           p.lap_number IS NOT NULL AS is_pit_in_lap,
           st.compound, st.stint_number, st.tyre_age_at_start + (l.lap_number - st.lap_start) AS tyre_age_laps,
           n.lap_number IS NOT NULL AS neutralised
    FROM staging.laps l
    JOIN staging.drivers d USING (session_key, driver_number)
    LEFT JOIN staging.stints_merged st ON st.session_key = l.session_key AND st.driver_number = l.driver_number
         AND l.lap_number BETWEEN st.lap_start AND st.lap_end
    LEFT JOIN (SELECT DISTINCT session_key, driver_number, lap_number FROM staging.pit) p
         ON p.session_key = l.session_key AND p.driver_number = l.driver_number AND p.lap_number = l.lap_number
    LEFT JOIN (SELECT DISTINCT session_key, lap_number FROM staging.neutralised_laps) n
         ON n.session_key = l.session_key AND n.lap_number = l.lap_number
    QUALIFY row_number() OVER (PARTITION BY l.session_key, l.driver_number, l.lap_number
                               ORDER BY st.stint_number DESC NULLS LAST) = 1
)
SELECT *,
    lap_time_s IS NOT NULL AND lap_number > 1 AND NOT is_pit_out_lap AND NOT is_pit_in_lap AND NOT neutralised
    AND lap_time_s < 1.07 * quantile_cont(lap_time_s, 0.5) OVER (PARTITION BY session_key, driver) AS is_clean
FROM base;

CREATE OR REPLACE TABLE pit_stops AS
SELECT p.session_key, d.code AS driver, d.team, p.lap_number, p.lane_duration AS pit_lane_time_s,
       p.stop_duration AS stationary_time_s,
       EXISTS (SELECT 1 FROM staging.neutralised_laps n
               WHERE n.session_key = p.session_key AND n.lap_number = p.lap_number) AS under_neutralisation,
       -- a real stop: new tyres start on this lap or the next (drive-throughs and phantom entries do not)
       EXISTS (SELECT 1 FROM staging.stints_merged m WHERE m.session_key = p.session_key
               AND m.driver_number = p.driver_number AND m.stint_number > 1
               AND m.lap_start BETWEEN p.lap_number AND p.lap_number + 1) AS tyre_change
FROM staging.pit p JOIN staging.drivers d USING (session_key, driver_number);

CREATE OR REPLACE TABLE history_results AS
SELECT season, round, race_name, date, circuit_id, circuit_name, country, driver_code, driver_name, constructor,
       grid, position, points, laps, status
FROM staging.history_results;
"""

MARTS = ["races", "drivers", "results", "stints", "laps", "pit_stops", "history_results",
         "tyre_degradation", "stint_degradation"]


def build(con=None) -> dict:
    own = con is None
    con = con or duckdb.connect(str(DB_PATH))
    con.execute(MARTS_SQL)
    from app.analytics import build_degradation  # numpy model, writes two more tables
    build_degradation(con)
    from app.quality import run as run_quality
    counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in MARTS}
    checks = run_quality(con)
    counts["quality_checks_passed"] = f"{sum(c['passed'] for c in checks)}/{len(checks)}"
    if own:
        con.close()
    return counts


if __name__ == "__main__":
    print(build())
