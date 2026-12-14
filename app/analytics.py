"""Race analysis models: tyre degradation, pit-stop loss and a one-stop vs two-stop strategy simulator.

Tyre degradation (per stint):
    lap_time = base + deg * tyre_age - fuel_effect * lap_number
Fuel burn makes a car faster lap by lap, which hides tyre wear, so the fuel effect is added back
(FUEL_EFFECT_S_PER_LAP, an assumption) before fitting a line of lap time against tyre age. Only
"clean" laps are used: no lap 1, no pit in/out laps, nothing behind a safety car, nothing slower than
107% of the driver's median. Laps more than 1 s off the first fit are dropped and the line refitted.

Pit loss (per stop):  in-lap + out-lap - 2 x the driver's median clean lap in that race.
"""
from itertools import product

import numpy as np

from app.config import FUEL_EFFECT_S_PER_LAP

DRY = ("SOFT", "MEDIUM", "HARD")
MIN_CLEAN_LAPS = 6
DEFAULT_OFFSET = {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.4}  # s/lap on new tyres, used if a race lacks data
DEFAULT_DEG = {"SOFT": 0.12, "MEDIUM": 0.07, "HARD": 0.04}
DEG_BOUNDS = (0.005, 0.5)  # s/lap; outside this a measurement is noise, not tyre wear
OFFSET_BOUNDS = {"SOFT": (-1.5, 0.0), "HARD": (0.0, 1.5)}  # new-tyre pace vs medium, s/lap


def fit_stint(lap_numbers, tyre_ages, lap_times, fuel=FUEL_EFFECT_S_PER_LAP) -> dict | None:
    """Fuel-corrected linear fit of lap time vs tyre age. Returns deg (s/lap), intercept, r2, laps used."""
    lap_numbers, ages, times = map(np.asarray, (lap_numbers, tyre_ages, lap_times))
    if len(times) < MIN_CLEAN_LAPS or np.ptp(ages) < 3:
        return None
    y = times + fuel * lap_numbers
    slope, intercept = np.polyfit(ages, y, 1)
    keep = np.abs(y - (slope * ages + intercept)) <= 1.0
    if keep.sum() >= MIN_CLEAN_LAPS and not keep.all():
        ages, y, lap_numbers = ages[keep], y[keep], lap_numbers[keep]
        slope, intercept = np.polyfit(ages, y, 1)
    pred = slope * ages + intercept
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(((y - pred) ** 2).sum()) / ss_tot if ss_tot else 0.0
    # Intercept at the stint's first lap number, so stints from different parts of the race compare fairly
    return {"deg": float(slope), "intercept": float(intercept), "r2": r2, "laps_used": int(len(ages))}


def build_degradation(con) -> None:
    rows = con.execute("""
        SELECT session_key, driver, team, stint_number, compound, lap_number, tyre_age_laps, lap_time_s
        FROM laps WHERE is_clean AND compound IN ('SOFT','MEDIUM','HARD') AND tyre_age_laps IS NOT NULL
        ORDER BY session_key, driver, stint_number, lap_number""").fetchall()
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(r[:5], []).append(r[5:])
    out = []
    for (sk, driver, team, stint, compound), laps in groups.items():
        f = fit_stint([l[0] for l in laps], [l[1] for l in laps], [l[2] for l in laps])
        if f:
            out.append((sk, driver, team, stint, compound, f["laps_used"], round(f["deg"], 4),
                        round(f["intercept"], 3), round(f["r2"], 3)))
    con.execute("""CREATE OR REPLACE TABLE stint_degradation (session_key INT, driver VARCHAR, team VARCHAR,
        stint_number INT, compound VARCHAR, clean_laps INT, deg_s_per_lap DOUBLE, fuel_corrected_base_s DOUBLE,
        r2 DOUBLE)""")
    if out:
        con.executemany("INSERT INTO stint_degradation VALUES (?,?,?,?,?,?,?,?,?)", out)
    # Per race and compound: the median stint, ignoring stints whose slope is clearly noise
    con.execute("""CREATE OR REPLACE TABLE tyre_degradation AS
        SELECT session_key, compound, count(*) AS stints,
               round(median(deg_s_per_lap), 3) AS deg_s_per_lap,
               round(median(clean_laps), 1) AS median_clean_laps
        FROM stint_degradation WHERE deg_s_per_lap BETWEEN -0.1 AND 0.6
        GROUP BY 1, 2 ORDER BY 1, 2""")


def pit_loss(con, session_key: int) -> float | None:
    """Median time lost per green-flag stop: in-lap + out-lap minus two normal laps."""
    v = con.execute("""
        WITH pace AS (SELECT driver, median(lap_time_s) AS normal FROM laps
                      WHERE session_key = ? AND is_clean GROUP BY 1),
        stops AS (SELECT p.driver, p.lap_number FROM pit_stops p
                  WHERE p.session_key = ? AND NOT p.under_neutralisation)
        SELECT median(i.lap_time_s + o.lap_time_s - 2 * pace.normal)
        FROM stops s
        JOIN laps i ON i.session_key = ? AND i.driver = s.driver AND i.lap_number = s.lap_number
        JOIN laps o ON o.session_key = ? AND o.driver = s.driver AND o.lap_number = s.lap_number + 1
        JOIN pace ON pace.driver = s.driver
        WHERE i.lap_time_s IS NOT NULL AND o.lap_time_s IS NOT NULL""", [session_key] * 4).fetchone()[0]
    return None if v is None or not 10 < v < 45 else round(float(v), 2)


def race_tyre_model(con, session_key: int) -> dict:
    """Degradation and new-tyre pace offset per compound for one race, with defaults where data is thin."""
    # A few stints can give a nonsense slope (e.g. 2025 Hungary: soft -0.05 s/lap from three stints), and the
    # simulator would then run softs for 60 laps. Keep a measurement only if it is physically plausible.
    deg = {c: d for c, d in con.execute(
        "SELECT compound, deg_s_per_lap FROM tyre_degradation WHERE session_key = ? AND stints >= 3",
        [session_key]).fetchall() if DEG_BOUNDS[0] <= d <= DEG_BOUNDS[1]}
    # Pace offset: for drivers who used two compounds, compare their fuel-corrected base pace
    rows = con.execute("""SELECT driver, compound, median(fuel_corrected_base_s) FROM stint_degradation
        WHERE session_key = ? GROUP BY 1, 2""", [session_key]).fetchall()
    by_driver: dict[str, dict] = {}
    for driver, compound, base in rows:
        by_driver.setdefault(driver, {})[compound] = base
    diffs = {c: [] for c in DRY}
    for comp in by_driver.values():
        if "MEDIUM" in comp:
            for c, base in comp.items():
                diffs[c].append(base - comp["MEDIUM"])
    measured = {c: round(float(np.median(diffs[c])), 3) for c in DRY if len(diffs[c]) >= 3}
    # Track evolution confounds this comparison (later stints run on a faster, rubbered-in track, and hards
    # are usually run late), so a measured offset is only kept if it respects SOFT < MEDIUM < HARD.
    for c, (lo, hi) in OFFSET_BOUNDS.items():
        if c in measured and not lo <= measured[c] <= hi:
            del measured[c]
    offset = {c: measured.get(c, DEFAULT_OFFSET[c]) for c in DRY}
    return {
        "deg": {c: deg.get(c, DEFAULT_DEG[c]) for c in DRY},
        "offset": offset,
        "measured": {"deg": sorted(deg), "offset": sorted(c for c in measured if c != "MEDIUM")},
    }


def stint_time(compound: str, laps: int, model: dict) -> float:
    """Time of a stint on new tyres, relative to a lap on new mediums (ages 0..laps-1)."""
    return laps * model["offset"][compound] + model["deg"][compound] * laps * (laps - 1) / 2


def simulate(total_laps: int, model: dict, loss: float, max_stops: int = 2, min_stint: int = 8) -> list[dict]:
    """Enumerate 1- and 2-stop strategies (at least two dry compounds, as the rules require) and their pit laps."""
    plans = []
    for stops in range(1, max_stops + 1):
        for compounds in product(DRY, repeat=stops + 1):
            if len(set(compounds)) < 2:
                continue
            best = None
            for cuts in _pit_laps(total_laps, stops, min_stint):
                bounds = [0, *cuts, total_laps]
                t = sum(stint_time(c, bounds[i + 1] - bounds[i], model) for i, c in enumerate(compounds))
                t += loss * stops
                if best is None or t < best[0]:
                    best = (t, cuts)
            if best:
                plans.append({"stops": stops, "compounds": list(compounds), "pit_laps": list(best[1]),
                              "time_s": round(best[0], 2)})
    # The model has no fuel or track-evolution term, so stint order does not change the time: keep one
    # plan per set of compounds (the first found, which pits earliest for the softer tyre).
    plans.sort(key=lambda p: p["time_s"])
    seen, unique = set(), []
    for p in plans:
        key = (p["stops"], tuple(sorted(p["compounds"])))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    plans = unique
    fastest = plans[0]["time_s"] if plans else 0
    for p in plans:
        p["delta_s"] = round(p["time_s"] - fastest, 2)
    return plans


def _pit_laps(total: int, stops: int, min_stint: int):
    if stops == 1:
        for a in range(min_stint, total - min_stint + 1):
            yield (a,)
    else:
        for a in range(min_stint, total - 2 * min_stint + 1):
            for b in range(a + min_stint, total - min_stint + 1):
                yield (a, b)
