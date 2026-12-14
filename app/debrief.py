"""AI race debrief written only from computed facts, then checked: every number in the text must
appear in the facts. Numbers that do not are returned as `unverified` and highlighted in the UI.
"""
import re

import duckdb

from app.analytics import pit_loss, race_tyre_model
from app.config import DB_PATH, SQL_MODEL
from app.llm import chat
from app.sql_agent import clean_text

PROMPT = """You are an F1 race engineer writing a short debrief (120-170 words) for fans.
Use ONLY the facts below. Copy every number exactly as written in the facts (same decimals, same units).
Do not add any number, lap, time or statistic that is not in the facts. Cover: the result, how the race was
won (strategy, pace, safety cars), one notable drive, and the tyres. Plain prose, no headings, no bullet points.
When you describe a strategy, name one driver and copy that driver's compound sequence exactly from the facts,
written like Soft-Medium-Hard. Do not say other drivers did "the same" unless the facts show identical sequences."""


def _fmt_time(s: float | None) -> str:
    if s is None:
        return "n/a"
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:06.3f}"


def facts(con, session_key: int) -> str:
    r = con.execute("SELECT * FROM races WHERE session_key = ?", [session_key]).fetchone()
    cols = [d[0] for d in con.description]
    race = dict(zip(cols, r))
    lines = [f"{race['year']} {race['grand_prix']} ({race['session_type']}), {race['circuit']}, {race['laps']} laps."]
    lines.append(f"Weather: air {race['air_temp_c']} C, track {race['track_temp_c']} C, rain: {'yes' if race['rain'] else 'no'}.")
    lines.append(f"Safety cars: {race['safety_cars']}, virtual safety cars: {race['virtual_safety_cars']}, "
                 f"red flags: {race['red_flags']}.")
    top = con.execute("""SELECT position, driver, driver_name, team, gap_to_leader, points FROM results
        WHERE session_key = ? AND position <= 5 ORDER BY position""", [session_key]).fetchall()
    for pos, code, name, team, gap, pts in top:
        gap_txt = "winner" if pos == 1 else (f"+{gap} s" if gap and gap.replace('.', '', 1).isdigit() else f"{gap}")
        lines.append(f"P{pos}: {name} ({code}, {team}), {gap_txt}, {pts:g} points.")
    dnf = con.execute("SELECT string_agg(driver, ', ') FROM results WHERE session_key = ? AND status <> 'Finished'",
                      [session_key]).fetchone()[0]
    lines.append(f"Did not finish / start: {dnf or 'none'}.")
    fl = con.execute("""SELECT driver, lap_number, lap_time_s FROM laps WHERE session_key = ? AND lap_time_s IS NOT NULL
        ORDER BY lap_time_s LIMIT 1""", [session_key]).fetchone()
    if fl:
        lines.append(f"Fastest lap: {fl[0]}, {_fmt_time(fl[2])} on lap {fl[1]}.")
    for code, in [(t[1],) for t in top[:5]]:
        st = con.execute("""SELECT compound, lap_start, lap_end FROM stints WHERE session_key = ? AND driver = ?
            ORDER BY stint_number""", [session_key, code]).fetchall()
        lines.append(f"{code} strategy: " + " -> ".join(f"{c.title()} (laps {a}-{b})" for c, a, b in st) + ".")
    if race["session_type"] == "Race":
        movers = con.execute("""SELECT h.driver_code, h.grid, h.position FROM history_results h
            WHERE h.season = ? AND h.round = ? AND h.grid > 0 AND h.position IS NOT NULL
            ORDER BY h.grid - h.position DESC LIMIT 2""", [race["year"], race["round"]]).fetchall()
        for code, grid, pos in movers:
            if grid - pos >= 3:
                lines.append(f"{code} started P{grid} and finished P{pos}, gaining {grid - pos} places.")
    model = race_tyre_model(con, session_key)
    for c in model["measured"]["deg"]:
        lines.append(f"{c.title()} tyre degradation: {model['deg'][c]} s per lap of tyre age.")
    loss = pit_loss(con, session_key)
    if loss:
        lines.append(f"Typical time lost per pit stop: {loss} s.")
    return "\n".join(lines)


NUM = re.compile(r"\d+(?:[.:]\d+)*")


def ungrounded(text: str, fact_text: str) -> list[str]:
    """Numbers in the debrief that do not appear in the facts (ignoring 1-digit ordinals like 'P1' or '2')."""
    known = set(NUM.findall(fact_text))
    return sorted({n for n in NUM.findall(text) if n not in known and not (len(n) == 1)})


COMPOUNDS = "Soft|Medium|Hard|Intermediate|Wet"
SEQ = re.compile(rf"\b(?:{COMPOUNDS})(?:\s*(?:-|–|→|->|to|then)\s*(?:{COMPOUNDS}))+\b", re.I)


def _norm_seq(text: str) -> tuple[str, ...]:
    return tuple(w.upper() for w in re.findall(COMPOUNDS, text, re.I))


def wrong_strategies(text: str, strategies: dict[str, tuple[str, ...]], names: dict[str, str]) -> list[str]:
    """Strategy claims that contradict the stint data.

    A compound sequence such as "Soft-Medium-Hard" is checked against the driver named closest before it (since
    the previous sequence or the start of the sentence), or against every driver named there when the wording is
    plural ("both", "their ... strategies"). With no driver named, it must match some driver's strategy."""
    problems = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        start = 0
        for m in SEQ.finditer(sentence):
            claimed, segment = _norm_seq(m.group()), sentence[start:m.start()]
            start = m.end()
            mentions = {}
            for code, surname in names.items():
                for pattern, flags in ((rf"\b{re.escape(code)}\b", 0), (rf"\b{re.escape(surname)}\b", re.I)):
                    for hit in re.finditer(pattern, segment, flags):
                        mentions[code] = max(mentions.get(code, -1), hit.start())
            plural = re.search(r"\b(both|all|their)\b", segment, re.I) or \
                re.match(r"\s*(tyre\s+)?strategies", sentence[m.end():], re.I)
            # The sequence belongs to the driver named closest before it, or to every driver named when the
            # wording is plural ("Russell and Piastri ... their own Medium-Soft-Medium strategies").
            named = list(mentions) if plural else [max(mentions, key=mentions.get)] if mentions else []
            if named:
                for code in named:
                    actual = strategies.get(code)
                    if actual and actual != claimed:
                        problems.append(f"{code}: text says {'-'.join(c.title() for c in claimed)}, "
                                        f"data says {'-'.join(c.title() for c in actual)}")
            elif claimed not in strategies.values():
                problems.append(f"{'-'.join(c.title() for c in claimed)}: no driver in the facts ran this")
    return problems


def strategy_facts(con, session_key: int) -> tuple[dict, dict]:
    rows = con.execute("""SELECT s.driver, list(s.compound ORDER BY s.stint_number), any_value(d.driver_name)
        FROM stints s JOIN drivers d USING (session_key, driver) WHERE s.session_key = ? GROUP BY 1""",
                       [session_key]).fetchall()
    return ({code: tuple(seq) for code, seq, _ in rows},
            {code: name.split()[-1] for code, _, name in rows if name})


def debrief(session_key: int) -> dict:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        fact_text = facts(con, session_key)
        strategies, names = strategy_facts(con, session_key)
    finally:
        con.close()
    reply = chat([{"role": "system", "content": PROMPT}, {"role": "user", "content": fact_text}], model=SQL_MODEL)
    text = clean_text(reply["text"])
    return {"facts": fact_text, "text": text, "unverified": ungrounded(text, fact_text),
            "wrong_strategies": wrong_strategies(text, strategies, names),
            "metrics": {"model": SQL_MODEL, "tokens": reply["prompt_tokens"] + reply["completion_tokens"]}}
