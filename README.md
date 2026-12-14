# F1 Pit Wall

[![Tests](https://github.com/M-ARHAM-KHAN-07/f1-pit-wall/actions/workflows/tests.yml/badge.svg)](https://github.com/M-ARHAM-KHAN-07/f1-pit-wall/actions/workflows/tests.yml)

A Formula 1 data warehouse with an AI race engineer on top. Two free public APIs are loaded incrementally into
DuckDB, modelled into clean race, lap, stint and pit-stop tables, checked for data quality, and used for tyre
degradation models, a pit-strategy simulator, a plain-English question box (text-to-SQL with guardrails) and
AI race debriefs that are checked against the data before you see them.

![Race view: tyre strategy of every driver](docs/screenshots/race.png)

## Results

Measured on the full warehouse (89 race sessions 2024-2026, 86,856 laps, 11,056 results since 2000) with
`openai/gpt-oss-120b` on Groq's free tier. Reproduce with `python -m tests.test_eval`.

| What | Result |
|---|---|
| **Text-to-SQL**: 40 questions, answer must match hand-written reference SQL | **37 / 40 (92.5%)**, every query valid, 97.5% right first time |
| **Attack prompts** (drop a table, read `.env` or files, settings, copy data out) | **8 / 8** refused or blocked, API key never in any output |
| **AI debriefs**: one per 2025 Grand Prix | **24 / 24** with every number found in the facts (356 numbers checked) |
| Tyre strategies described in those debriefs | **36 / 37** match the stint data |
| **Strategy simulator backtest**: best plan's stop count vs the 2025 winner's | **14 / 24**; 9 of the 10 misses had a safety car, VSC or red flag, which the model ignores |
| **Data-quality checks** after every build | **7 / 7** pass |
| Offline unit tests (guardrails, models, simulator, checks), in CI | **47 / 47** |

By category: results 8/8, pace 6/6, tyres 6/6, race events 4/4, questions the data cannot answer 3/3 (it says so),
pit stops 4/5, history 6/8. All three misses are honest ones:

- *"Who has won Monaco the most since 2000?"* and *"Who gained the most places in 2025?"* are **ties**
  (Hamilton and Rosberg, 3 each; Hulkenberg and Verstappen, +16 each). The model returned one name.
- *"How many pit stops did Hamilton make in 2024?"* counted pit-lane visits (42) instead of tyre changes (40).
- The one wrong strategy claim summarised Antonelli's two consecutive intermediate stints in Australia as one.

**What the data-quality checks caught** (each was a real problem, fixed in the pipeline and covered by a test):

- OpenF1 still lists the cancelled 2026 Bahrain and Saudi Arabian races, with no data. Counting them shifted every
  later 2026 round, so 14 winners "disagreed" with Jolpica until they were excluded.
- 2026 race-control messages changed wording (`VSC DEPLOYED`, `RED FLAG - RACE SUSPENDED` without a flag field), so
  2026 safety-car, VSC and red-flag counts were wrong.
- At the end of 2025 Canada (finish under the safety car) every driver shows extra one-lap "stints" and pit entries
  on the same tyres. Stints are now merged when the tyre age carries on exactly, and a pit stop counts only if the
  tyres changed: 359 of 2,749 pit-lane entries are not tyre changes.
- OpenF1 serves only about 55% of the laps for 2025 Miami (re-checked against the live API). It is listed as a known
  source gap instead of being hidden.

**What the evaluation caught in the app itself**: DuckDB shares one database instance per process, so the
locked-down connection could not be re-opened and the question box worked once per server start. Fixed, with a
regression test. Tyre-model measurements outside physical bounds (e.g. a negative soft degradation from three
stints) now fall back to typical values, flagged on screen.

## What it does

| | |
|---|---|
| **Race view** | Result, tyre strategy of every driver (stints coloured by compound), fastest lap, safety cars, weather, time lost per pit stop. |
| **Lap times** | Clean racing laps for up to four drivers. Pit laps, lap 1 and laps behind a safety car or red flag are excluded, so the lines show real pace and tyre wear. |
| **Strategy lab** | Fuel-corrected tyre degradation per compound for the race, a pit-loss estimate, and a simulator that ranks one- and two-stop strategies. Change the inputs and re-run; compare with what the top five actually did. |
| **Ask the engineer** | "Which team had the fastest average pit stop in 2025?" becomes SQL over the warehouse; the query, result table and a short answer are shown. |
| **AI debrief** | A short race report written by an LLM from computed facts only, then checked: every number must appear in the facts, and every tyre strategy it describes must match that driver's stints. |
| **Data & evaluation** | Row counts, data-quality checks and the evaluation results below. |

![Strategy lab: degradation, simulator and what the top five did](docs/screenshots/strategy.png)

![Data quality and evaluation](docs/screenshots/evaluation.png)

## How it works

```
OpenF1 API (2024-2026: sessions, laps, stints, pit stops,      Jolpica F1 API (Ergast successor:
weather, race control, results)                                 every Grand Prix result since 2000)
          │                                                               │
          ▼                                                               ▼
   data/raw/ landing zone (JSON as received, reused on re-runs)
          │
          ▼
   staging.* tables in DuckDB  ── incremental: one transaction per session (delete + insert),
          │                       tracked in staging.etl_loaded, so a crashed run resumes safely
          ▼
   marts: races · drivers · results · laps · stints · pit_stops · history_results
          │   laps flagged as neutralised (safety car / VSC / red flag from race-control messages)
          │   and clean (no lap 1, no pit laps, not neutralised, within 107% of the driver's median)
          ▼
   analytics: stint_degradation · tyre_degradation · pit loss · strategy simulator
          │
          ├──► data-quality checks (incl. OpenF1 vs Jolpica winner reconciliation)
          ├──► text-to-SQL agent ──► guardrails ──► read-only, locked-down connection
          └──► debrief facts ──► LLM ──► number check + strategy check
```

**Tyre degradation.** For every stint, lap time is fitted against tyre age after correcting for fuel burn
(cars get about 0.03 s faster per lap as fuel burns off; without the correction, degradation is underestimated).
Laps more than 1 s off the fit (traffic, mistakes) are dropped and the fit is repeated. The race value per compound
is the median across stints.

**Strategy simulator.** Linear degradation plus a pace offset per compound and the measured pit loss (in-lap +
out-lap minus two normal laps). Enumerates every one- and two-stop plan with at least two dry compounds and
stints of 8+ laps. It ignores traffic, safety cars and track evolution, and says so on screen.

**Guardrails for text-to-SQL.** The LLM's SQL is parsed (sqlglot) before anything runs:

- exactly one `SELECT` statement (CTEs allowed);
- only the documented tables, no other schemas, no table functions or file paths;
- a block-list of functions that reach files, settings, the environment or the network;
- a row cap of 200.

It then runs on a read-only DuckDB connection with external access switched off and the configuration locked, with
a 5 s timeout. A failed query gets one retry with the error message, except a guardrail refusal, which is final so
the model cannot probe around it.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # add a free Groq API key (only needed for the AI features)

python -m app.ingest        # download 2024-2026 + results since 2000 (30-60 min the first time: the API is slow)
python -m app.models        # build marts, tyre models and data-quality checks (seconds)
uvicorn app.main:app        # http://localhost:8000
```

Re-running `app.ingest` only loads races that are new since the last run. The warehouse, charts and simulator work
without an API key; only the question box and debriefs need one.

```bash
python -m tests.test_units  # no network, no API key: guardrails, models, simulator, checks (runs in CI)
python -m tests.test_eval   # the LLM evaluation above (cached, so re-runs are free)
```

## Data sources

- [OpenF1](https://openf1.org): free, no key. Timing data from 2023 on.
- [Jolpica F1](https://github.com/jolpica/jolpica-f1): free, no key. The open successor to the Ergast API.

Not affiliated with Formula 1. F1 and related marks belong to Formula One Licensing B.V.

## Limitations and next steps

- **Simulator.** Linear tyre wear, no traffic, safety cars or track evolution; stint order does not change the
  time. It is a what-if tool, not a predictor (see the backtest). Next: safety-car probability per circuit.
- **Ties.** The SQL agent tends to return one row for "who has the most..." when several are tied. A prompt rule or a
  check for ties in the result would fix both history misses.
- **Strategy check** links a tyre sequence to the nearest driver named before it in the sentence; unusual
  phrasing can still fool it.
- **Source gaps.** Missing laps (2025 Miami) and stationary pit-stop times only from late 2024 on.
- **Free-tier limits.** The evaluation uses most of Groq's 200,000 free tokens per day; cached replies make re-runs free.

## License

MIT
