# Visit Log Analytics: HyperLogLog & Count-Min Sketch

End-to-end streaming analytics and database pipeline built from scratch in Python and SQLite to estimate **distinct visitor cardinality** (`HyperLogLog`), **heavy-hitter user frequencies** (`Count-Min Sketch`), and **distributed sketch merging** across partitioned server logs, paired with empirical theory-vs-experiment verification.

---

## Folder Structure

```text
visit-log-analytics/
├── conftest.py                      # Empty root file so `from src...` works cleanly in pytest
├── package.json                     # One-command npm launcher (`npm start`, `npm run quick`, `npm test`)
├── pyproject.toml                   # Project metadata, dependencies, and pytest config
├── requirements.txt                 # Core dependencies (numpy, pandas, scipy, matplotlib, pytest, jupyter)
├── README.md                        # Setup, run order, seeds, and expected outputs
├── scripts/
│   └── run.mjs                      # Cross-platform Python locator & runner for npm scripts
├── data/
│   ├── visits_1000.csv              # 1,000,000 Zipf events, 1,000 exact distinct users
│   ├── visits_10000.csv             # 1,000,000 Zipf events, 10,000 exact distinct users
│   ├── visits_100000.csv            # 1,000,000 Zipf events, 100,000 exact distinct users
│   └── visits.db                    # SQLite warehouse (users, visits, exact_counts, experiment_runs)
├── sql/
│   ├── schema.sql                   # SQLite DDL, constraints, and indexes
│   └── queries.sql                  # 5 analytical SQL queries (distinct, top pages, 7d rolling, exp stats, top users)
├── src/
│   ├── __init__.py
│   ├── data_gen.py                  # M1: Zipf synthetic visit log generator & ID generator (seed=42)
│   ├── db.py                        # M1: SQLite schema init, bulk CSV loader, exact_counts updater
│   ├── hll.py                       # M2: From-scratch HyperLogLog (64-bit keyed BLAKE2b + NumPy uint8 + add_hashes)
│   ├── demo_hll.py                  # M2: HLL accuracy & memory comparison vs Python set (via tracemalloc)
│   ├── cms.py                       # M3: From-scratch Count-Min Sketch (row-keyed BLAKE2b + NumPy int64)
│   ├── merge.py                     # M3: Two-server HLL + CMS merge demo and heapq top_n()
│   ├── cms_width_plot.py            # M3: Plot average CMS error vs width w and theoretical (e/w)*N bound
│   ├── experiments.py               # M4: Experiments 1-5 runner, SQLite logger, pandas/scipy analysis, and plots
│   └── run_all.py                   # End-to-end M1-M4 + pytest orchestrator invoked by `npm start`
├── notebooks/
│   └── experiments.ipynb            # M4: Executed Jupyter notebook for Experiments 1-5
├── tests/
│   ├── test_pipeline.py             # M1: Data generation, schema, loader, and SQL query tests (6 tests)
│   ├── test_hll.py                  # M2: HyperLogLog accuracy, add_hashes, bit-extraction, and merge tests (18 tests)
│   └── test_cms.py                  # M3: Count-Min Sketch bounds, PAC, merge, and top_n tests (6 tests)
└── reports/
    ├── data_quality_log.md          # M1: Completed data-quality verification log (0 anomalies)
    ├── cms_error_vs_width.png       # M3: Average CMS error vs width w and (e/w)*N bound
    ├── hll_theory_vs_experiment.png # M4 Exp 1: Empirical vs theoretical SE (1.04/sqrt(m)) with 95% chi2 CI
    ├── hll_error_vs_n.png           # M4 Exp 2: Error vs n with and without linear counting
    ├── memory_and_speed.png         # M4 Exp 3: Python set vs SQLite vs HLL memory and best-of-3 runtime
    ├── hll_confidence_check.png     # M4 Exp 4: 1,000-trial error histogram vs scipy.stats.norm 68/95/99.7%
    ├── hll_merge_overlap.png        # M4 Exp 5: Overlapping stream union vs naive sum
    ├── experiment_results.json      # M4: Machine-readable verified metrics for all 5 experiments
    ├── report.md                    # M5: Full 6-10 page technical report
    ├── slides_outline.md            # M5: 8-minute, 5-speaker presentation deck outline
    └── viva_questions.md            # M5: 15 viva Q&As (3 per team member M1-M5)
```

---

## Installation

Python **3.11+** (verified on Python 3.14.7) is required.

```powershell
# From the repository root (visit-log-analytics/)
pip install -r requirements.txt
```

If using an editable install via `pyproject.toml`:

```powershell
pip install -e .
```

---

## How to Run Everything at Once (`npm start`)

With Node.js installed (no `npm install` needed), you can run the project in one command from the repository root:

```powershell
# Instant verification (~4-5s): live SQLite summary, HLL+CMS merge demo, saved plots summary, and pytest
npm start

# Launch interactive results dashboard webpage in your browser (http://127.0.0.1:8080)
npm run web

# Full rebuild (~2 min): regenerates all CSVs, rebuilds SQLite DB, and re-runs all benchmark trials
npm run full

# Run unit tests or individual stages
npm test
npm run demo
npm run experiments
npm run notebook
```

---

## How to Run Each Module in Order

Run all commands from the `visit-log-analytics` root directory:

### 1. Generate Synthetic Visit Datasets (M1)
```powershell
python -m src.data_gen
```
Produces `data/visits_1000.csv`, `data/visits_10000.csv`, and `data/visits_100000.csv` (1,000,000 rows each), asserting exact distinct user counts.

### 2. Initialize SQLite Warehouse & Load Data (M1)
```powershell
python -m src.db --db data/visits.db --csv data/visits_100000.csv --overwrite --record-exact-counts
```
Creates `users`, `visits`, `exact_counts`, and `experiment_runs`, loads 100,000 users and 1,000,000 visits, and stores exact overall/daily user counts.

### 3. Run HyperLogLog Accuracy & Memory Demo (M2)
```powershell
python -m src.demo_hll
```

### 4. Run Distributed HLL + CMS Merge Demo & Top-20 Heavy Hitters (M3)
```powershell
python -m src.merge
```

### 5. Generate Count-Min Sketch Error-vs-Width Plot (M3)
```powershell
python -m src.cms_width_plot
```
Saves `reports/cms_error_vs_width.png`.

### 6. Run Theory-vs-Experiment Benchmarks (M4)
```powershell
python -m src.experiments
```
Runs Experiments 1–5, populates `experiment_runs` (3,000 rows) in `data/visits.db`, exports `reports/experiment_results.json`, and generates all five plots in `reports/`. You can also execute or inspect `notebooks/experiments.ipynb`.

---

## How to Run Tests

```powershell
python -m pytest -v
```

This runs all **30 automated tests** across:
- `tests/test_pipeline.py` (6 tests: Zipf generation, `generate_ids`, edge cases, reproducibility, schema/bulk load + all 5 SQL queries, rolling 7-day gap handling)
- `tests/test_hll.py` (18 tests: empty/duplicate sketches, 10k/100k accuracy, register-exact merge, precision/seed validation, `add_hashes` == `add_hash` loop, keyed BLAKE2b + `hash_items`, `small_range_correction`, bit-extraction edge cases)
- `tests/test_cms.py` (6 tests: non-underestimation invariant, 100k Zipf PAC guarantee, table-identical merge, dimensions/direct `(w, d)`/hashes, incompatibility errors, `heapq` `top_n`)

---

## Fixed Random Seeds Used

| Component | Parameter / Seed | Purpose |
| --- | --- | --- |
| `src/data_gen.py` | `seed = 42`, `zipf_a = 1.3` | Deterministic synthetic Zipf user visit streams (`visits_*.csv`) |
| `src/demo_hll.py` | `p = 14`, `seed = 0` | Reproducible HLL vs Python `set` memory (`tracemalloc`) and accuracy table |
| `src/merge.py` | `sketch_seed = 0` (fallback data `seed = 42`) | Two-server HLL + CMS merge demo on `visits_100000.csv` |
| `src/cms_width_plot.py` | `data_seed = 42`, `sketch_seed = 0`, `d = 5` | 100,000-event Zipf stream evaluated across `w = [100, 500, 1000, 5000, 10000]` |
| `src/experiments.py` (Exp 1) | `seed = 10000 + trial` (`trial = 0..499`) | 500 hash passes (`hash_items`) reused across all 6 precisions `p in [4..14]` (3,000 runs) |
| `src/experiments.py` (Exp 2) | `seed = 20000 + trial` (`0..99`; `0..29` at 1M) | 100 trials/point (`30` at `n=1,000,000`) for `p in [10, 14]` |
| `src/experiments.py` (Exp 3) | `seed = 0`, `repeats = 3` | Memory (`tracemalloc`/disk/`nbytes`) & best-of-3 timing (`10k, 100k, 1M`) |
| `src/experiments.py` (Exp 4) | `seed = 100000 + trial` (`trial = 0..999`) | 1,000-trial normal confidence band check (`p = 14`) |
| `src/experiments.py` (Exp 5) | `seed = 0` | Overlapping two-half merge check on `visits_100000.csv` |
| Tests (`test_*.py`) | `seed in {0, 5, 7, 42, 99, 100, 123}` | Deterministic unit and property test verification |

---

## Expected Output Summary

- **`python -m src.demo_hll`**: At `n = 1,000,000` distinct users, HLL (`p=14`) estimates `990,973.4` (`0.90%` error) using **`16,384 B` (16.0 KiB)** vs **`85,443,538 B` (81.49 MiB)** measured via `tracemalloc` for a Python `set` (**`5,215.1x`** memory reduction).
- **`python -m src.merge`**: Splitting `visits_100000.csv` (1,000,000 events, 100,000 unique users) into two 500k halves and merging reproduces **exact bit-identical** HLL registers (`99,277.99` estimate) and **exact identical** CMS tables (`w=2719, d=5, 108,760 B`), recovering **`20/20`** Top-20 heavy hitters in **`20/20`** exact rank order (`user_65363` exact `235,270` vs CMS `235,299`).
- **`python -m src.cms_width_plot`**: Average CMS error drops from `237.42` (`w=100`, bound `2,718.3`) down to `0.12` (`w=10,000`, bound `27.2`), with `100.00%` of items inside `(e/w)*N` at all widths (`d=5`).
- **`python -m src.experiments`** (also executed in `notebooks/experiments.ipynb`):
  - **Exp 1:** Empirical SE closely tracks `1.04/sqrt(m)` across `p=4..14` (`28.0075%` vs `26.0000%` at `p=4`; `0.7551%` vs `0.8125%` at `p=14`), with `p=6, 8, 12` inside the 95% chi-square confidence interval.
  - **Exp 2:** Linear counting cuts `n=10, p=14` error from `118,118.61%` to `0.03%`.
  - **Exp 3:** At `n=1,000,000`, Python `set` uses `85,554,649 B` (`0.0752s` best of 3), SQLite DB file is `19,095,552 B` disk (`0.1826s` query best of 3), and HLL uses `16,384 B` (`1.1868s` best of 3).
  - **Exp 4:** `70.20%`, `97.10%`, and `100.00%` of 1,000 trials fall within ±1, ±2, ±3 theoretical SEs (vs `scipy.stats.norm` targets `68.27% / 95.45% / 99.73%`).
  - **Exp 5:** Merged HLL estimates `99,277.99` (`-0.72%` error) vs true union `100,000`, avoiding the `+19.52%` error (`119,520.52`) of naive sum.
- **`python -m pytest -v`**: `30 passed`.

---

## Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ VISITS : "generates"
    EXACT_COUNTS ||--o{ EXPERIMENT_RUNS : "evaluates"

    USERS {
        TEXT user_id PK
        TEXT first_seen
        TEXT last_seen
    }

    VISITS {
        INTEGER visit_id PK
        TEXT user_id FK
        TEXT page
        TEXT timestamp
    }

    EXACT_COUNTS {
        INTEGER id PK
        TEXT scope
        TEXT scope_value
        INTEGER true_unique
        INTEGER total_events
        TEXT computed_at
    }

    EXPERIMENT_RUNS {
        INTEGER id PK
        INTEGER p
        INTEGER trial
        INTEGER true_count
        REAL estimate
        REAL rel_error
        INTEGER seed
        INTEGER exact_count_id FK
    }
```
