# Streaming Visit-Log Analytics: Empirical Verification of HyperLogLog and Count-Min Sketch

**Project:** Visit Log Analytics — Exact SQLite Warehouse vs. Sub-Linear Streaming Sketches  
**Dataset:** 1,000,000 synthetic Zipf web visit events across 100,000 distinct users (`visits_100000.csv`)  
**Reproducibility:** Fixed seeds (`DATA_SEED = 42`, sketch/experiment seeds documented in `README.md`) and 30 automated `pytest` checks

---

## 1. Problem and Motivation

Modern web services, telemetry pipelines, and edge CDNs generate millions of page-view events per minute across horizontally scaled servers. Two deceptively simple questions dominate daily product analytics, billing, and abuse detection:

1. **Cardinality estimation ("How many unique visitors?"):** Counting distinct `user_id` values (`COUNT(DISTINCT user_id)`) over global windows or rolling 7-day horizons.
2. **Frequency estimation & heavy hitters ("Who are our most active users?"):** Tracking per-user event counts to surface power users, detect bot bursts, or enforce rate limits.

At small scales, exact structures—a Python `set`, a hash map (`collections.Counter`), or a relational `GROUP BY` / `COUNT(DISTINCT)` query in SQLite—are straightforward and exact. However, exact counting carries a strict $\Omega(n)$ memory lower bound: to know whether a newly arriving `user_id` has been seen before, an exact system must retain every previously observed identifier. As our `tracemalloc` benchmarks confirm, holding just **1,000,000** short string IDs (`user_000001`..`user_1000000`) in a Python `set` consumes **85,554,649 bytes (~81.6 MiB)** of RAM, and storing them in a minimal single-column SQLite table takes **19,095,552 bytes (~18.2 MiB)** of disk storage. Multiply that across hundreds of metrics, hourly slices, or multi-billion-event streams, and exact state rapidly exhausts memory and forces expensive network shuffles when merging counts across distributed servers.

This project investigates whether two foundational probabilistic streaming sketches—**HyperLogLog (HLL)** for distinct cardinality and **Count-Min Sketch (CMS)** for heavy-hitter frequency estimation—can replace multi-megabyte exact state with **kilobyte-scale, mergeable summaries** while honoring strict, mathematically predictable error guarantees. Specifically, we:
1. Build a reproducible Zipf-distributed synthetic visit-log generator and normalized SQLite warehouse (`M1`) to supply ground-truth analytics.
2. Implement `HyperLogLog` (`M2`) and `CountMinSketch` (`M3`) completely from scratch using NumPy arrays and 64-bit keyed `BLAKE2b` hashing, alongside a distributed two-server merge pipeline (`src/merge.py`).
3. Conduct five structured experiments (`M4`) across thousands of seeded trials, logging results back into SQLite and systematically testing theory against observation with `pandas` and `scipy`.

---

## 2. Data and Schema

### 2.1 Synthetic Zipf Visit-Log Generator (`src/data_gen.py`)

Real web traffic is heavily skewed: a small core of loyal users or automated clients generates a disproportionate share of page views, while most visitors appear only once or twice. To emulate this realistically while preserving an unambiguous ground truth, `src/data_gen.py` generates synthetic logs with four columns (`visit_id`, `user_id`, `page`, `timestamp`) across a 30-day window (`2026-01-01 00:00:00` to `2026-01-30 23:59:59`):

- **Zipf activity skew (`zipf_a = 1.3`, `seed = 42`):** User ranks $k \in \{1, \dots, n_{\text{users}}\}$ are sampled with probability proportional to $k^{-1.3}$ normalized strictly over $n_{\text{users}}$ ranks (avoiding unbounded `numpy.random.zipf`), then randomly permuted across user IDs (`user_00001`..`user_100000`) so heavy hitters are not trivially sequential IDs.
- **Guaranteed exact cardinality:** Before drawing the remaining $n_{\text{events}} - n_{\text{users}}$ Zipf events, each user $1 \dots n_{\text{users}}$ is guaranteed at least one visit, and the script explicitly asserts that the final distinct user count equals $n_{\text{users}}$.
- **Page & timestamp distribution:** Events draw uniformly over 30 days and are sorted chronologically (`visit_id` $1 \dots n_{\text{events}}$ matches timestamp order), while pages are drawn across 20 realistic paths (`/`, `/home`, `/products`, etc.) weighted by $k^{-0.7}$.
- **Direct ID generator (`generate_ids`):** For cardinality scaling benchmarks up to $n = 1{,}000{,}000$ where a Zipf event log is not required, `generate_ids(n)` returns `["user_000001", ...]`.

Three standard 1,000,000-event CSV datasets were generated in `data/`:

| Dataset File | Total Events ($N$) | True Unique Users ($n$) | Zipf $\alpha$ | Seed | CSV Size (Bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `data/visits_1000.csv` | 1,000,000 | 1,000 | 1.3 | 42 | 46,855,179 |
| `data/visits_10000.csv` | 1,000,000 | 10,000 | 1.3 | 42 | 46,855,138 |
| `data/visits_100000.csv` | 1,000,000 | 100,000 | 1.3 | 42 | 46,855,272 |

### 2.2 SQLite Warehouse Schema (`sql/schema.sql`, `src/db.py`)

`data/visits_100000.csv` was bulk-loaded into `data/visits.db` (**141,438,976 bytes**) using a two-pass memory-bounded streaming loader (`src/db.py`) inside an atomic transaction with `PRAGMA foreign_keys = ON`:

1. **`users(user_id PK, first_seen, last_seen)`:** Populated in Pass 1 with each user's earliest and latest visit timestamps (`100,000` rows).
2. **`visits(visit_id PK, user_id FK, page, timestamp)`:** Streamed in 50,000-row batches via `executemany` in Pass 2 referencing `users(user_id)` (`1,000,000` rows).
3. **`exact_counts(id PK, scope, scope_value, true_unique, total_events, computed_at)`:** Ground-truth snapshots for `scope = 'overall'` (`scope_value = 'visits_100000'`, `true_unique = 100,000`) and 30 `scope = 'day'` (`2026-01-01`..`2026-01-30`) rows (`31` rows total).
4. **`experiment_runs(id PK, p, trial, true_count, estimate, rel_error, seed, exact_count_id FK)`:** Persistent audit log storing all `3,000` Experiment 1 HLL trials linked via foreign key to `exact_counts`.

Indexes `idx_visits_user_id`, `idx_visits_timestamp`, `idx_visits_page_user`, `idx_experiment_runs_p`, and `idx_experiment_runs_exact_count_id` support rapid analytical queries.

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

### 2.3 Data Quality Verification

Following `reports/data_quality_log.md`, automated checks across all three CSV datasets (3,000,000 rows total) and `data/visits.db` passed with zero anomalies:
- **Missing / empty fields:** `0` rows with null or blank `visit_id`, `user_id`, `page`, or `timestamp`.
- **Duplicate primary keys:** `0` duplicate `visit_id` rows.
- **Format checks (`^user_\d{5,}$`, ISO timestamp in range, valid page):** `0` malformed values.
- **Users with no visits:** `0` orphan rows (`SELECT COUNT(*) FROM users LEFT JOIN visits ... WHERE visit_id IS NULL`).
- **Referential integrity (`PRAGMA foreign_key_check(visits)`):** `0` violations.
- **Cardinality invariant:** `COUNT(DISTINCT user_id)` equals `1,000`, `10,000`, and `100,000` respectively across the three datasets.

---

## 3. Exploratory Analysis

Running the analytical SQL suite (`sql/queries.sql`) against `data/visits.db` reveals the exact traffic structure that motivates approximate sketches:

### 3.1 Overall, Daily, and Rolling 7-Day Activity
- **Global Totals (Query a):** `1,000,000` visits generated by `100,000` unique users (average `10.0` visits/user).
- **Daily Distinct Visitors (Query a):** Across the 30-day window (`2026-01-01` to `2026-01-30`), daily traffic stays uniform, ranging between **6,213 and 6,418 unique users/day** (mean **6,301.1/day**) across **32,997 to 33,681 visits/day**.
- **Rolling 7-Day Unique Visitors (Query c):** Because SQLite does not permit `COUNT(DISTINCT ...) OVER (...)`, Query (c) builds a CTE of distinct `(day, user_id)` pairs and self-joins each calendar date `c.day` against `du.day BETWEEN DATE(c.day, '-6 days') AND c.day`. Exact rolling 7-day unique visitors rise from **6,298** on Day 1 (`2026-01-01`) to **24,359** on Day 5 (`2026-01-05`), stabilizing across Days 7–30 between **32,145 and 32,463** (mean **32,314.2** unique users/week). By contrast, our second commented SQL version using a `SUM(daily_unique_users) OVER (ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` window function yields **44,016** on Day 7 and **44,115** on Day 30—overcounting by ~36% because repeat multi-day visitors are counted on every active day.

### 3.2 Extreme Zipf Heavy-Hitter Skew (Query e)
Exact frequency aggregation shows dramatic inequality across the 100,000 users:
- **Long tail:** **71,074 users (71.07%)** visited the site **only once** during the entire month.
- **Heavy head:** Just the **top 20 users (0.02% of users)** generated **608,259 visits (60.83% of all site traffic)**, and the **top 1% of users (1,000 users)** accounted for **827,730 visits (82.77%)**.
- **Top 5 Users:** `user_65363` (`235,270` visits — 23.5% of all events), `user_60965` (`95,269`), `user_22590` (`56,489`), `user_44146` (`38,732`), and `user_54849` (`29,350`).

### 3.3 Top Pages by Distinct Visitors (Query b)
The top 5 pages out of 20 paths account for over half of all page traffic:
`/` (**26,516** distinct users, 182,724 visits), `/home` (**17,441**, 112,720), `/products` (**13,856**, 84,828), `/products/featured` (**11,693**, 69,128), and `/products/new` (**10,370**, 59,431).

This heavy-tailed profile is ideal for Count-Min Sketch: heavy hitters tower over the noise floor ($\varepsilon N = 1{,}000$), making them easy to separate cleanly with compact memory.

---

## 4. Methods and Justification

### 4.1 HyperLogLog (`src/hll.py`)

#### Simple Explanation
Imagine trying to guess how many distinct people walked past a sensor without writing down anyone's name. If you assign each visitor a random string of coin flips (`Heads`/`Tails`, i.e., binary `1`/`0`), seeing someone start with 1 zero happens half the time; seeing 10 leading zeros happens roughly once in $2^{10} = 1{,}024$ distinct visitors. Recording only the *longest* run of leading zeros ever seen estimates $\approx 2^{\text{max\_run}}$, regardless of how many times the same person returns—because the same visitor always produces the same hash! To keep one lucky extreme coin-flip streak from distorting the guess, HyperLogLog splits visitors across $m = 2^p$ independent buckets ("registers") and takes a **harmonic mean**, which dampens extreme outliers.

#### Mathematical Formulation
1. **64-bit Keyed Hashing:** Each item $x$ is encoded via `str(x).encode("utf-8")` and hashed via `hashlib.blake2b(..., digest_size=8, key=seed.to_bytes(8, "little"))` into a 64-bit unsigned integer $h(x) \in [0, 2^{64})$. Module-level `hash_items(items, seed)` hashes an iterable once into a `np.uint64` array so multi-precision experiments can reuse the same hashes via vectorized `add_hashes(hashes)` (`np.maximum.at`).
2. **Register Routing & Rank:**
   - The top $p$ bits select bucket index $j = \lfloor h(x) / 2^{64 - p} \rfloor \in \{0, \dots, m - 1\}$, where $m = 2^p$ ($p \in [4, 16]$).
   - The remaining $64 - p$ bits $w$ yield the 1-based position of the leftmost `1` bit:
     $$\rho(w) = (64 - p) - \text{bit\_length}(w) + 1 \in \{1, \dots, 65 - p\}$$
     When $w = 0$, $\text{bit\_length}(0) = 0$, yielding $\rho = 64 - p + 1$.
   - Register update: $M[j] \leftarrow \max(M[j], \rho(w))$.
3. **Harmonic Mean Estimator & Small-Range Correction:**
   $$\hat{E}_{\text{raw}} = \alpha_m \cdot m^2 \cdot \left(\sum_{j=0}^{m-1} 2^{-M[j]}\right)^{-1}$$
   where $\alpha_{16} = 0.673$, $\alpha_{32} = 0.697$, $\alpha_{64} = 0.709$, and $\alpha_m = \frac{0.7213}{1 + 1.079 / m}$ for $m \ge 128$. When `small_range_correction=True`, $\hat{E}_{\text{raw}} \le 2.5m$, and the number of zero registers $V > 0$, the estimator switches to **Linear Counting** (Whang et al., 1990):
   $$\hat{E}_{\text{LC}} = m \ln\!\left(\frac{m}{V}\right)$$
4. **Standard Error & Memory:** Theoretical relative standard error is $\mathrm{SE} \approx \frac{1.04}{\sqrt{m}}$. Each register holds values $\le 61$, fitting in a 1-byte `np.uint8`, so memory is fixed at $m$ bytes (**16,384 B = 16 KiB** at $p = 14$, yielding $\mathrm{SE} = 0.8125\%$).
5. **Distributed Merge:** Merging two sketches with identical $(p, \text{seed})$ computes element-wise $M_{\text{merged}}[j] = \max(M_A[j], M_B[j])$.

#### Design Justification
We chose **64-bit keyed BLAKE2b** over 32-bit hashes so no large-range ($2^{32}$) collision correction is ever needed up to billions of users, and we chose `np.uint8` registers with exact 6-step bit-length extraction in `add_hashes` (avoiding `float64` 53-bit rounding at 60-bit tails) for compact, exact vectorized operation.

---

### 4.2 Count-Min Sketch & Top-N Heavy Hitters (`src/cms.py`, `src/merge.py`)

#### Simple Explanation
To track how many times each user visited without keeping a giant dictionary of 100,000 counters, Count-Min Sketch uses a small 2D grid of $d$ rows and $w$ columns. Every time a user arrives, we pick one column in each row using $d$ independent hash seeds and add `+1` to those $d$ cells. Other users occasionally land in the same cell (collisions), which inflates that cell's counter—but counts *never* go down. So when we query a user's frequency, all $d$ rows are guaranteed to be at least the true count; taking the **minimum** across the $d$ rows discards unlucky rows where a heavy hitter collided into the same bucket.

#### Mathematical Formulation
Given error tolerance $\varepsilon > 0$ and failure probability $\delta \in (0, 1)$ (or explicit $(w, d)$ with $\varepsilon = e/w$):
$$w = \left\lceil \frac{e}{\varepsilon} \right\rceil, \qquad d = \left\lceil \ln\!\left(\frac{1}{\delta}\right) \right\rceil$$
With default parameters $\varepsilon = 0.001, \delta = 0.01$, we obtain $w = 2{,}719$, $d = 5$, stored as an `np.int64` array requiring $5 \times 2{,}719 \times 8 = 108{,}760\text{ bytes}$ (~106.2 KiB). Row $i \in \{0, \dots, d-1\}$ computes $h_i(x) = \text{BLAKE2b}_{64}(x; \text{key}=(\text{seed}+i)) \bmod w$.

- **Update:** $C[i, h_i(x)] \leftarrow C[i, h_i(x)] + c$ for all $i$, and total count $N \leftarrow N + c$.
- **Point Query & PAC Guarantee:**
  $$\hat{f}(x) = \min_{0 \le i < d} C[i, h_i(x)]$$
  By Markov's inequality on each row and independence across $d$ rows:
  $$f(x) \le \hat{f}(x) \quad \text{always, and} \quad \Pr\!\left[\hat{f}(x) \le f(x) + \varepsilon N\right] \ge 1 - \delta$$
- **Additive Merge:** For sketches sharing $(d, w, \text{seed})$, $C_{\text{merged}} = C_A + C_B$ and $N_{\text{merged}} = N_A + N_B$.
- **Top-$N$ Extraction (`top_n`):** Evaluates `cms.query(u)` across deduplicated candidates using a size-$n$ `heapq` min-heap in $O(K \log n)$ time and $O(n)$ heap space rather than sorting all $K$ candidates.

---

## 5. Results

### 5.1 HyperLogLog Scaling Demo (`src/demo_hll.py`, `p = 14`, `seed = 0`, `tracemalloc`)

| True Count ($n$) | HLL Estimate | Relative Error | HLL Memory (`registers.nbytes`) | Python `set` Memory (`tracemalloc`) | Memory Savings |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 100.3 | 0.31% | 16,384 B (16.0 KiB) | 13,198 B (12.9 KiB) | 0.8x |
| 1,000 | 1,004.2 | 0.42% | 16,384 B (16.0 KiB) | 81,874 B (80.0 KiB) | 5.0x |
| 10,000 | 9,967.1 | 0.33% | 16,384 B (16.0 KiB) | 1,023,394 B (999.4 KiB) | 62.5x |
| 100,000 | 99,660.8 | 0.34% | 16,384 B (16.0 KiB) | 9,283,410 B (8.85 MiB) | 566.6x |
| 1,000,000 | 990,973.4 | 0.90% | 16,384 B (16.0 KiB) | 85,443,538 B (81.49 MiB) | **5,215.1x** |

### 5.2 Distributed Merge & Top-20 Heavy Hitters (`src/merge.py`)

Splitting the 1,000,000-event `visits_100000.csv` log into two halves (`Server A`: 500,000 events; `Server B`: 500,000 events), sketching independently, and merging produced:
- **HLL Merge:** Server A estimated `59,516.98`, Server B estimated `60,003.54`, naive sum was `119,520.52` (`+19.52%` double-counting error), while **Merged HLL** estimated **`99,277.99`** (`-0.72%` error vs `100,000`), with registers **100% bit-identical** (`True`) to a single full-stream HLL.
- **CMS Merge (`w=2719, d=5, 108,760 B`):** Merged table and total (`N = 1,000,000`) were **100% identical** (`True`) to full-stream CMS, and all 100,000 user queries matched identically.
- **Top-20 Heavy-Hitter Recovery (`top_n`):** Merged CMS recovered **`20/20` of the exact top-20 users in `20/20` exact rank order**, with tiny positive overestimation (`user_65363`: CMS `235,299` vs exact `235,270`, error `+29`; `user_60965`: `95,327` vs `95,269`, error `+58`; `user_36317` at rank 20: `4,800` vs `4,751`, error `+49` — all under `6%` of the $\varepsilon N = 1{,}000$ worst-case bound).

### 5.3 Count-Min Sketch Error vs. Width (`src/cms_width_plot.py`)

Tested on a 100,000-event Zipf stream (`n_users = 10,000`, fixed `d = 5`, `seed = 0`) across five widths:

| Width $w$ | Effective $\varepsilon = e/w$ | Bound $(e/w)N$ | Observed Avg Error | 99th-Percentile Error | Max Error | % Within Bound | Table Memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.027183 | 2,718.3 | 237.42 | 456.0 | 1,021.0 | 100.00% | 4,000 B |
| 500 | 0.005437 | 543.7 | 30.27 | 59.0 | 118.0 | 100.00% | 20,000 B |
| 1,000 | 0.002718 | 271.8 | 11.75 | 26.0 | 53.0 | 100.00% | 40,000 B |
| 5,000 | 0.000544 | 54.4 | 0.75 | 4.0 | 9.0 | 100.00% | 200,000 B |
| 10,000 | 0.000272 | 27.2 | 0.12 | 2.0 | 4.0 | 100.00% | 400,000 B |

![CMS Error vs Width](cms_error_vs_width.png)

### 5.4 Experiment 1 (Main): HLL Standard Error Verification (`src/experiments.py`)

Across 500 seeded trials per precision $p \in \{4, 6, 8, 10, 12, 14\}$ on the 100,000 true unique users (hashes computed once per seed via `hash_items` and inserted via `add_hashes`, with all 3,000 runs persisted in SQLite `experiment_runs` and cross-verified with `sql/queries.sql` query d):

| $p$ | Registers $m = 2^p$ | Theoretical SE ($1.04/\sqrt{m}$) | Empirical SE (500 trials) | Diff (Emp − Theory) | Mean Error (Bias) | 95% $\chi^2$ CI | Theory in CI? |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 4 | 16 | 26.0000% | 28.0075% | +2.0075% | +1.3117% | [26.37%, 29.86%] | False |
| 6 | 64 | 13.0000% | 13.3315% | +0.3315% | +0.8957% | [12.55%, 14.21%] | True |
| 8 | 256 | 6.5000% | 6.5435% | +0.0435% | +0.3660% | [6.16%, 6.98%] | True |
| 10 | 1,024 | 3.2500% | 3.0313% | -0.2187% | -0.0459% | [2.85%, 3.23%] | False |
| 12 | 4,096 | 1.6250% | 1.5830% | -0.0420% | -0.0245% | [1.49%, 1.69%] | True |
| 14 | 16,384 | 0.8125% | 0.7551% | -0.0574% | +0.0343% | [0.71%, 0.81%] | False |

![HLL Theory vs Experiment](hll_theory_vs_experiment.png)

### 5.5 Experiment 2: Error vs. $n$ and Effect of Linear Counting (100 trials/point; 30 at 1M)

| True $n$ | $p=10$ With LC | $p=10$ Without LC | $p=14$ With LC | $p=14$ Without LC |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.86% | 7,326.89% | **0.03%** | **118,118.61%** |
| 50 | 1.66% | 1,424.39% | 0.27% | 23,582.12% |
| 100 | 1.70% | 687.16% | 0.45% | 11,765.15% |
| 500 | 1.99% | 101.31% | 0.48% | 2,311.76% |
| 1,000 | 2.02% | 32.96% | 0.39% | 1,130.42% |
| 5,000 | 2.44% | 2.44% | 0.42% | 187.88% |
| 10,000 | 2.60% | 2.60% | 0.42% | 73.23% |
| 100,000 | 2.34% | 2.34% | 0.63% | 0.63% |
| 1,000,000 | 3.06% | 3.06% | 0.52% | 0.52% |

![HLL Error vs Cardinality n](hll_error_vs_n.png)

### 5.6 Experiment 3: Memory and Best-of-3 Speed Comparison

Note: Python `set` RAM is measured via `tracemalloc`, HLL RAM via `registers.nbytes`, and SQLite footprint via database file size on disk (**disk storage, not working RAM**). Runtimes report the minimum of 3 `time.perf_counter()` runs.

| Distinct Users ($n$) | Python `set` RAM (`tracemalloc`) | `set` Best Time | SQLite DB File (Disk) | SQL Query Best | SQL Load+Query | HLL ($p=14$) RAM | HLL Best Time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1,044,504 B | 0.0002 s | 192,512 B | 0.0013 s | 0.0067 s | 16,384 B | 0.0124 s |
| 100,000 | 9,394,624 B | 0.0051 s | 1,900,544 B | 0.0155 s | 0.0659 s | 16,384 B | 0.1183 s |
| 1,000,000 | 85,554,649 B | 0.0752 s | 19,095,552 B | 0.1826 s | 0.7068 s | **16,384 B** | 1.1868 s |

![Memory and Speed Comparison](memory_and_speed.png)

### 5.7 Experiment 4: Confidence Check (`p = 14`, 1,000 Trials, `n = 100,000`)

Theoretical SE $= 0.8125\%$; observed empirical SE across 1,000 trials $= 0.7689\%$ (mean bias $+0.0168\%$):

| Error Band | Bound | Observed Fraction | `scipy.stats.norm` Target |
| --- | ---: | ---: | ---: |
| $\pm 1\;\mathrm{SE}$ | $\pm 0.8125\%$ | **70.20%** | 68.27% |
| $\pm 2\;\mathrm{SE}$ | $\pm 1.6250\%$ | **97.10%** | 95.45% |
| $\pm 3\;\mathrm{SE}$ | $\pm 2.4375\%$ | **100.00%** | 99.73% |

![HLL Confidence Check Histogram](hll_confidence_check.png)

### 5.8 Experiment 5: Merge Test on Overlapping Streams

| Metric | Server A (500k events) | Server B (500k events) | True Overlap | Naive Sum (Est A + Est B) | Merged HLL Union | True Union |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Distinct Users | 59,461 true / 59,516.98 est | 59,635 true / 60,003.54 est | 19,096 | 119,520.52 | **99,277.99** | 100,000 |
| Error vs. True Union | — | — | — | **+19.52%** | **-0.72%** | 0.00% |

![HLL Merge Overlap Comparison](hll_merge_overlap.png)

---

## 6. Theory vs. Experiment

Comparing our empirical measurements directly against theoretical predictions shows strong agreement along with informative, honest discrepancies:

1. **Standard Error Convergence & 95% $\chi^2$ Confidence Intervals (Exp 1):**
   Across three orders of magnitude of $m$ ($16$ to $16{,}384$), empirical standard error tracks $1.04 / \sqrt{m}$ tightly (`0.7551%` observed vs `0.8125%` theory at $p=14$, gap `-0.0574%`). At $p=6, 8, 12$, the theoretical curve lies squarely inside the 95% chi-square confidence interval. Where theory sits slightly outside the CI, the mechanisms are clear and expected:
   - **Small-$m$ harmonic right-skew ($p=4$, $m=16$):** Empirical SE (`28.0075%`, CI `[26.37%, 29.86%]`) exceeds `26.0000%` and shows `+1.3117%` positive mean bias because with only 16 registers, the asymptotic constant $1.04/\sqrt{m}$ understates small-$m$ variance and rare high-$\rho$ runs skew the harmonic mean upward.
   - **Finite-sample wiggle & shared-seed sampling ($p=10$, $p=14$):** With 500 trials, the relative 95% CI half-width is only $\sim \pm 6\%$, and `p=10` (`3.2500%` vs CI `[2.85%, 3.23%]`) and `p=14` (`0.8125%` vs CI `[0.711%, 0.805%]`) miss the CI upper edge by just `0.02%` and `0.008%` respectively. Notably, the exact asymptotic Flajolet constant is $\beta_\infty = 1.03896$ (`1.03896/128 = 0.8117%`), and sharing one 500-seed hash draw across all $p$ introduces mild correlation across precisions.

2. **Normal Error Bands (Exp 4):**
   Across 1,000 fresh trials at $p=14$, observed coverage (`70.20%`, `97.10%`, `100.00%`) matches and slightly exceeds the `scipy.stats.norm` benchmarks (`68.27%`, `95.45%`, `99.73%`) because the empirical SD in that 1,000-trial sample (`0.7689%`) was slightly tighter than `0.8125%`.

3. **Small-Range Linear Counting (Exp 2):**
   Theory predicts raw HLL fails whenever $n \ll 2.5m$ because empty registers ($M[j]=0 \implies 2^0=1$) anchor the harmonic sum near $m$, forcing raw estimates around $\alpha_m m \approx 11{,}818$ regardless of $n$. Experiment 2 confirms this dramatically across 100 trials/point: at $p=14, n=10$, raw HLL suffers **118,118.61% error**, while switching `small_range_correction=True` drops error to **0.03%**. Above $n = 2.5m$ ($2{,}560$ for $p=10$; $40{,}960$ for $p=14$), both curves converge identically.

4. **CMS Bounds vs. Zipf Reality (`cms_width_plot.py`, `test_cms.py`):**
   At all tested widths ($w = 100 \dots 10{,}000$, fixed $d = 5$), **100.00%** of unique items fell within $(e/w)N$ (stronger than the $1-\delta$ worst-case guarantee), and average error dropped nearly **2,000x** (`237.42` down to `0.12`)—consistently **>10x below** the theoretical bound. Because Zipf concentrates 82.8% of total mass in the top 1% of users, most of the 5 rows avoid colliding with the top heavy hitters for a given low-frequency user, letting the `min` operator isolate a near-zero collision bucket.

5. **The Honest Runtime Trade-off (Exp 3):**
   While HLL achieves a **5,221.8x RAM advantage** at $n = 1{,}000{,}000$ (`16,384 B` vs `85,554,649 B` via `tracemalloc`), its best-of-3 runtime (`1.1868s`) was **15.8x slower** than Python `set` (`0.0752s`) and **6.5x slower** than SQLite's `COUNT(DISTINCT)` query (`0.1826s`). Python's built-in `set` executes `SipHash` and probing in compiled C, whereas `from_iterable` invokes `hashlib.blake2b` + Python method calls 1,000,000 times. Thus, in pure Python, HLL wins decisively on **memory**, **streamability**, and **mergeability**, not single-process CPU speed.

---

## 7. Interpretation for a Non-Technical Reader

Suppose you run a busy online store with two web servers—East and West—and a million daily visits.

- **How HyperLogLog works:** If you want to know how many *different* shoppers visited today, keeping a list of every shopper's ID card quickly fills up memory (81+ megabytes for a million names). Instead, HyperLogLog plays a clever lottery game: it assigns every shopper a random-looking serial number and only remembers the *longest streak of zeros* at the start of those numbers across 16,384 tiny slots—a scorecard that fits in **16 kilobytes** (smaller than a single phone photo). By looking at the rarest streaks seen, it guesses the total crowd within **about 0.8%**, without storing a single shopper's name.
- **Why merging matters:** If East Server counts 59,517 shoppers and West Server counts 60,004, you cannot simply add them (`119,521`) because 19,096 loyal shoppers visited *both* servers! Merging the two 16-kilobyte HLL scorecards simply takes the higher score in each slot—giving **`99,278`** (within 0.72% of the true `100,000` shoppers) without shipping millions of log lines over the network.
- **How Count-Min Sketch works:** To spot your busiest VIPs (or abusive bots), Count-Min Sketch keeps five small tally sheets of 2,719 slots each (**106 kilobytes** total). Every click adds `+1` to one slot per sheet. Sometimes two shoppers share a slot and bump the number up slightly, so checking a shopper's score takes the **lowest** of their five slots. It *never* undercounts anyone, and in our 1,000,000-visit test it found all 20 of the top 20 heaviest users in the exact right order.

---

## 8. Limitations and Future Work

1. **Pure-Python Hashing Throughput:** Per-item `hashlib.blake2b` calls in Python cost `1.19s` per million items. Replacing BLAKE2b with a fast non-cryptographic C-extension hash (`xxhash` or Cython `MurmurHash3`) and batching with `add_hashes` would yield a 10x–30x speedup while preserving uniform bit entropy.
2. **One-Sided CMS Bias:** Standard Count-Min Sketch only overestimates. Under uniform or lightly skewed streams with tight memory, low-frequency items absorb background noise. Implementing **Count-Mean-Min (CMM)** (subtracting the estimated row noise $(N - \hat{f})/w$) or **Conservative Update** (only incrementing rows up to the new minimum) significantly reduces overestimation error without extra memory.
3. **Candidate Set Dependency in `top_n`:** Our `top_n(cms, candidate_items, n=20)` assumes a caller can supply candidate user IDs. In a truly unbounded infinite stream, maintaining an inline fixed-size **Misra-Gries** or **HeavyKeeper** min-heap alongside CMS allows top-$k$ tracking in strict $O(k)$ space without keeping all unique IDs.
4. **No Deletions or Time-Window Expiry:** Neither standard HLL nor unsigned CMS supports deleting expired events (e.g., rolling 7-day distinct visitors over arbitrary sliding windows). Future extensions should pair **Sliding HyperLogLog** (storing timestamped `(rho, ts)` tuples per register) or time-bucketed hourly sketches that merge on demand, plus signed **Count Sketch** when decrements are required.
5. **Ad-Hoc Filtering Limits:** Sketches answer pre-chosen keys (`user_id`). Arbitrary SQL slice-and-dice queries (`WHERE page = '/pricing' AND ...`) still require an analytical warehouse like SQLite or pre-partitioned sketch cubes.

---

## 9. Appendix: AI-Tool Disclosure and References

### A.1 AI-Tool Disclosure
AI coding assistance (Google Antigravity) was used to help scaffold, audit, and review Python modules (`src/data_gen.py`, `src/db.py`, `src/hll.py`, `src/demo_hll.py`, `src/cms.py`, `src/merge.py`, `src/cms_width_plot.py`, `src/experiments.py`), SQL scripts (`sql/schema.sql`, `sql/queries.sql`), unit tests (`tests/*.py`), the Jupyter notebook (`notebooks/experiments.ipynb`), and documentation (`README.md`, `reports/report.md`, `reports/slides_outline.md`, `reports/viva_questions.md`, `reports/data_quality_log.md`). All mathematical formulas, algorithms, seeds, SQLite tables, and empirical numbers reported in this document were directly executed, cross-verified against exact SQL queries, and tested via `pytest` (`30 passed`).

### A.2 References
1. Flajolet, P., Fusy, É., Gandouet, O., & Meunier, F. (2007). *HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm.* Discrete Mathematics and Theoretical Computer Science (DMTCS), AH, 127–146.
2. Cormode, G., & Muthukrishnan, S. (2005). *An improved data stream summary: the count-min sketch and its applications.* Journal of Algorithms, 55(1), 58–75.
3. Whang, K.-Y., Vander-Zanden, B. T., & Taylor, H. M. (1990). *A linear-time probabilistic counting algorithm for database applications.* ACM Transactions on Database Systems (TODS), 15(2), 208–229.
4. Heule, S., Nunkesser, M., & Hall, A. (2013). *HyperLogLog in practice: algorithmic engineering of a state of the art cardinality estimation algorithm.* Proceedings of EDBT, 683–692.
5. Saarinen, M.-J., & Aumasson, J.-P. (2015). *The BLAKE2 Cryptographic Hash and Message Authentication Code (MAC).* IETF RFC 7693.
