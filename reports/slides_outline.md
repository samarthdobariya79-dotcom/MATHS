# 8-Minute Team Presentation Outline (5 Speakers)

**Total Runtime:** 8.0 minutes | **Format:** 10 slides (2 slides per speaker)

---

## M1 — Problem, Synthetic Data, and SQLite Warehouse (1.5 min)

### Slide 1: Why Exact Counting Breaks at Scale
- Counting distinct visitors (`COUNT(DISTINCT)`) and top heavy hitters requires storing every seen ID in memory or on disk.
- At 1,000,000 unique users, a Python `set` consumes **85.6 MB (81.6 MiB)** measured via `tracemalloc`; at web scale across multiple servers, exact sets explode RAM and cannot merge without shuffling raw logs.
- **Our goal:** Build and validate sub-linear streaming sketches — **HyperLogLog (HLL)** for distinct counts and **Count-Min Sketch (CMS)** for frequencies — against an exact SQLite warehouse ground truth.
- **Speaker Notes (~45s):** "Imagine a website getting millions of hits across multiple servers. Asking a simple question like 'how many unique users visited this week?' forces a database or Python set to remember every single ID—taking over 80 megabytes for just one million users and making multi-server merges slow. Our project solves this by implementing two probabilistic data structures from scratch—HyperLogLog and Count-Min Sketch—and testing them rigorously against an exact SQLite warehouse."

### Slide 2: Zipf Traffic Model, SQLite Schema & Data Quality
- Generated three 1,000,000-event datasets (`visits_1000.csv`, `visits_10000.csv`, `visits_100000.csv`) with Zipf skew (`alpha = 1.3`, `seed = 42`), asserting every user appears at least once.
- Normalized SQLite schema (`users`, `visits`, `exact_counts`, `experiment_runs`) with foreign keys and indexes (`idx_visits_user_id`, `idx_visits_timestamp`, `idx_visits_page_user`).
- **EDA & Quality Verification:** 0 nulls, 0 duplicate primary keys, 0 users without visits, 0 FK violations; heavy skew where **71.07%** of users visit once while the **top 20 users drive 60.83%** of all traffic.
- **Speaker Notes (~45s):** "To mirror real web traffic, we generated 1-million-row visit logs using a Zipf power-law distribution where every user appears at least once so ground truth is exact. We loaded them into a 4-table SQLite warehouse—including an `experiment_runs` table linked to `exact_counts`—and verified zero nulls, duplicate IDs, or foreign-key errors. Exploratory SQL queries confirm classic heavy-tailed traffic: over 71,000 users visit just once, while the top 20 users account for over 60% of all clicks."

---

## M2 — HyperLogLog From Scratch (2.0 min)

### Slide 3: How HyperLogLog Counts Without Storing IDs
- **Core intuition:** Hash each `user_id` into uniform random 64-bit strings; seeing a long run of leading zeros is rare—just like flipping 10 heads in a row means you probably flipped the coin ~1,000 times.
- Split the 64-bit keyed BLAKE2b hash (`key=seed.to_bytes(8, "little")`) into two parts: first $p$ bits pick one of $m = 2^p$ registers, and the remaining $64 - p$ bits give leading-zero rank $\rho$ (with `add_hashes` vectorizing multi-`p` experiments).
- Store only `max(rho)` per register in a compact `np.uint8` array; at `p = 14`, all registers fit in **16,384 bytes (16 KiB)** regardless of stream size.
- **Speaker Notes (~60s):** "How do you count a million users in 16 kilobytes? Think of coin flips: if someone tells you the longest streak of heads they saw was 20, you know they flipped a huge number of times without needing a list of every flip. HyperLogLog turns each user ID into a 64-bit random-looking binary string using keyed BLAKE2b. The first p bits pick a bucket, and we count the leading zeros in the remaining bits, storing only the highest count seen per bucket in an 8-bit unsigned NumPy array."

### Slide 4: Bias Correction, Linear Counting & Memory Savings
- Combine registers using a **harmonic mean** (dampens lucky extreme runs) scaled by bias constant $\alpha_m$: $\hat{E} = \alpha_m m^2 / \sum_j 2^{-M[j]}$, with theoretical SE $= 1.04/\sqrt{m}$ (`0.81%` at $p=14$).
- **Small-range fix:** When $\hat{E} \le 2.5m$ and empty registers $V > 0$, switch to **Linear Counting** $m \ln(m/V)$ (`small_range_correction=True`) to prevent massive small-$n$ inflation.
- **M2 Demo result:** For `n = 1,000,000`, HLL (`p=14`) estimates `990,973.4` (`0.90%` error) in **16 KiB** vs **81.49 MiB** measured via `tracemalloc` for a Python `set` (**5,215.1x** savings).
- **Speaker Notes (~60s):** "Averaging all buckets with a harmonic mean keeps a single lucky hash from blowing up the estimate, giving a predictable standard error of 1.04 divided by the square root of m—just 0.81% at p=14. For small crowds where many buckets are still zero, we automatically switch to Linear Counting so the estimate stays accurate even at 10 users. In our demo at one million users, HyperLogLog gets within 0.9% of truth using 16 kilobytes instead of 81.5 megabytes—over 5,200 times less memory."

---

## M3 — Count-Min Sketch & Distributed Merging (1.5 min)

### Slide 5: Count-Min Sketch & Error-vs-Width Trade-off
- Compact 2D `np.int64` grid of depth $d = \lceil \ln(1/\delta) \rceil$ rows and width $w = \lceil e/\varepsilon \rceil$ columns (`w=2719, d=5` -> **108.8 KiB** for $\varepsilon=0.001, \delta=0.01$).
- Each row $i$ uses BLAKE2b keyed with `seed + i`; `update` increments all $d$ buckets and `query` returns the **minimum** across rows (never underestimates).
- **Width experiment (`N=100,000`, `d=5`):** Growing $w$ from `100` to `10,000` drops average error from **`237.42`** to **`0.12`** (over 10x below the $(e/w)N$ bound), with 100% of items inside bound.
- **Speaker Notes (~45s):** "While HLL counts how many unique users exist, Count-Min Sketch estimates how often each user appears. It maintains a small 2D integer table—just 5 rows by 2,719 columns, or 109 kilobytes. Each event increments one bucket per row using independent keyed hashes, and querying returns the minimum of the five rows. Because counts only go up, CMS never underestimates, and taking the minimum filters out collisions. Widening the table from 100 to 10,000 drops average error from 237 counts down to 0.12."

### Slide 6: Mergeability & Streaming Top-20 Heavy Hitters
- **Exact mergeability:** HLL merges via element-wise `maximum(A, B)`; CMS merges via element-wise `sum(A, B)` — requiring only identical sketch parameters and seed.
- Split the 1,000,000-event `visits_100000.csv` log across two simulated servers (500k events each), sketched independently, and merged.
- **Result:** Merged HLL registers (`99,277.99`) and merged CMS tables are **100% bit-identical** to a single full-stream pass; `heapq` `top_n` recovers **`20/20` exact top users in `20/20` exact rank order** (`user_65363`: `235,299` vs `235,270` true).
- **Speaker Notes (~45s):** "Best of all, both sketches merge cleanly across distributed servers. HLL merges by taking the element-wise maximum of register arrays, and CMS merges by adding the tables. When we split our 1-million-event log in half to simulate two servers and merged their sketches, both the HLL registers and CMS tables came out bit-for-bit identical to processing the entire stream on one machine—and our min-heap `top_n` function recovered all 20 of the top 20 heavy hitters in exact order."

---

## M4 — Theory vs. Experiment & Benchmarks (2.0 min)

### Slide 7: Main Result — Standard Error & Small-Range Behavior
- **Experiment 1 (3,000 runs in SQLite):** Across $p \in \{4, 6, 8, 10, 12, 14\}$ on 100,000 unique users, empirical SE closely tracks $1.04/\sqrt{m}$ (`28.01%` vs `26.00%` at $p=4$; **`0.7551%` vs `0.8125%`** at $p=14$), with 95% $\chi^2$ confidence intervals enclosing theory at `p=6, 8, 12`.
- Small gaps (`+2.01%` at $p=4$, `<0.22%` for $p \ge 10$) come from small-$m$ right-skew in the harmonic mean and finite 500-trial sampling variance.
- **Experiment 2 (Linear Counting, 100 trials/pt; 30 at 1M):** Without small-range correction, `p=14, n=10` suffers **118,118.61%** error; Linear Counting reduces it to **0.03%**.
- **Speaker Notes (~65s):** "To verify theory against practice, we ran 500 seeds across all six precisions—3,000 runs total saved in SQLite—on 100,000 unique users. Look at the main log-scale graph: the green empirical curve with 95% chi-square error bars hugs the orange theoretical 1.04 over root-m line across three orders of magnitude. Small gaps at p=4 (+2.01%) shrink to -0.06% at p=14 because larger register counts remove harmonic-mean skewness. Experiment 2 confirms why Linear Counting is essential: without it, raw HLL overestimates 10 users by over 118,000%, whereas Linear Counting achieves 0.03% error."

### Slide 8: Confidence Check, Merge Overlap & Memory-Speed Trade-off
- **Experiment 4 (`p=14`, 1,000 trials):** Observed errors fall within $\pm 1 / \pm 2 / \pm 3$ SEs **`70.20%` / `97.10%` / `100.00%`** of the time (matching `scipy.stats.norm` `68.27% / 95.45% / 99.73%`).
- **Experiment 5 (Overlap):** Merging two 500k halves (`19,096` overlapping users) yields `99,278` (`-0.72%` error) vs `119,521` (`+19.52%` error) from naively summing separate estimates.
- **Experiment 3 (`n=1,000,000`, best-of-3):** HLL stays flat at **16 KiB** vs **81.6 MiB** (`set` via `tracemalloc`) and **18.2 MiB** (SQLite DB file on disk), though pure-Python `blake2b` takes `1.19s` vs `0.075s` (`set`) and `0.18s` (SQLite query).
- **Speaker Notes (~55s):** "Over 1,000 trials at p=14, the error distribution forms a clean bell curve matching SciPy's 68-95-99.7 normal rule. In our merge test, naively adding two server counts overestimates by nearly 20% due to 19,096 overlapping users, while HLL union stays within 0.72%. Finally, Experiment 3 highlights the honest engineering trade-off: HLL saves over 5,200x RAM at a million users, though our pure-Python cryptographic hash takes 1.19 seconds versus 0.075s for C-backed Python sets—a bottleneck easily eliminated with non-cryptographic C hashes in production."

---

## M5 — Conclusion, Limitations & Future Work (1.0 min)

### Slide 9: Takeaways for Technical & Business Stakeholders
- **Exactness is optional for analytics; bounded error is predictable:** With 16 KiB + 109 KiB (125 KiB total), teams can monitor real-time distinct visitors within $\pm 0.8\%$ and identify heavy hitters across distributed edge servers.
- Every theoretical bound — HLL $1.04/\sqrt{m}$, normal error bands, Linear Counting transition, CMS $(e/w)N$ PAC guarantee, and zero-loss mergeability — was confirmed empirically on 1M-row Zipf streams.
- Reproducible end-to-end codebase: **30/30 pytest tests passing**, SQLite audit trail, executed Jupyter notebook, and fixed deterministic seeds.
- **Speaker Notes (~30s):** "To summarize for decision-makers: instead of buying gigabytes of memory or waiting on slow central database joins across servers, two tiny summaries totaling 125 kilobytes let each server track both unique visitors within 1% and top power users, then combine results instantaneously with zero overlap double-counting."

### Slide 10: Limitations & Future Work
- **Hash CPU overhead:** Pure-Python BLAKE2b (`1.19s` per 1M items) can be replaced with vectorized C/Cython `xxHash64` or `MurmurHash3` for >10x throughput.
- **CMS one-sided bias & candidates:** Standard CMS only overestimates (solvable via **Count-Mean-Min** or **Conservative Update**), and `top_n` needs a candidate stream (solvable via an inline **Misra-Gries / HeavyKeeper** heap).
- **No deletions:** Neither standard HLL nor unsigned CMS supports `delete(item)`; sliding-window retention requires **Sliding HLL** or signed **Count Sketch**.
- **Speaker Notes (~30s):** "Of course, these sketches have clear boundaries: Python's BLAKE2b adds CPU cost compared to C-level non-cryptographic hashes; standard CMS always overestimates slightly and needs candidate IDs for top-N extraction; and neither standard sketch supports deleting expired users without switching to sliding-window or signed variants. Those make natural next steps for production deployment. Thank you, and we welcome your questions."
