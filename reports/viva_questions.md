# Viva Questions & Simple Answers (M1 to M5)

---

## Member 1 (M1) — Synthetic Data & SQLite Warehouse

**Q1. Why did `src/data_gen.py` normalize probabilities over `1..n_users` and force one initial visit per user instead of using `numpy.random.zipf`?**
> **Answer:** `numpy.random.zipf` has an unbounded support and can emit IDs larger than `n_users`, while random sampling alone could miss rare tail users. Normalizing $1/k^\alpha$ over exact ranks `1..n_users` and seeding one initial event per user guarantees the true distinct user count is strictly `n_users` (`100,000`), verified by an `assert` at the end of generation.

**Q2. Why did the rolling 7-day unique visitors query (`sql/queries.sql` query c) use a CTE of distinct `(day, user_id)` pairs plus a self-join instead of `COUNT(DISTINCT user_id) OVER (...)`?**
> **Answer:** SQLite does not support `COUNT(DISTINCT ...)` as a window function. Building a `daily_users` CTE and self-joining `du.day BETWEEN DATE(c.day, '-6 days') AND c.day` gives the true deduplicated 7-day count (`32,145` to `32,463`), whereas our second window-function version (`SUM(daily_unique_users) OVER (...)`) sums daily counts (`44,016`–`44,115`) and double-counts returning visitors across days.

**Q3. Why did `bulk_load_csv` use a two-pass streaming approach, and how did you compute standard deviation in SQLite without `STDEV()`?**
> **Answer:** Because `visits.user_id` has a foreign key referencing `users.user_id` (`PRAGMA foreign_keys = ON`), Pass 1 loads `users` first and Pass 2 streams `visits` via `executemany` in one transaction. For query (d), because SQLite lacks `STDEV()`, we compute variance in SQL via `AVG(rel_error * rel_error) - AVG(rel_error) * AVG(rel_error)` and take `math.sqrt()` in Python.

---

## Member 2 (M2) — HyperLogLog Implementation

**Q1. Why does HyperLogLog take the harmonic mean of $2^{M[j]}$ instead of the normal arithmetic mean?**
> **Answer:** One lucky hash with an unusually long run of leading zeros (say $\rho = 25$) makes $2^{25}$ huge, which would blow up a regular arithmetic mean. The harmonic mean ($\alpha_m m^2 / \sum 2^{-M[j]}$) gives far less weight to single extreme outliers, keeping the variance small and predictable at $1.04 / \sqrt{m}$.

**Q2. What happens in HyperLogLog when the true distinct count $n$ is very small (like 10 users with $m = 16{,}384$ registers), and how does your code handle it?**
> **Answer:** Almost all 16,384 registers stay at 0 ($2^0 = 1$), so the raw harmonic formula predicts around 11,813 instead of 10 (118,119% average error!). When `small_range_correction=True`, the raw estimate is $\le 2.5m$, and at least one register is zero ($V > 0$), `src/hll.py` switches to Linear Counting, $m \ln(m / V)$, cutting error to `0.03%`.

**Q3. Why did `src/demo_hll.py` use `tracemalloc` instead of `sys.getsizeof(exact_set)` and why use 64-bit keyed `BLAKE2b`?**
> **Answer:** `sys.getsizeof(exact_set)` only measures the hash-table container and ignores the `1,000,000` user string objects inside it—whereas `tracemalloc` captures both (`85.4 MB` vs `16 KiB`, `5,215x` savings). Using 64-bit `blake2b(digest_size=8, key=seed.to_bytes(8, "little"))` avoids the $2^{32}$ hash collision range so no large-range correction is needed, and max $\rho \le 61$ fits cleanly in `np.uint8`.

---

## Member 3 (M3) — Count-Min Sketch & Merging

**Q1. Why does Count-Min Sketch never underestimate, and why do we take the minimum across the $d$ rows?**
> **Answer:** Because every item adds positive counts (`+count`) to one bucket in each row, a user's true count is guaranteed to be inside every one of its $d$ buckets—plus any extra counts from colliding users. Since collisions only add non-negative noise, every row is an upper bound on the true frequency, so the **minimum** across the $d$ rows is the cleanest estimate with the least collision noise.

**Q2. How are the dimensions $w$ and $d$ chosen from $\varepsilon$ and $\delta$, and what do those two parameters mean in plain words?**
> **Answer:** $w = \lceil e / \varepsilon \rceil$ controls how wide each row is, which limits how large the overestimation error can be (at most $\varepsilon N$, where $N$ is total events). $d = \lceil \ln(1/\delta) \rceil$ controls how many independent rows we keep, which limits how often a bad collision happens in all rows at once (failure probability at most $\delta$). For $\varepsilon=0.001, \delta=0.01$, we get $w=2{,}719, d=5$.

**Q3. Why must two sketches have the exact same `seed` (and dimensions) before calling `.merge()`, and how does `top_n` use `heapq`?**
> **Answer:** Merging adds corresponding CMS buckets (or takes element-wise max in HLL) by column/register index. If two servers used different seeds or widths, the same user would hash to completely different positions, producing garbage sums. For `top_n`, instead of sorting all $K$ candidate items in $O(K \log K)$, we keep a min-heap of size $n=20$ (`O(K \log n)`), evicting the smallest score whenever a heavier user arrives—recovering `20/20` top users in `20/20` exact order.

---

## Member 4 (M4) — Experiments & Theory vs. Experiment

**Q1. In Experiment 1, why did `p=4` (`m=16`) show a `+2.01%` gap above the theoretical SE (`28.01%` vs `26.00%`, outside the 95% $\chi^2$ CI), while `p=14` was `-0.06%` away?**
> **Answer:** Two reasons: first, $1.04/\sqrt{m}$ is an asymptotic limit as $m \to \infty$; at $m=16$ (`p=4`), rare high-$\rho$ draws make the harmonic-mean distribution right-skewed with slightly higher variance and `+1.31%` positive bias. Second, measuring SD over 500 finite seeds has roughly $\pm 3.2\%$ relative sampling uncertainty ($\mathrm{SE}/\sqrt{2 \times 499}$), so `p=10` and `p=14` sit right on the edge of the 95% $\chi^2$ CI (`3.03%` vs `[2.85%, 3.23%]`, `0.76%` vs `[0.71%, 0.81%]`).

**Q2. In Experiment 3, why was pure-Python HLL slower (`1.19s` best-of-3) than Python `set` (`0.075s`) at 1,000,000 items, and why did you note SQLite's size is disk storage?**
> **Answer:** Python's `set` runs `SipHash` and probing in compiled C, whereas `from_iterable` runs Python per-item calls to cryptographic `hashlib.blake2b`. HLL wins on **constant 16 KiB RAM** (`5,222x` smaller than `set`'s `85.6 MB`) and mergeability, not pure-Python CPU loops. We explicitly label SQLite's `19.1 MB` as database file storage on disk rather than working RAM so the comparison stays apples-to-apples honest.

**Q3. How did Experiment 5 prove naive addition fails, and how did `hash_items` + `add_hashes` speed up Experiment 1?**
> **Answer:** In Experiment 5, Server A saw `59,461` true users and Server B saw `59,635`, with `19,096` overlapping users. Summing their HLL estimates gave `119,520.52` (`+19.52%` error), whereas merging registers gave `99,277.99` (`-0.72%` error vs `100,000`). In Experiment 1, because `p` only changes how the 64 bits are split, `hash_items` hashes the 100,000 unique IDs once per seed and vectorized `add_hashes` (`np.maximum.at`) builds all 6 precisions `p=4..14` from the same `uint64` array.

---

## Member 5 (M5) — Synthesis, Interpretation & Limitations

**Q1. How would you explain what HyperLogLog and Count-Min Sketch do to a non-technical product manager in two sentences?**
> **Answer:** HyperLogLog estimates how many unique visitors came to your site using only a tiny 16-kilobyte scorecard—staying within 1% of the exact number without storing a single user ID—by watching how rare the "luckiest" user hashes look. Count-Min Sketch uses a small 109-kilobyte tally grid to track who your busiest power users are so multiple servers can combine their tallies in seconds without ever undercounting anyone.

**Q2. What is the main practical limitation of our current Count-Min Sketch and `top_n` setup in a true streaming pipeline?**
> **Answer:** First, standard CMS has a one-sided bias—counts can only be overestimated due to collisions, never underestimated (which variants like Count-Mean-Min mitigate). Second, `top_n(cms, candidate_items)` needs a list of candidate user IDs to query; in an unbounded infinite stream where you cannot keep all unique IDs, you would pair CMS with a small fixed-size candidate tracker (such as a Misra-Gries summary or streaming min-heap updated on every arrival).

**Q3. What kinds of queries can our SQLite warehouse answer that HLL and CMS cannot?**
> **Answer:** Neither standard HLL nor unsigned CMS supports arbitrary ad-hoc filtering, retroactive time-window slicing (like our rolling 7-day window query across arbitrary historical date ranges), or exact item-level deletion. SQLite handles exact historical slicing, relational joins (`users` to `visits`), and audit-grade exact counts, while HLL and CMS excel at low-memory, real-time, distributed aggregation.
