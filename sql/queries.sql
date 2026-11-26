-- Analytical SQL queries for SQLite.

-- =============================================================================
-- a) COUNT(DISTINCT user_id) overall and per day
--    Combines the global distinct user count ('OVERALL') with the daily
--    distinct user breakdown sorted chronologically.
-- =============================================================================
WITH overall AS (
    SELECT
        'OVERALL' AS period,
        COUNT(DISTINCT user_id) AS distinct_users,
        COUNT(*) AS total_visits
    FROM visits
),
daily AS (
    SELECT
        DATE(timestamp) AS period,
        COUNT(DISTINCT user_id) AS distinct_users,
        COUNT(*) AS total_visits
    FROM visits
    GROUP BY DATE(timestamp)
)
SELECT period, distinct_users, total_visits
FROM (
    SELECT period, distinct_users, total_visits, 0 AS sort_group FROM overall
    UNION ALL
    SELECT period, distinct_users, total_visits, 1 AS sort_group FROM daily
)
ORDER BY sort_group ASC, period ASC;


-- =============================================================================
-- b) Top 10 pages by distinct visitors
--    Ranks pages by unique visitors (with total visits and page path as
--    deterministic tie-breakers).
-- =============================================================================
SELECT
    page,
    COUNT(DISTINCT user_id) AS distinct_visitors,
    COUNT(*) AS total_visits
FROM visits
GROUP BY page
ORDER BY distinct_visitors DESC, total_visits DESC, page ASC
LIMIT 10;


-- =============================================================================
-- c) Rolling 7-day unique visitors
--    NOTE: SQLite does not allow COUNT(DISTINCT ...) OVER (...), so we first
--    build a CTE of distinct (day, user_id) pairs and self-join each day in
--    the calendar with the previous 6 days (day BETWEEN date(d, '-6 days') AND d).
--    This gives the EXACT deduplicated 7-day rolling unique visitor count.
-- =============================================================================
WITH RECURSIVE
bounds AS (
    SELECT
        MIN(DATE(timestamp)) AS min_day,
        MAX(DATE(timestamp)) AS max_day
    FROM visits
),
calendar(day) AS (
    SELECT min_day FROM bounds WHERE min_day IS NOT NULL
    UNION ALL
    SELECT DATE(day, '+1 day')
    FROM calendar, bounds
    WHERE day < bounds.max_day
),
daily_users AS (
    SELECT DISTINCT
        DATE(timestamp) AS day,
        user_id
    FROM visits
)
SELECT
    c.day AS visit_date,
    COUNT(DISTINCT du.user_id) AS rolling_7d_unique_visitors
FROM calendar c
LEFT JOIN daily_users du
    ON du.day BETWEEN DATE(c.day, '-6 days') AND c.day
GROUP BY c.day
ORDER BY c.day ASC;

-- Second version (window function over daily distinct counts):
-- Computes a 7-day rolling SUM and AVG of *daily* distinct user counts rather
-- than deduplicating users across days. Because the same visitor returning on
-- multiple days within a 7-day window is counted once per active day, this
-- window-function sum ALWAYS overcounts relative to the exact self-join above
-- (unless every user visits on at most one day).
--
-- WITH daily_counts AS (
--     SELECT
--         DATE(timestamp) AS day,
--         COUNT(DISTINCT user_id) AS daily_unique_users
--     FROM visits
--     GROUP BY DATE(timestamp)
-- )
-- SELECT
--     day AS visit_date,
--     daily_unique_users,
--     SUM(daily_unique_users) OVER (
--         ORDER BY day ASC
--         ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
--     ) AS sum_of_daily_uniques_7d,
--     AVG(daily_unique_users) OVER (
--         ORDER BY day ASC
--         ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
--     ) AS avg_daily_uniques_7d
-- FROM daily_counts
-- ORDER BY day ASC;


-- =============================================================================
-- d) Per-p mean and variance of rel_error from experiment_runs
--    SQLite has no built-in STDEV() aggregate, so we compute variance via
--    AVG(x*x) - AVG(x)*AVG(x) (clamped at 0.0 against float rounding), plus
--    the Bessel-corrected sample variance (N / (N - 1)). Take math.sqrt() in
--    Python to obtain the standard deviation.
-- =============================================================================
SELECT
    p,
    COUNT(*) AS n_trials,
    AVG(rel_error) AS mean_rel_error,
    MAX(0.0, AVG(rel_error * rel_error) - AVG(rel_error) * AVG(rel_error)) AS var_rel_error_pop,
    CASE
        WHEN COUNT(*) > 1 THEN
            MAX(0.0, AVG(rel_error * rel_error) - AVG(rel_error) * AVG(rel_error))
            * (CAST(COUNT(*) AS REAL) / (COUNT(*) - 1.0))
        ELSE 0.0
    END AS var_rel_error_sample
FROM experiment_runs
GROUP BY p
ORDER BY p ASC;


-- =============================================================================
-- e) Top 20 most frequent users (ground truth for Count-Min Sketch comparison)
--    Computes exact per-user visit frequencies in descending order.
-- =============================================================================
SELECT
    user_id,
    COUNT(*) AS visit_count
FROM visits
GROUP BY user_id
ORDER BY visit_count DESC, user_id ASC
LIMIT 20;
