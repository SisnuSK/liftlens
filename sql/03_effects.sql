-- 03_effects.sql: outcome means by arm and the raw difference of each email arm vs. control.
-- Confidence intervals and tests are added in abtest.py.
-- Input table: hillstrom.
WITH long AS (
    UNPIVOT (
        SELECT segment,
               CAST(visit AS DOUBLE)      AS visit,
               CAST(conversion AS DOUBLE) AS conversion,
               CAST(spend AS DOUBLE)      AS spend
        FROM hillstrom
    )
    ON visit, conversion, spend
    INTO NAME outcome VALUE value
),
by_arm AS (
    SELECT segment, outcome, COUNT(*) AS n, AVG(value) AS mean, VAR_SAMP(value) AS var
    FROM long
    GROUP BY segment, outcome
)
SELECT
    t.segment                   AS arm,
    t.outcome,
    t.n                         AS n_treated,
    t.mean                      AS mean_treated,
    t.var                       AS var_treated,
    c.n                         AS n_control,
    c.mean                      AS mean_control,
    c.var                       AS var_control,
    t.mean - c.mean             AS diff,
    (t.mean - c.mean) / c.mean  AS relative_lift
FROM by_arm t
JOIN by_arm c
  ON c.outcome = t.outcome AND c.segment = 'No E-Mail'
WHERE t.segment <> 'No E-Mail'
ORDER BY arm, outcome;
