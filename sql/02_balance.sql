-- 02_balance.sql: covariate means and sample variances by arm (long format).
-- Categorical covariates are expanded to 0/1 indicators so SMDs can be computed per level.
-- Input table: hillstrom.
WITH covariates AS (
    SELECT
        segment,
        CAST(recency AS DOUBLE)                         AS recency,
        CAST(history AS DOUBLE)                         AS history,
        CAST(mens AS DOUBLE)                            AS mens,
        CAST(womens AS DOUBLE)                          AS womens,
        CAST(newbie AS DOUBLE)                          AS newbie,
        CAST(zip_code = 'Rural' AS DOUBLE)              AS zip_code_Rural,
        CAST(zip_code = 'Surburban' AS DOUBLE)          AS zip_code_Surburban,
        CAST(zip_code = 'Urban' AS DOUBLE)              AS zip_code_Urban,
        CAST(channel = 'Multichannel' AS DOUBLE)        AS channel_Multichannel,
        CAST(channel = 'Phone' AS DOUBLE)               AS channel_Phone,
        CAST(channel = 'Web' AS DOUBLE)                 AS channel_Web
    FROM hillstrom
),
long AS (
    UNPIVOT covariates
    ON COLUMNS(* EXCLUDE (segment))
    INTO NAME covariate VALUE value
)
SELECT
    segment,
    covariate,
    COUNT(*)            AS n,
    AVG(value)          AS mean,
    VAR_SAMP(value)     AS var
FROM long
GROUP BY segment, covariate
ORDER BY covariate, segment;
