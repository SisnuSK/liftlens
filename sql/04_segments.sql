-- 04_segments.sql: conversion by arm within each level of the segmenting variables.
-- Input table: segment_input(t, conversion, newbie, zip_code, channel, recency, history),
-- registered by abtest.py as the TRAIN split of the primary comparison (exploratory analysis).
-- History quartile cut points are computed on segment_input itself.
WITH cuts AS (
    SELECT
        QUANTILE_CONT(history, 0.25) AS q1,
        QUANTILE_CONT(history, 0.50) AS q2,
        QUANTILE_CONT(history, 0.75) AS q3
    FROM segment_input
),
labeled AS (
    SELECT
        s.t,
        s.conversion,
        CAST(s.newbie AS VARCHAR)    AS newbie,
        s.zip_code,
        s.channel,
        CASE
            WHEN s.recency BETWEEN 1 AND 3 THEN '01-03'
            WHEN s.recency BETWEEN 4 AND 6 THEN '04-06'
            WHEN s.recency BETWEEN 7 AND 9 THEN '07-09'
            ELSE '10-12'
        END AS recency_bucket,
        CASE
            WHEN s.history <= c.q1 THEN 'Q1'
            WHEN s.history <= c.q2 THEN 'Q2'
            WHEN s.history <= c.q3 THEN 'Q3'
            ELSE 'Q4'
        END AS history_quartile
    FROM segment_input s CROSS JOIN cuts c
),
long AS (
    UNPIVOT labeled
    ON newbie, zip_code, channel, recency_bucket, history_quartile
    INTO NAME dimension VALUE level
)
SELECT
    dimension,
    level,
    COUNT(*) FILTER (WHERE t = 1)                   AS n_treated,
    SUM(conversion) FILTER (WHERE t = 1)            AS conv_treated,
    COUNT(*) FILTER (WHERE t = 0)                   AS n_control,
    SUM(conversion) FILTER (WHERE t = 0)            AS conv_control
FROM long
GROUP BY dimension, level
ORDER BY dimension, level;
