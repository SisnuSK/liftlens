-- 01_overview.sql: group sizes, outcome rates and spend by experimental arm.
-- Input table: hillstrom (raw columns).
SELECT
    segment,
    COUNT(*)                                        AS n,
    SUM(visit)                                      AS visits,
    SUM(conversion)                                 AS conversions,
    AVG(visit)                                      AS visit_rate,
    AVG(conversion)                                 AS conversion_rate,
    AVG(spend)                                      AS mean_spend,
    SUM(spend)                                      AS total_spend,
    AVG(spend) FILTER (WHERE conversion = 1)        AS mean_spend_converters
FROM hillstrom
GROUP BY segment
ORDER BY segment;
