WITH flagged AS (
    SELECT
        CASE WHEN f0 <= 21.927167859403813 THEN 1 ELSE 0 END AS is_target,
        treatment,
        conversion
    FROM experiment
)
SELECT
    is_target,
    treatment,
    COUNT(*) AS users,
    SUM(conversion) AS converted_users,
    ROUND(100.0 * AVG(conversion), 4) AS conversion_rate_pct
FROM flagged
GROUP BY is_target, treatment
ORDER BY is_target DESC, treatment;
