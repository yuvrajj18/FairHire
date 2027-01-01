-- One row per model, feature set, cutoff and fictional cohort.
WITH decisions AS (
 SELECT *, score >= :cutoff AS selected FROM predictions
)
SELECT model, features, cohort, :cutoff AS cutoff,
       count(*) AS applicants, sum(qualified) AS qualified,
       sum(selected) AS selected, sum(selected * qualified) AS hits,
       sum(selected = qualified) AS correct,
       avg(selected) AS selection_rate,
       avg(CASE WHEN qualified THEN selected END) AS recall,
       avg(CASE WHEN NOT qualified THEN selected END) AS false_positive_rate
FROM decisions
GROUP BY model, features, cohort
ORDER BY model, features, cohort
