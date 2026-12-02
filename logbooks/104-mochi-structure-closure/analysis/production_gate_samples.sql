SELECT seq, job_id, execution_uid, timestamp_ms, name, value, attributes_json
FROM "telemetry_v1.marinskyrl"
WHERE timestamp_ms >= 1795737600000 AND timestamp_ms < 1796225400000
  AND name = 'training_metric_value'
  AND (
    job_id LIKE '%2026.11.27.715/%'
    OR job_id LIKE '/benfeuer/mochi-lr-3e-5-ratio-2026.11.29.735/%'
    OR job_id LIKE '%2026.11.30.739/%'
  )
  AND json_get(attributes_json, 'metric') IN (
    'policy/mismatch/pooled/kl_k3', 'policy/mismatch/staleness0/kl_k3',
    'async/staleness_mean', 'async/staleness_max'
  )
ORDER BY job_id, timestamp_ms, seq;
