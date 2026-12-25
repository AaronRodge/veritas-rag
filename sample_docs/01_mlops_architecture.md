# Production MLOps & Data Pipeline Architecture

## 1. JSON-to-SQL Ingestion & Schema Validation
All upstream webhook and partner payloads arrive as irregular nested JSON documents. Before any record enters the analytics warehouse, our ingestion worker runs strict Pydantic v2 validation to enforce required fields, data types, and enum bounds.

- Records failing schema validation are routed to a Dead Letter Queue (DLQ) with structured error payloads rather than silently dropping rows.
- Nested arrays and metadata objects are normalized into relational PostgreSQL tables using deterministic foreign keys and idempotent `UPSERT` operations keyed by `event_id`.
- Every batch run executes automated row-count, null-rate, and primary-key uniqueness assertions before promoting the staging partition to production.

## 2. Inference Latency SLAs & Canary Rollouts
Production inference endpoints must maintain a **P95 end-to-end latency under 350 milliseconds** and **99.95% uptime** across business hours.

- New model weights or preprocessing pipelines are never rolled out to 100% of live traffic at once. Every release begins with a **10% canary traffic split** for 24 hours while tracking error rate, prediction distribution shift, and latency histograms.
- Automatic rollback triggers immediately if P95 latency exceeds 500 milliseconds for 5 consecutive minutes or if HTTP 5xx errors exceed 0.5%.

## 3. Feature Drift & Model Monitoring
Silent accuracy degradation is detected using Population Stability Index (PSI) and Jensen-Shannon divergence computed daily on production feature slices.

- A **PSI score above 0.20** triggers a high-priority data-drift alert in Slack and schedules an offline retraining evaluation against the golden holdout set.
- Ensemble models combining Logistic Regression, Random Forest, and Gradient Boosting are re-benchmarked weekly using Top-1 accuracy, Top-3 accuracy, and macro F1-score.
