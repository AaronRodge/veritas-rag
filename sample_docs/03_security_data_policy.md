# AI Data Governance, Privacy & Security Policy

## 1. PII Anonymization Before Model Ingestion
Personally Identifiable Information (PII)—including full legal names, personal email addresses, phone numbers, government IDs, and payment tokens—must be scrubbed or hashed prior to embedding generation or external LLM API calls.

- Structured tabular exports replace direct user identifiers with salted SHA-256 pseudonymous keys so analytics and semantic clustering preserve entity joins without exposing raw identities.
- Bring-Your-Own-Key (BYOK) LLM credentials provided during interactive evaluation sessions are kept strictly in request memory and are never written to disk, database tables, or application logs.

## 2. Role-Based Access Control & Document Isolation
Retrieval indices enforce tenant and role boundaries at query time using metadata pre-filtering before similarity ranking occurs.

- Confidential HR, payroll, and legal documents are isolated in restricted collections requiring explicit `admin` or `compliance` JWT claims.
- Standard engineering and support indices only expose approved internal handbooks, architecture specs, and runbooks.

## 3. Audit Logging & Retention Windows
Every production RAG query records an immutable audit event capturing timestamp, anonymized user hash, retrieved chunk IDs, confidence score, abstention flag, and end-to-end latency.

- Query telemetry logs are retained for **90 days in hot storage** for debugging and drift analysis, then archived to encrypted cold object storage for **365 days** before automated cryptographic deletion.
- Uploaded ephemeral demo documents are purged immediately upon session reset or container restart.
