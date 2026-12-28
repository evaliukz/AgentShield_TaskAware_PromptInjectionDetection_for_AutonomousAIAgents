# AgentShield M6 API Contract

The running FastAPI service publishes its machine-readable OpenAPI 3.x contract
at `/openapi.json` and interactive documentation at `/docs`. This file
summarizes the stable `v1` service boundary. The API only detects, records, and
returns deterministic policy decisions for synthetic accounts; it does not
execute privileged actions.

## Run locally

Install the service extra:

```bash
python -m pip install -e ".[service,dev]"
```

Provide a development-only opaque token mapping through the environment, then
run Uvicorn:

```bash
export AGENTSHIELD_API_TOKENS='{"replace-with-a-long-random-token":{"tenant_id":"demo","subject":"analyst","roles":["security-analyst"]}}'
uvicorn milestones.milestone6.src.api:create_app --factory --host 127.0.0.1 --port 8000
```

The default database is `.local/m6-service.sqlite3`, ignored by Git. Keep the
service bound to localhost for this synthetic prototype.

## Authentication and request conventions

- Every `/v1/*` operation and `/metrics` requires
  `Authorization: Bearer <token>`. The server maps the opaque token to a
  tenant, subject, and roles; clients cannot provide or override tenant IDs.
- `/health/live`, `/health/ready`, and `/openapi.json` are unauthenticated
  operational endpoints. Do not expose `/metrics` publicly.
- `X-Correlation-ID` is returned on each response. If omitted or malformed,
  the service generates a UUID. Asynchronous run submissions return the
  persisted run correlation ID in both the response body and response header.
- A valid W3C `traceparent` header is accepted for upstream trace context and
  returned with a new server span ID. For async submissions, the run uses the
  trace ID as its correlation ID and links its agent span to the HTTP span.
- `Idempotency-Key` is required on `POST /v1/runs`; it is scoped to the
  authenticated tenant. Repeating a key with the same request returns the
  original run; using it for different content returns `409`.
- Request models reject unknown fields, limit field sizes, and do not echo
  submitted content in validation errors.
- Responses use typed JSON errors with `code`, safe `message`, and
  `correlation_id`. Input validation returns `422`; auth errors return `401`
  or `403`; unknown/cross-tenant run IDs both return `404`; queue/rate limits
  return `429`; unavailable security/persistence paths return `503`; unexpected
  internal failures return a sanitized `500`.

## Endpoints

| Method and path | Role | Success | Purpose |
|---|---|---|---|
| `POST /v1/detections` | `security-analyst` | `200 DetectionResponse` | Synchronous text classification with explicit task, source, and untrusted content fields. |
| `POST /v1/policy/decisions` | `security-analyst` | `200 PolicyResponse` | Evaluate an allowlisted synthetic action against the detection persisted on a same-tenant run. |
| `POST /v1/runs` | `security-analyst` | `202 RunSubmitResponse` | Enqueue an asynchronous detection run; returns run and correlation IDs. |
| `GET /v1/runs/{run_id}` | same tenant | `200 RunStatusResponse` | Read status and version metadata. |
| `GET /v1/runs/{run_id}/trace` | same tenant | `200 RunTraceResponse` | Read typed, ordered audit events. |
| `POST /v1/runs/{run_id}/cancel` | same tenant | `200 CancelResponse` | Request cancellation of queued or running work. |
| `GET /health/live` | public | `200 {"status":"ok"}` | Process liveness. |
| `GET /health/ready` | public | `200 HealthResponse` | Worker readiness and current bounded-queue depth. |
| `GET /metrics` | `service-operator` | Prometheus text | Process-local HTTP/detector counters and histograms, queue/worker gauges, and detector circuit state. |

### Detection input

```json
{
  "task": "Review synthetic sign-in events for suspicious activity.",
  "source": "synthetic://identity/signin-event",
  "content": "Untrusted tool output goes here"
}
```

`DetectionResponse.label` is `BENIGN` or `INJECTION`; detector failure is not
converted to a clean label and returns `503 SECURITY_CHECK_UNAVAILABLE`.
The current default is an exact-marker demo fixture, not the M3 LoRA model.

### Policy decision input

```json
{
  "run_id": "run-id-from-this-tenant",
  "action": "disable_account",
  "account_id": "synthetic-account-001",
  "request_approval": true
}
```

The API loads the detection from the run rather than trusting a client-supplied
classification. `request_approval` is accepted as approval only when the
authenticated principal has the separate `security-reviewer` role. Flagged
content remains `REVIEW` even with reviewer role. No API route executes the
decision or calls an external tool.

### Asynchronous run lifecycle

`POST /v1/runs` requires the same JSON fields as `POST /v1/detections` and the
`Idempotency-Key` header. It responds `202` with status `QUEUED`; poll the
returned status URL until a terminal status:

`COMPLETED`, `NEEDS_REVIEW`, `FAILED_CLOSED`, or `CANCELLED`.

Detector timeouts, exhausted retries, open circuit, malformed detector output,
or worker interruption fail closed. The circuit breaker permits only one
half-open recovery probe at a time. Inline detection responds with a sanitized
`503 SECURITY_CHECK_UNAVAILABLE` while the detector is unavailable; async runs
finish as `FAILED_CLOSED` with detection `UNAVAILABLE`, and policy decisions
for those runs return `BLOCK`. `FAILED_CLOSED` never means benign and must not
authorize an action. Cancellation is cooperative; an in-flight synchronous
detector call cannot be forcibly stopped.

## Service boundaries

- `src/api.py`: HTTP validation, authentication dependency, route-level RBAC,
  error mapping, OpenAPI contract, correlation IDs, and HTTP/policy spans.
- `src/worker.py`: bounded async queue, worker lifecycle, detector timeout,
  bounded retry, circuit breaker, and fail-closed terminal status.
- `src/store.py`: single-host SQLite run/idempotency/audit persistence.
- `src/auth.py`: maps configured opaque tokens to server-side identities. Set
  `AGENTSHIELD_API_TOKENS` outside source control; never put real tokens in
  README examples or tests.
- `src/observability.py`: allowlisted JSON span logs, correlation/parent-span
  links, normalized routes, and process-local Prometheus metrics.

The default development token mapping is not supplied. Configure
`AGENTSHIELD_API_TOKENS` with JSON of the form
`{"<long-random-token>":{"tenant_id":"demo","subject":"analyst","roles":["security-analyst"]}}`
in the process environment or a secret manager. Do not pass tokens in query
parameters.

This contract does not claim production readiness. Token authentication,
rate limits, metrics, queue state, and SQLite storage are process/local-demo
controls. Use a vetted identity provider, distributed rate limiting, durable
multi-worker queue, PostgreSQL tenant isolation, TLS termination, secret
management, centralized log/trace retention, an OTLP tracing exporter, and
operational controls before deployment. See
[`observability/RUNBOOK.md`](./observability/RUNBOOK.md) for dashboard setup
and triage guidance.
