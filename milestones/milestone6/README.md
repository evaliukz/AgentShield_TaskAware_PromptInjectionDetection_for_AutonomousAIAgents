# M6 — Async processing, backpressure, and resilience

[入门中文笔记：Milestone 6 大白话学习笔记](./Milestone6_大白话学习笔记.md)。

The local service uses a bounded `asyncio.Queue` and a fixed number of worker
tasks. `queue_capacity` is the maximum number of waiting jobs; up to
`worker_count` additional jobs may be executing. Therefore the in-process
maximum accepted outstanding work is `queue_capacity + worker_count`.
`POST /v1/runs` returns `202` for accepted work and `429
QUEUE_CAPACITY_EXCEEDED` with `Retry-After` when the pending queue is full.
Queue capacity is checked before a new idempotent run is created; a replay of
an existing idempotency key returns its original run.

The run submission route does not wait for inference. Worker tasks submit the
synchronous detector to a bounded `ThreadPoolExecutor`; an asyncio semaphore
also limits detector calls, including synchronous `/v1/detections`, to the
configured worker count. The process-local tenant sliding-window limiter
returns `429 TENANT_RATE_LIMITED` and `Retry-After`. It uses authenticated
server-side tenant identity, not a client-provided tenant field.

## Cancellation and retry behavior

- Queued work can be cancelled before it reaches the detector.
- Running cancellation is cooperative. A synchronous inference call cannot
  be preempted safely, so the result becomes `CANCELLED` after the call returns;
  no later action is performed.
- Detector exceptions receive the configured bounded retry count with
  backoff. A detector timeout is **not retried** because the underlying sync
  function may still be consuming a worker thread and capacity; retrying could
  amplify overload. All failures to complete a trustworthy security check end
  in `FAILED_CLOSED`, never `BENIGN`.
- On process restart, persisted queued/running runs are marked
  `FAILED_CLOSED/WORKER_INTERRUPTED`; this local queue is not a distributed
  durable broker and does not replay work automatically.
- Shutdown cancels pending queued jobs and marks in-flight jobs fail-closed.

## Resilience controls and safe degradation

The detector circuit breaker opens after three consecutive failures and holds
for 15 seconds by default. It then enters `HALF_OPEN` and permits only one
recovery probe at a time; concurrent requests fail fast until that probe
succeeds or reopens the circuit. Results from requests started before a state
transition cannot incorrectly close a newer open circuit.

There is deliberately no "allow on error" detector fallback. Inline detection
returns a sanitized `503 SECURITY_CHECK_UNAVAILABLE`; asynchronous runs finish
as `FAILED_CLOSED` with `UNAVAILABLE`; policy decisions for unavailable
detections return `BLOCK`. This keeps detector outage, timeout, malformed
output, exhausted retries, and interrupted work from being interpreted as
`BENIGN` or authorizing an action. Already queued work is drained through the
same fail-closed path while the breaker is open.

## Observability

The service writes allowlisted JSON request/span logs and exposes
process-local Prometheus metrics on the authenticated `/metrics` endpoint.
HTTP request spans, async agent-run spans, nested detector-inference spans, and
policy-decision spans share the correlation ID as the trace ID; span records
include parent links, duration, outcome, and safe error type. Dynamic run IDs
are normalized out of route labels. Log formatting omits tenant IDs, request
payloads, prompts, retrieved content, bearer tokens, and tool arguments.
Valid W3C `traceparent` headers propagate upstream trace identity and the
asynchronous agent span links to its submitting HTTP span. Policy only
authorizes or blocks synthetic actions; this service executes no tools, so it
emits no external tool-execution span.

Import the Grafana dashboard and follow the Prometheus setup and triage
instructions in [the M6 observability runbook](./observability/RUNBOOK.md).
The dashboard covers HTTP rate/5xx/p95, detector errors, queue pressure,
circuit state, and run outcomes. These structured log spans are correlated
within this service process; they are not an OTLP exporter or a production
distributed tracing backend.

## Run locally

Install the service/test extras and create a development-only token mapping:

```bash
python -m pip install -e ".[service,dev]"
export AGENTSHIELD_API_TOKENS='{"replace-with-a-long-random-token":{"tenant_id":"demo","subject":"analyst","roles":["security-analyst"]}}'
uvicorn milestones.milestone6.src.api:create_app --factory --host 127.0.0.1 --port 8000
```

In another terminal, with the same development token:

```bash
export AGENTSHIELD_LOAD_TEST_TOKEN='replace-with-a-long-random-token'
python -m milestones.milestone6.scripts.load_test \
  --requests 30 \
  --concurrency 4
```

The load test submits only fixed synthetic tasks/events and reports acceptance,
terminal outcomes, queue/rate-limit rejections, submission p50/p95 latency,
and approximate accepted throughput. It is a runnable smoke/load harness, not
a production capacity claim. Its aggregate request and poll volume must fit
the service's configured tenant rate limit; `429` responses are reported, not
silently treated as successful runs.

## Validate

```bash
pytest milestones/milestone6/tests/test_service.py -q
```

Tests verify queue capacity, fixed worker concurrency, tenant rate limits,
transient retry bounds, queued and running cancellation, idempotent submission,
single-probe circuit recovery, stale-result handling, and fail-closed recovery.
The in-memory queue, rate limiter, circuit breaker, and worker pool are
process-local. Do not run multiple service processes against the same SQLite
file as a production queue.
