# M6 Observability Dashboard and Runbook

## What is emitted

- `GET /metrics` exposes process-local Prometheus counters, monotonic
  histograms, queue/worker gauges, and detector circuit state. It is protected
  by the `service-operator` role.
- JSON logs include an HTTP request span, asynchronous `agent_run` span,
  nested `detector_inference` spans, and nested `policy_decision` spans. Spans
  share the request/run correlation ID as their trace ID. Each span logs its
  span ID, parent span ID (when present), outcome, duration, and safe error
  type.
- The service accepts a valid W3C `traceparent` request header and returns a
  child `traceparent` response header. The async agent span links to the
  submitting HTTP span so it can be followed after the submission response.
- Run audit events remain available through the tenant-scoped
  `GET /v1/runs/{run_id}/trace` API.

Logs and IDs are correlation metadata, not request payloads. The formatter
uses an allowlist and omits tenant IDs, bearer tokens, prompts, retrieved
content, and tool arguments. Route labels are normalized (including run IDs)
to keep metric cardinality bounded. The current implementation emits
correlated structured spans to logs; it does not export OTLP or claim
cross-process distributed tracing.

## Prometheus and Grafana setup

Configure Prometheus to scrape the service using a dedicated operator token.
Keep the secret outside the repository and restrict access to the metrics
endpoint:

```yaml
scrape_configs:
  - job_name: agentshield
    scrape_interval: 30s
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/secrets/agentshield-metrics-token
    static_configs:
      - targets: ["agentshield:8000"]
```

The credentials file contains only the token value. Configure its identity
with the `service-operator` role and a dedicated tenant. The API rate limit is
shared per tenant; keep the scrape interval and other operator API calls below
that tenant's configured limit.

In Grafana, add the Prometheus data source and import
[`agentshield-dashboard.json`](./agentshield-dashboard.json). Dashboard panels
show request rate, 5xx ratio, p95 latency, detector error rate, queue depth,
circuit state, and terminal run rates. These are service-process measurements,
not multi-replica aggregates or SLO guarantees.

## Triage

1. **Check process and queue:** query `/health/live` and `/health/ready`.
   Sustained queue depth near capacity means the service is backpressuring
   submissions; do not increase retries to compensate.
2. **Check detector health:** inspect detector error rate, then
   `agentshield_circuit_open` and `agentshield_circuit_half_open`. An open
   circuit intentionally rejects/fails checks closed. Wait for its single
   half-open probe; do not force requests through.
3. **Follow one request:** copy `X-Correlation-ID` from the response, or the
   `correlation_id` in a run response. Search JSON logs for the exact value.
   The `trace_id`, `span_id`, and `parent_span_id` fields link HTTP, agent,
   detector, and policy spans. For persisted runs, also query the run trace
   endpoint using the same tenant identity.
4. **Investigate failed checks:** look for span `outcome=ERROR` and its safe
   `error_type`, `DETECTOR_TIMEOUT`, or `DETECTOR_CIRCUIT_OPEN` audit events.
   Never infer BENIGN from a missing result. A failed/unavailable check must
   stay `FAILED_CLOSED/UNAVAILABLE`; policy must return `BLOCK`.
5. **Protect sensitive data:** do not add prompt, response, retrieved
   document, account, token, or tool-argument values to logs, metric labels,
   dashboard variables, or screenshots. Share correlation IDs only with
   authorized operators.

## Limitations and recovery

- Metrics, queue, rate limiter, and circuit breaker are process-local. A
  restart resets metrics and breaker state; persisted interrupted runs are
  recovered fail-closed. This is not a multi-replica monitoring or queue
  design. A valid incoming `traceparent` trace ID becomes the run correlation
  ID so async spans remain linked to the upstream trace.
- Histograms are cumulative for the process lifetime. Prometheus rates and
  quantiles are meaningful only after enough observations and can reset on
  process restart.
- The JSON span logs are not an OTLP exporter or trace backend. For production,
  add a vetted OpenTelemetry SDK/exporter and centralized access-controlled
  log/trace retention before deploying across processes.
- If detector failures continue after the circuit recovery probe, preserve
  fail-closed behavior, capture correlation IDs and safe error types, and
  restore the detector dependency before resuming normal traffic.
