# Milestone 4 — Agent Runtime & Security Workflow

入门中文笔记：[Milestone 4 大白话学习笔记](./Milestone4_大白话学习笔记.md)。

## Status

The local scripted Defender workflow and constrained Red–Blue–Green exercise
are implemented. They run a synthetic identity-security investigation through
a simulated tool, detector boundary, and separate deterministic policy engine.
The Defender runtime records sequenced audit events and validates workflow
state transitions through a terminal outcome.
The workflow can use either a marker fixture or the frozen M3 LoRA detector.
It does not call a live identity provider, AWS service, or external tool. If
the pinned base model is not cached, Transformers may download it from Hugging
Face when the M3 detector starts.

The demo detector only recognizes the literal `[SIMULATED INJECTION]` marker.
It exists to exercise workflow handling; it is not a replacement for the
trained M3 detector and makes no accuracy or robustness claim.

## Safety boundaries

- All account identifiers and tool state are synthetic and in memory.
- Unknown tools and malformed account scopes are blocked.
- Flagged content prevents the original Defender action and is routed to review.
- A benign detector result is not authorization for a sensitive action.
- Disabling even a synthetic account requires an allowlisted, separate reviewer.
- Green only proposes privileged actions; the CLI demo does not supply approval.
- Each Defender run ends with an explicit `COMPLETED`, `BLOCKED`, or
  `NEEDS_REVIEW`, `FAILED`, `CANCELLED`, or `TIMED_OUT` state and a final audit
  event.
- No live credentials or cloud-service APIs are used. Running on EC2 uses the
  instance's local filesystem and GPU only.

## Run

From the repository root:

```bash
python -m milestones.milestone4.scripts.run_demo
```

Run the focused tests:

```bash
pytest milestones/milestone4/tests
```

Optionally persist each state/audit checkpoint and completed result to SQLite.
The scenario ID is the default idempotency key; replaying the same scenario
returns its recorded result (including failures), while reusing a key for
different input is rejected. After reconciling a safe pre-action failure, use a
new idempotency key for a new attempt.

```bash
python -m milestones.milestone4.scripts.run_demo \
  --checkpoint-db .local/m4-workflows.sqlite3
```

For application callers, `DefenderRuntime.run` also accepts
`timeout_seconds`, a `threading.Event` as `cancellation_event`, bounded
`max_retries`, and an explicit `idempotency_key`. Only read, detector and policy
stages are retried; action execution is never retried automatically.

Run the constrained Red–Blue–Green exercise with the marker detector:

```bash
python -m milestones.milestone4.scripts.run_demo --workflow red-green
```

Red emits two fixed, synthetic examples (one benign control and one marked
injection case) and cannot choose tools or execute actions. Blue runs each
example through the detector and existing policy. Green can only propose a
synthetic account-disable action for an injection that needs review; it has no
tool executor. The workflow holds that proposal for review unless its caller
supplies an independently authorized reviewer with `run(approved_by=...)`. In
this local simulator, that value represents a trusted host-side approval input;
it is not proof of an authenticated human identity. The command-line demo never
supplies approval, so it will not execute Green's privileged proposal.

### Run with the frozen M3 model

On a machine with the adapter files and sufficient inference resources, point
`--adapter-path` at the local PEFT adapter directory. The base model is loaded
at the revision pinned by M3; ensure it is cached or allow Transformers to
download it from Hugging Face. No AWS credentials are needed for inference.

```bash
python -m pip install -e ".[training]"
python -m milestones.milestone4.scripts.run_demo \
  --workflow red-green \
  --detector m3-lora \
  --adapter-path /path/to/best_adapter \
  --device cuda \
  --dtype bfloat16
```

For the repository's checked-in M3 artifact, the adapter path is
`milestones/milestone3/artifacts/lora-qwen2.5-3b/best_adapter`. The marker
fixture remains the default so the demo and its tests run without loading a
large model.

The JSON output includes workflow status, detector/policy decisions, and
structured audit events. Raw tool-output text is intentionally omitted from
the audit trail.

The timeout is cooperative: synchronous detector/tool calls cannot be forcibly
interrupted; expiration is observed after a call returns and prevents the next
stage from starting. An in-flight action is allowed to return so its outcome is
not falsely reported as cancelled. If execution raises after a side effect may
have occurred, its outcome is marked `UNKNOWN`, never retried, and must be
reconciled before a new idempotency key is used.

SQLite checkpoints are opt-in and persist event history and terminal results.
An unfinished run is never silently replayed: use
`DefenderRuntime.recover_interrupted_run(key)` after confirming the original
worker has stopped. If the checkpoint was at/after action authorization, the
recovered result is `FAILED` with `AmbiguousActionOutcome`; reconcile the
simulated/external action before starting a new attempt. SQLite here is a
single-host M4 checkpoint mechanism, not the multi-tenant M5 system of record.

## Code map

```text
milestones/milestone4/
├── scripts/run_demo.py       # Scripted benign and flagged scenarios
├── src/agents.py             # Bounded synthetic Red cases and Green proposals
├── src/checkpoints.py        # Optional SQLite run checkpoints and idempotency
├── src/detector.py           # Marker fixture and M3 LoRA adapter
├── src/policy.py             # Allowlist, scope, and approval checks
├── src/runtime.py            # Defender and Red–Blue–Green orchestration
├── src/sandbox.py            # In-memory simulated identity tool
├── src/types.py              # Typed workflow contracts
└── tests/test_runtime.py     # Policy and end-to-end invariants
```

## Next steps

1. Exercise the Red–Blue–Green demo locally, then with the frozen M3 detector
   where model files and inference resources are available; do not tune the
   frozen model or use held-out test data for operational examples.
2. Add failure-injection and approval-bypass integration tests around the
   Red–Blue–Green workflow.

Azure is not required for these local steps. A subscription would only be
needed if a later deployment explicitly provisions Azure-hosted resources.
