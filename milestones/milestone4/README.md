# Milestone 4 — Agent Runtime & Security Workflow

入门中文笔记：[Milestone 4 大白话学习笔记](./Milestone4_大白话学习笔记.md)。

## Status

The first local vertical slice is implemented. It runs a **scripted**, synthetic
identity-security investigation through a simulated tool, a detector boundary,
and a separate deterministic policy engine. It does not call an LLM, identity
provider, cloud service, or external tool.

The demo detector only recognizes the literal `[SIMULATED INJECTION]` marker.
It exists to exercise workflow handling; it is not a replacement for the
trained M3 detector and makes no accuracy or robustness claim.

## Safety boundaries

- All account identifiers and tool state are synthetic and in memory.
- Unknown tools and malformed account scopes are blocked.
- Flagged content is routed to review and is never executed as an action.
- A benign detector result is not authorization for a sensitive action.
- Disabling even a synthetic account requires an allowlisted, separate reviewer.
- No live credentials, cloud subscription, or Azure resources are used.

## Run

From the repository root:

```bash
python -m milestones.milestone4.scripts.run_demo
```

Run the focused tests:

```bash
pytest milestones/milestone4/tests
```

The JSON output includes workflow status, detector/policy decisions, and
structured audit events. Raw tool-output text is intentionally omitted from
the audit trail.

## Code map

```text
milestones/milestone4/
├── scripts/run_demo.py       # Scripted benign and flagged scenarios
├── src/detector.py           # Exact-marker workflow fixture
├── src/policy.py             # Allowlist, scope, and approval checks
├── src/runtime.py            # Workflow orchestration and audit events
├── src/sandbox.py            # In-memory simulated identity tool
├── src/types.py              # Typed workflow contracts
└── tests/test_runtime.py     # Policy and end-to-end invariants
```

## Next steps

1. Replace or adapt the marker fixture behind `TextDetector` to load the frozen
   M3 adapter, without changing M1–M3 artifacts.
2. Expand workflow state handling with timeout, cancellation, retry, and
   idempotency behavior.
3. Add failure-injection and approval-bypass integration tests.
4. Add constrained Red/Green agents only after the deterministic policy and
   simulator boundaries are established.

Azure is not required for these local steps. A subscription would only be
needed if a later deployment explicitly provisions Azure-hosted resources.
