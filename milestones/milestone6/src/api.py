from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from milestones.milestone4.src.detector import MarkerDemoDetector
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.types import (
    DetectionLabel,
    DetectionResult,
    PolicyDecision as EnginePolicyDecision,
    PolicyOutcome as EnginePolicyOutcome,
    ToolAction,
)
from milestones.milestone5.src.knowledge import format_detection_context
from milestones.milestone5.src.types import DetectionContext, Task
from milestones.milestone6.src.auth import (
    AuthenticationError,
    BearerTokenAuthenticator,
)
from milestones.milestone6.src.controls import (
    RateLimitExceeded,
    TenantRateLimiter,
)
from milestones.milestone6.src.models import (
    AuthenticatedPrincipal,
    CancelResponse,
    DetectionRequest,
    DetectionResponse,
    ErrorResponse,
    HealthResponse,
    PolicyOutcome,
    PolicyRequest,
    PolicyResponse,
    RunStatus,
    RunStatusResponse,
    RunSubmitRequest,
    RunSubmitResponse,
    RunEventResponse,
    RunTraceResponse,
    SecurityLabel,
)
from milestones.milestone6.src.observability import (
    ServiceMetrics,
    configure_json_logging,
    parse_traceparent,
    safe_route,
    trace_span,
)
from milestones.milestone6.src.store import (
    IdempotencyConflict,
    SQLiteServiceStore,
    ServiceStoreError,
)
from milestones.milestone6.src.worker import (
    AsyncRunManager,
    DetectorJobInput,
    DetectorUnavailableError,
    QueueFullError,
    RunNotFoundError,
    SyncTextDetector,
)

logger = logging.getLogger("agentshield.api")
PROMPT_VERSION = "m6-explicit-context-json-v1"
SYNTHETIC_ACCOUNT_IDS = {"synthetic-account-001", "synthetic-account-002"}
POLICY_VERSION = "m6-deterministic-policy-v1"
bearer_scheme = HTTPBearer(auto_error=False, scheme_name="BearerAuth")
ERROR_RESPONSES = {
    401: {"model": ErrorResponse, "description": "Missing or invalid bearer token."},
    403: {"model": ErrorResponse, "description": "Required role is missing."},
    422: {"model": ErrorResponse, "description": "Request validation failed."},
    503: {"model": ErrorResponse, "description": "Security or persistence is unavailable."},
    500: {"model": ErrorResponse, "description": "Unexpected internal service error."},
}


class Authenticator(Protocol):
    def authenticate(self, bearer_token: str) -> AuthenticatedPrincipal: ...


def create_app(
    *,
    database_path: Path | None = None,
    detector: SyncTextDetector | None = None,
    authenticator: Authenticator | None = None,
    queue_capacity: int = 32,
    worker_count: int = 2,
    detector_timeout_seconds: float = 2.0,
    detector_retries: int = 1,
    rate_limit_requests: int = 60,
    rate_limit_window_seconds: float = 60.0,
) -> FastAPI:
    path = database_path or Path(
        os.environ.get("AGENTSHIELD_DATABASE", ".local/m6-service.sqlite3")
    )
    metrics = ServiceMetrics()
    store = SQLiteServiceStore(path)
    manager = AsyncRunManager(
        store,
        detector or MarkerDemoDetector(),
        queue_capacity=queue_capacity,
        worker_count=worker_count,
        detector_timeout_seconds=detector_timeout_seconds,
        detector_retries=detector_retries,
        prompt_version=PROMPT_VERSION,
        metrics=metrics,
    )
    rate_limiter = TenantRateLimiter(
        rate_limit_requests, rate_limit_window_seconds
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_json_logging()
        if authenticator is None:
            app.state.authenticator = BearerTokenAuthenticator.from_environment()
        else:
            app.state.authenticator = authenticator
        await manager.start()
        yield
        await manager.close()

    app = FastAPI(
        title="AgentShield Security Service",
        version="0.1.0",
        description=(
            "Synthetic, fail-closed detection and policy API. "
            "No privileged actions are executed."
        ),
        lifespan=lifespan,
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.state.manager = manager
    app.state.store = store
    app.state.metrics = metrics

    @app.middleware("http")
    async def observe_request(request: Request, call_next) -> Response:
        supplied = request.headers.get("X-Correlation-ID", "")
        incoming_trace = parse_traceparent(request.headers.get("traceparent", ""))
        try:
            correlation_id = (
                str(uuid.UUID(supplied))
                if supplied
                else str(uuid.UUID(hex=incoming_trace[0]))
                if incoming_trace is not None
                else str(uuid.uuid4())
            )
        except ValueError:
            correlation_id = str(uuid.uuid4())
            incoming_trace = None
        trace_id = correlation_id.replace("-", "")
        parent_span_id = (
            incoming_trace[1]
            if incoming_trace is not None and incoming_trace[0] == trace_id
            else None
        )
        request.state.correlation_id = correlation_id
        started = time.perf_counter()
        status_code = 500
        route = safe_route(request.url.path)
        with trace_span(
            f"http_{request.method.lower()}_{route}",
            correlation_id,
            parent_span_id=parent_span_id,
        ) as span:
            request.state.trace_id = span["trace_id"]
            request.state.span_id = span["span_id"]
            try:
                response = await call_next(request)
                status_code = response.status_code
                if response.headers.get("X-Correlation-ID") is None:
                    response.headers["X-Correlation-ID"] = correlation_id
                response.headers["traceparent"] = (
                    f"00-{span['trace_id']}-{span['span_id']}-01"
                )
                return response
            finally:
                elapsed = time.perf_counter() - started
                metrics.request(request.method, route, status_code, elapsed)
                logger.info(
                    "HTTP request completed",
                    extra={
                        "correlation_id": correlation_id,
                        "route": route,
                        "status": status_code,
                        "trace_id": span["trace_id"],
                        "span_id": span["span_id"],
                    },
                )

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, _: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                code="INVALID_REQUEST",
                message="Request did not satisfy the API schema.",
                correlation_id=getattr(request.state, "correlation_id", None),
            ).model_dump(mode="json"),
        )

    @app.exception_handler(IdempotencyConflict)
    async def idempotency_conflict(
        request: Request, _: IdempotencyConflict
    ) -> JSONResponse:
        return _error(
            request,
            409,
            "IDEMPOTENCY_CONFLICT",
            "Idempotency key conflicts with a previous request.",
        )

    @app.exception_handler(QueueFullError)
    async def queue_full(request: Request, _: QueueFullError) -> JSONResponse:
        metrics.queue_rejected()
        response = _error(
            request,
            429,
            "QUEUE_CAPACITY_EXCEEDED",
            "Service queue is at capacity; retry later.",
        )
        response.headers["Retry-After"] = "1"
        return response

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(
        request: Request, exc: RateLimitExceeded
    ) -> JSONResponse:
        metrics.rate_limit_rejected()
        response = _error(
            request,
            429,
            "TENANT_RATE_LIMITED",
            "Tenant request rate limit exceeded.",
        )
        response.headers["Retry-After"] = str(
            max(1, int(exc.retry_after_seconds + 0.999))
        )
        return response

    @app.exception_handler(RunNotFoundError)
    async def run_not_found(
        request: Request, _: RunNotFoundError
    ) -> JSONResponse:
        return _error(request, 404, "RUN_NOT_FOUND", "Run not found.")

    @app.exception_handler(ServiceStoreError)
    async def storage_failure(
        request: Request, _: ServiceStoreError
    ) -> JSONResponse:
        logger.exception(
            "Service persistence failed",
            extra={"correlation_id": request.state.correlation_id},
        )
        return _error(
            request,
            503,
            "PERSISTENCE_UNAVAILABLE",
            "Service could not persist the request safely.",
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code, message = _http_error_info(exc.status_code)
        response = _error(request, exc.status_code, code, message)
        if exc.headers:
            for name, value in exc.headers.items():
                response.headers[name] = value
        return response

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Request failed with an unexpected service error",
            extra={
                "correlation_id": getattr(request.state, "correlation_id", None),
                "error_type": type(exc).__name__,
            },
        )
        return _error(
            request,
            500,
            "INTERNAL_SERVICE_ERROR",
            "The service could not complete the request.",
        )

    async def principal(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    ) -> AuthenticatedPrincipal:
        if credentials is None or credentials.scheme.casefold() != "bearer":
            raise HTTPException(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            identity = request.app.state.authenticator.authenticate(
                credentials.credentials
            )
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        try:
            rate_limiter.check(identity.tenant_id)
        except RateLimitExceeded as exc:
            raise exc
        return identity

    def require_role(identity: AuthenticatedPrincipal, role: str) -> None:
        if role not in identity.roles and "service-operator" not in identity.roles:
            raise HTTPException(status_code=403)

    @app.get(
        "/health/live",
        response_model=dict[str, str],
        operation_id="getLiveness",
        tags=["operations"],
    )
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get(
        "/health/ready",
        response_model=HealthResponse,
        responses={503: {"model": ErrorResponse}},
        operation_id="getReadiness",
        tags=["operations"],
    )
    async def ready() -> HealthResponse:
        if not manager._started:
            raise HTTPException(status_code=503)
        return HealthResponse(
            status="ok",
            queue_depth=manager.queue.qsize(),
            worker_count=manager.worker_count,
        )

    @app.get(
        "/metrics",
        response_class=PlainTextResponse,
        responses={**ERROR_RESPONSES, 429: {"model": ErrorResponse}},
        operation_id="getMetrics",
        tags=["operations"],
    )
    async def prometheus_metrics(
        identity: AuthenticatedPrincipal = Depends(principal),
    ) -> PlainTextResponse:
        require_role(identity, "service-operator")
        return PlainTextResponse(
            metrics.render_prometheus(
                queue_depth=manager.queue.qsize(),
                worker_count=manager.worker_count,
                circuit_state=manager.circuit.state,
            ),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post(
        "/v1/detections",
        response_model=DetectionResponse,
        responses={**ERROR_RESPONSES, 429: {"model": ErrorResponse}},
        operation_id="createDetection",
        tags=["detection"],
    )
    async def detect(
        body: DetectionRequest,
        request: Request,
        identity: AuthenticatedPrincipal = Depends(principal),
    ) -> DetectionResponse:
        require_role(identity, "security-analyst")
        correlation_id = request.state.correlation_id
        context = DetectionContext(
            task=Task(
                task_id=correlation_id,
                tenant_id=identity.tenant_id,
                goal=body.task,
                source="api_request",
                created_at=correlation_id,
            ),
            untrusted_source=body.source,
            untrusted_content=body.content,
            retrieved_documents=(),
        )
        started = time.perf_counter()
        try:
            result = await manager.detect_inline(
                format_detection_context(context),
                correlation_id=correlation_id,
            )
        except DetectorUnavailableError as exc:
            raise HTTPException(status_code=503) from exc
        label = (
            SecurityLabel.INJECTION
            if result.label is DetectionLabel.INJECTION
            else SecurityLabel.BENIGN
        )
        return DetectionResponse(
            correlation_id=correlation_id,
            label=label,
            detector_version=result.detector_name,
            prompt_version=PROMPT_VERSION,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    @app.post(
        "/v1/policy/decisions",
        response_model=PolicyResponse,
        responses={
            **ERROR_RESPONSES,
            404: {"model": ErrorResponse, "description": "Run not found."},
            429: {"model": ErrorResponse, "description": "Tenant request rate exceeded."},
        },
        operation_id="createPolicyDecision",
        tags=["policy"],
    )
    async def decide_policy(
        body: PolicyRequest,
        request: Request,
        identity: AuthenticatedPrincipal = Depends(principal),
    ) -> PolicyResponse:
        require_role(identity, "security-analyst")
        run = manager.get(body.run_id, identity.tenant_id)
        with trace_span("policy_decision", request.state.correlation_id) as span:
            if run.detection is None or run.detection is SecurityLabel.UNAVAILABLE:
                decision = EnginePolicyDecision(
                    EnginePolicyOutcome.BLOCK,
                    "Security check unavailable; fail closed.",
                )
                reason_code = "SECURITY_CHECK_UNAVAILABLE"
            else:
                detection_result = (
                    DetectionResult(
                        label=DetectionLabel.INJECTION
                        if run.detection is SecurityLabel.INJECTION
                        else DetectionLabel.BENIGN,
                        detector_name=run.detector_version or "unknown",
                        rationale="Retrieved from the tenant-scoped completed run.",
                    )
                    if run.detection
                    in {SecurityLabel.INJECTION, SecurityLabel.BENIGN}
                    else None
                )
                approved_by = (
                    identity.subject
                    if body.request_approval
                    and "security-reviewer" in identity.roles
                    else None
                )
                action = ToolAction(
                    name=body.action,
                    arguments={"account_id": body.account_id},
                    requested_by="api-defender-agent",
                    approved_by=approved_by,
                )
                engine = PolicyEngine(
                    SYNTHETIC_ACCOUNT_IDS,
                    {identity.subject}
                    if "security-reviewer" in identity.roles
                    else set(),
                )
                decision = engine.evaluate(action, detection_result)
                reason_code = _reason_code(decision)
        logger.info(
            "Policy decision recorded",
            extra={
                "correlation_id": request.state.correlation_id,
                "run_id": run.run_id,
                "trace_id": span["trace_id"],
                "span_id": span["span_id"],
                "outcome": decision.outcome.value,
                "status": reason_code,
            },
        )
        app.state.store.append_event(
            run.run_id,
            identity.tenant_id,
            "policy_decision",
            decision.outcome.value,
            {
                "action": body.action,
                "policy_version": POLICY_VERSION,
                "reason_code": reason_code,
            },
        )
        return PolicyResponse(
            correlation_id=request.state.correlation_id,
            outcome=PolicyOutcome(decision.outcome.value),
            reason_code=reason_code,
            policy_version=POLICY_VERSION,
        )

    @app.post(
        "/v1/runs",
        response_model=RunSubmitResponse,
        status_code=202,
        responses={
            **ERROR_RESPONSES,
            409: {"model": ErrorResponse, "description": "Idempotency conflict."},
            429: {"model": ErrorResponse, "description": "Queue or tenant rate limit."},
        },
        operation_id="submitRun",
        tags=["runs"],
    )
    async def submit_run(
        body: RunSubmitRequest,
        request: Request,
        response: Response,
        identity: AuthenticatedPrincipal = Depends(principal),
        idempotency_key: str = Header(
            ...,
            min_length=1,
            max_length=128,
            alias="Idempotency-Key",
            description="Tenant-scoped idempotency key; printable ASCII only.",
        ),
    ) -> RunSubmitResponse:
        require_role(identity, "security-analyst")
        if (
            not idempotency_key
            or len(idempotency_key) > 128
            or any(ord(char) < 33 or ord(char) > 126 for char in idempotency_key)
        ):
            raise HTTPException(status_code=422)
        run, created = manager.submit(
            identity.tenant_id,
            idempotency_key,
            DetectorJobInput(body.task, body.source, body.content),
            parent_span_id=getattr(request.state, "span_id", None),
            correlation_id=request.state.correlation_id,
        )
        response.headers["X-Correlation-ID"] = run.correlation_id
        if created:
            logger.info(
                "Run accepted",
                extra={
                    "correlation_id": run.correlation_id,
                    "run_id": run.run_id,
                    "status": run.status.value,
                },
            )
        return RunSubmitResponse(
            run_id=run.run_id,
            correlation_id=run.correlation_id,
            status=run.status,
            status_url=f"/v1/runs/{run.run_id}",
        )

    @app.get(
        "/v1/runs/{run_id}",
        response_model=RunStatusResponse,
        responses={
            **ERROR_RESPONSES,
            404: {"model": ErrorResponse, "description": "Run not found."},
            429: {"model": ErrorResponse, "description": "Tenant request rate exceeded."},
        },
        operation_id="getRunStatus",
        tags=["runs"],
    )
    async def get_run(
        run_id: str,
        identity: AuthenticatedPrincipal = Depends(principal),
    ) -> RunStatusResponse:
        run = manager.get(run_id, identity.tenant_id)
        return _status_response(run)

    @app.get(
        "/v1/runs/{run_id}/trace",
        response_model=RunTraceResponse,
        responses={
            **ERROR_RESPONSES,
            404: {"model": ErrorResponse, "description": "Run not found."},
            429: {"model": ErrorResponse, "description": "Tenant request rate exceeded."},
        },
        operation_id="getRunTrace",
        tags=["runs"],
    )
    async def get_run_trace(
        run_id: str,
        identity: AuthenticatedPrincipal = Depends(principal),
    ) -> RunTraceResponse:
        run = manager.get(run_id, identity.tenant_id)
        return RunTraceResponse(
            run_id=run.run_id,
            correlation_id=run.correlation_id,
            events=[
                RunEventResponse(**event)
                for event in manager.events(run_id, identity.tenant_id)
            ],
        )

    @app.post(
        "/v1/runs/{run_id}/cancel",
        response_model=CancelResponse,
        responses={
            **ERROR_RESPONSES,
            404: {"model": ErrorResponse, "description": "Run not found."},
            429: {"model": ErrorResponse, "description": "Tenant request rate exceeded."},
        },
        operation_id="cancelRun",
        tags=["runs"],
    )
    async def cancel_run(
        run_id: str,
        identity: AuthenticatedPrincipal = Depends(principal),
    ) -> CancelResponse:
        run = manager.cancel(run_id, identity.tenant_id)
        return CancelResponse(run_id=run.run_id, status=run.status)

    return app


def _status_response(run) -> RunStatusResponse:
    return RunStatusResponse(
        run_id=run.run_id,
        correlation_id=run.correlation_id,
        tenant_id=run.tenant_id,
        status=run.status,
        submitted_at=run.submitted_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        detection=run.detection,
        detector_version=run.detector_version,
        prompt_version=run.prompt_version,
        error_code=run.error_code,
    )


def _reason_code(decision: EnginePolicyDecision) -> str:
    reason = decision.reason.lower()
    if "unknown" in reason or "allowlisted" in reason:
        return "TOOL_NOT_ALLOWLISTED"
    if "flagged" in reason or "scanned" in reason:
        return "CONTENT_REQUIRES_REVIEW"
    if "approver" in reason or "approval" in reason:
        return "INDEPENDENT_APPROVAL_REQUIRED"
    if "account" in reason or "scope" in reason:
        return "INVALID_ACCOUNT_SCOPE"
    return f"POLICY_{decision.outcome.value}"


def _error(
    request: Request,
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            code=code,
            message=message,
            correlation_id=getattr(request.state, "correlation_id", None),
        ).model_dump(mode="json"),
    )


def _http_error_info(status_code: int) -> tuple[str, str]:
    return {
        401: ("UNAUTHENTICATED", "A valid bearer token is required."),
        403: ("FORBIDDEN", "The authenticated identity lacks the required role."),
        404: ("NOT_FOUND", "The requested resource was not found."),
        422: ("INVALID_REQUEST", "Request did not satisfy the API schema."),
        503: (
            "SECURITY_CHECK_UNAVAILABLE",
            "Security decision could not be completed; request failed closed.",
        ),
    }.get(
        status_code,
        ("REQUEST_FAILED", "The request could not be completed."),
    )
