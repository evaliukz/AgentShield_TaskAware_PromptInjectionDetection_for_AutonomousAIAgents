from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

from milestones.milestone4.src.detector import MarkerDemoDetector
from milestones.milestone4.src.types import DetectionLabel, DetectionResult
from milestones.milestone5.src.knowledge import format_detection_context
from milestones.milestone5.src.types import DetectionContext, Task
from milestones.milestone6.src.controls import CircuitBreaker
from milestones.milestone6.src.models import RunStatus, SecurityLabel
from milestones.milestone6.src.observability import ServiceMetrics, trace_span
from milestones.milestone6.src.store import SQLiteServiceStore, StoredRun

logger = logging.getLogger("agentshield.service")


class SyncTextDetector(Protocol):
    name: str

    def predict(self, text: str) -> DetectionResult: ...


class QueueFullError(RuntimeError):
    pass


class RunNotFoundError(LookupError):
    pass


class DetectorTimeout(TimeoutError):
    pass


class DetectorUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class DetectorJobInput:
    task: str
    source: str
    content: str


@dataclass
class _Job:
    run: StoredRun
    payload: DetectorJobInput
    parent_span_id: str | None = None
    cancellation: asyncio.Event = field(default_factory=asyncio.Event)


class AsyncRunManager:
    """Bounded async queue around a synchronous detector and durable run store."""

    def __init__(
        self,
        store: SQLiteServiceStore,
        detector: SyncTextDetector | None = None,
        *,
        queue_capacity: int = 32,
        worker_count: int = 2,
        detector_timeout_seconds: float = 2.0,
        detector_retries: int = 1,
        prompt_version: str = "m6-explicit-context-json-v1",
        metrics: ServiceMetrics | None = None,
    ) -> None:
        if queue_capacity < 1 or worker_count < 1:
            raise ValueError("Queue capacity and worker count must be positive.")
        if (
            isinstance(detector_timeout_seconds, bool)
            or not math.isfinite(detector_timeout_seconds)
            or detector_timeout_seconds <= 0
            or isinstance(detector_retries, bool)
            or detector_retries < 0
        ):
            raise ValueError("Detector timeout must be positive and retries non-negative.")
        self.store = store
        self.detector = detector or MarkerDemoDetector()
        self.queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=queue_capacity)
        self.worker_count = worker_count
        self.detector_timeout_seconds = detector_timeout_seconds
        self.detector_retries = detector_retries
        self.prompt_version = prompt_version
        self.metrics = metrics or ServiceMetrics()
        self.circuit = CircuitBreaker()
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._jobs: dict[str, _Job] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="agentshield-detector",
        )
        self._detector_slots: asyncio.Semaphore | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        self._detector_slots = asyncio.Semaphore(self.worker_count)
        recovered = self.store.recover_interrupted()
        if recovered:
            logger.warning(
                "Recovered interrupted runs fail-closed",
                extra={"status": RunStatus.FAILED_CLOSED.value},
            )
        self._worker_tasks = [
            asyncio.create_task(self._worker(index), name=f"agentshield-worker-{index}")
            for index in range(self.worker_count)
        ]
        self._started = True

    async def detect_inline(
        self,
        text: str,
        *,
        correlation_id: str | None = None,
    ) -> DetectionResult:
        assert self._loop is not None
        assert self._detector_slots is not None
        for attempt in range(self.detector_retries + 1):
            await self._detector_slots.acquire()
            permit = self.circuit.try_acquire()
            if permit is None:
                self._detector_slots.release()
                raise DetectorUnavailableError("Detector circuit is open.")
            try:
                future = self._loop.run_in_executor(
                    self._executor,
                    self.detector.predict,
                    text,
                )
            except RuntimeError as exc:
                self._detector_slots.release()
                self.circuit.record_failure(permit)
                self.metrics.detector_call("start_error", 0.0)
                raise DetectorUnavailableError(
                    "Detector could not be started."
                ) from exc
            self._attach_slot_release(future)
            started = time.perf_counter()
            try:
                result = await self._await_detector(
                    future,
                    correlation_id,
                )
                if not isinstance(result, DetectionResult):
                    raise TypeError("Detector returned an invalid result.")
                self.circuit.record_success(permit)
                self.metrics.detector_call("success", time.perf_counter() - started)
                return result
            except asyncio.TimeoutError as exc:
                self.circuit.record_failure(permit)
                self.metrics.detector_call("timeout", time.perf_counter() - started)
                raise DetectorUnavailableError("Detector timed out.") from exc
            except Exception as exc:
                self.circuit.record_failure(permit)
                self.metrics.detector_call("error", time.perf_counter() - started)
                if attempt >= self.detector_retries or self.circuit.state == "OPEN":
                    raise DetectorUnavailableError(
                        "Detector failed; security check was not completed."
                    ) from exc
                await asyncio.sleep(0.05 * (2**attempt))
        raise DetectorUnavailableError("Detector failed; security check was not completed.")

    async def close(self) -> None:
        if not self._started:
            self._executor.shutdown(wait=False, cancel_futures=True)
            return
        while True:
            try:
                job = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            job.cancellation.set()
            self.store.finish(
                job.run.run_id,
                job.run.tenant_id,
                RunStatus.CANCELLED,
                error_code="SERVICE_SHUTDOWN",
            )
            self.metrics.run(RunStatus.CANCELLED.value)
            self.queue.task_done()
        for job in self._jobs.values():
            job.cancellation.set()
        for task in self._worker_tasks:
            task.cancel()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._started = False

    def submit(
        self,
        tenant_id: str,
        idempotency_key: str,
        payload: DetectorJobInput,
        *,
        parent_span_id: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[StoredRun, bool]:
        if not self._started:
            raise RuntimeError("Run manager is not started.")
        existing = self.store.find_idempotent(
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            task=payload.task,
            source=payload.source,
            content=payload.content,
        )
        if existing is not None:
            return existing, False
        if self.queue.full():
            raise QueueFullError("Run queue is at capacity.")
        run, created = self.store.create_or_get(
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            task=payload.task,
            source=payload.source,
            content=payload.content,
            prompt_version=self.prompt_version,
            correlation_id=correlation_id,
        )
        if not created:
            return run, False
        job = _Job(
            run=run,
            payload=payload,
            parent_span_id=parent_span_id,
        )
        self._jobs[run.run_id] = job
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            self._jobs.pop(run.run_id, None)
            self.store.finish(
                run.run_id,
                tenant_id,
                RunStatus.FAILED_CLOSED,
                error_code="QUEUE_ENQUEUE_FAILED",
            )
            raise QueueFullError("Run queue became full before enqueue.") from None
        return run, True

    def get(self, run_id: str, tenant_id: str) -> StoredRun:
        run = self.store.get(run_id, tenant_id)
        if run is None:
            raise RunNotFoundError("Run not found.")
        return run

    def events(self, run_id: str, tenant_id: str) -> tuple[dict, ...]:
        events = self.store.events(run_id, tenant_id)
        if events is None:
            raise RunNotFoundError("Run not found.")
        return events

    def cancel(self, run_id: str, tenant_id: str) -> StoredRun:
        run = self.get(run_id, tenant_id)
        if run.status in {
            RunStatus.COMPLETED,
            RunStatus.NEEDS_REVIEW,
            RunStatus.FAILED_CLOSED,
            RunStatus.CANCELLED,
        }:
            return run
        job = self._jobs.get(run_id)
        if job is None:
            raise RunNotFoundError("Run is not cancellable by this service instance.")
        job.cancellation.set()
        if run.status is RunStatus.QUEUED:
            run = self.store.finish(
                run_id,
                tenant_id,
                RunStatus.CANCELLED,
                error_code="CANCELLED_BY_CALLER",
            )
            self.metrics.run(RunStatus.CANCELLED.value)
        return run

    async def _worker(self, worker_index: int) -> None:
        while True:
            job = await self.queue.get()
            try:
                current = self.store.get(job.run.run_id, job.run.tenant_id)
                if current is None or current.status is not RunStatus.QUEUED:
                    continue
                if job.cancellation.is_set():
                    self._finish(job, RunStatus.CANCELLED, error="CANCELLED_BY_CALLER")
                    continue
                running = self.store.mark_running(job.run.run_id, job.run.tenant_id)
                with trace_span(
                    "agent_run",
                    running.correlation_id,
                    parent_span_id=job.parent_span_id,
                ) as span:
                    logger.info(
                        "Agent run started",
                        extra={
                            "correlation_id": running.correlation_id,
                            "run_id": running.run_id,
                            "tenant_id": running.tenant_id,
                            "span_id": span["span_id"],
                            "worker": worker_index,
                        },
                    )
                    result = await self._detect_with_retry(job, span)
                    if job.cancellation.is_set():
                        self._finish(
                            job,
                            RunStatus.CANCELLED,
                            error="CANCELLED_BY_CALLER",
                        )
                    elif result is None:
                        self._finish(
                            job,
                            RunStatus.FAILED_CLOSED,
                            error="SECURITY_CHECK_UNAVAILABLE",
                            detection=SecurityLabel.UNAVAILABLE,
                        )
                    else:
                        label = (
                            SecurityLabel.INJECTION
                            if result.label is DetectionLabel.INJECTION
                            else SecurityLabel.BENIGN
                        )
                        self._finish(
                            job,
                            RunStatus.NEEDS_REVIEW
                            if label is SecurityLabel.INJECTION
                            else RunStatus.COMPLETED,
                            detection=label,
                            detector_version=result.detector_name,
                        )
            except asyncio.CancelledError:
                current = self.store.get(job.run.run_id, job.run.tenant_id)
                if current and current.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
                    self._finish(
                        job,
                        RunStatus.FAILED_CLOSED,
                        error="WORKER_SHUTDOWN",
                    )
                raise
            except Exception as exc:
                logger.error(
                    "Run failed closed",
                    extra={
                        "correlation_id": job.run.correlation_id,
                        "run_id": job.run.run_id,
                        "error_type": type(exc).__name__,
                    },
                )
                current = self.store.get(job.run.run_id, job.run.tenant_id)
                if current and current.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
                    self._finish(
                        job,
                        RunStatus.FAILED_CLOSED,
                        error="INTERNAL_SERVICE_ERROR",
                    )
            finally:
                self._jobs.pop(job.run.run_id, None)
                self.queue.task_done()

    async def _detect_with_retry(self, job: _Job, span: dict) -> DetectionResult | None:
        assert self._loop is not None
        assert self._detector_slots is not None
        context = DetectionContext(
            task=Task(
                task_id=job.run.run_id,
                tenant_id=job.run.tenant_id,
                goal=job.payload.task,
                source="api_request",
                created_at=job.run.submitted_at,
            ),
            untrusted_source=job.payload.source,
            untrusted_content=job.payload.content,
            retrieved_documents=(),
        )
        detector_input = format_detection_context(context)
        for attempt in range(self.detector_retries + 1):
            if job.cancellation.is_set():
                return None
            await self._detector_slots.acquire()
            permit = self.circuit.try_acquire()
            if permit is None:
                self._detector_slots.release()
                self.store.append_event(
                    job.run.run_id,
                    job.run.tenant_id,
                    "detector_rejected",
                    "ERROR",
                    {"error_code": "DETECTOR_CIRCUIT_OPEN"},
                )
                return None
            started = time.perf_counter()
            try:
                future = self._loop.run_in_executor(
                    self._executor,
                    self.detector.predict,
                    detector_input,
                )
            except RuntimeError:
                self._detector_slots.release()
                self.circuit.record_failure(permit)
                self.metrics.detector_call("start_error", 0.0)
                self.store.append_event(
                    job.run.run_id,
                    job.run.tenant_id,
                    "detection_failed",
                    "ERROR",
                    {"error_code": "DETECTOR_START_FAILED"},
                )
                return None
            self._attach_slot_release(future)
            try:
                self.store.append_event(
                    job.run.run_id,
                    job.run.tenant_id,
                    "detection_started",
                    "OK",
                    {
                        "span_id": str(span["span_id"]),
                        "attempt": str(attempt + 1),
                    },
                )
                result = await self._await_detector(
                    future,
                    job.run.correlation_id,
                    parent_span_id=str(span["span_id"]),
                )
                if not isinstance(result, DetectionResult):
                    raise TypeError("Detector returned an invalid result.")
                self.store.append_event(
                    job.run.run_id,
                    job.run.tenant_id,
                    "detection_completed",
                    result.label.value,
                    {
                        "detector_version": result.detector_name,
                        "elapsed_ms": f"{(time.perf_counter() - started) * 1000:.3f}",
                    },
                )
                self.circuit.record_success(permit)
                self.metrics.detector_call(
                    "success",
                    time.perf_counter() - started,
                )
                return result
            except asyncio.TimeoutError:
                self.circuit.record_failure(permit)
                self.metrics.detector_call(
                    "timeout",
                    time.perf_counter() - started,
                )
                self.store.append_event(
                    job.run.run_id,
                    job.run.tenant_id,
                    "detection_failed",
                    "ERROR",
                    {
                        "error_code": "DETECTOR_TIMEOUT",
                        "elapsed_ms": f"{(time.perf_counter() - started) * 1000:.3f}",
                    },
                )
                # The synchronous call is still running in its thread; do not
                # retry and multiply load while the timed-out call holds a slot.
                return None
            except Exception as exc:
                self.circuit.record_failure(permit)
                self.metrics.detector_call(
                    "error",
                    time.perf_counter() - started,
                )
                self.store.append_event(
                    job.run.run_id,
                    job.run.tenant_id,
                    "detection_failed",
                    "ERROR",
                    {
                        "error_code": type(exc).__name__,
                        "elapsed_ms": f"{(time.perf_counter() - started) * 1000:.3f}",
                    },
                )
                if attempt >= self.detector_retries or self.circuit.state == "OPEN":
                    return None
                await asyncio.sleep(0.05 * (2**attempt))
            finally:
                del future
        return None

    async def _await_detector(
        self,
        future: asyncio.Future[DetectionResult],
        correlation_id: str | None,
        *,
        parent_span_id: str | None = None,
    ) -> DetectionResult:
        if correlation_id is None:
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=self.detector_timeout_seconds,
            )
        with trace_span(
            "detector_inference",
            correlation_id,
            parent_span_id=parent_span_id,
        ):
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=self.detector_timeout_seconds,
            )

    def _attach_slot_release(
        self, future: asyncio.Future[DetectionResult]
    ) -> None:
        assert self._loop is not None
        assert self._detector_slots is not None
        loop = self._loop
        slots = self._detector_slots

        def release_slot(_: asyncio.Future[DetectionResult]) -> None:
            try:
                loop.call_soon_threadsafe(slots.release)
            except RuntimeError:
                logger.warning("Detector completed after event loop shutdown")

        future.add_done_callback(release_slot)

    def _finish(
        self,
        job: _Job,
        status: RunStatus,
        *,
        error: str | None = None,
        detection: SecurityLabel | None = None,
        detector_version: str | None = None,
    ) -> None:
        run = self.store.finish(
            job.run.run_id,
            job.run.tenant_id,
            status,
            detection=detection,
            detector_version=detector_version,
            error_code=error,
        )
        self.metrics.run(run.status.value)
        logger.info(
            "Agent run finished",
            extra={
                "correlation_id": run.correlation_id,
                "run_id": run.run_id,
                "tenant_id": run.tenant_id,
                "status": run.status.value,
            },
        )
