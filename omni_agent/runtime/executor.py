"""
Omni-Agent: Asynchronous distributed runtime for concurrent ML workloads.

Manages task scheduling, state persistence, fault recovery, and
zero-copy data transfer across heterogeneous compute nodes.
Integrates with both Ray and SLURM cluster managers.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

import ray
import torch

from omni_agent.fault_tolerance.checkpointing import CheckpointManager
from omni_agent.fault_tolerance.recovery import RecoveryPolicy, RecoveryStrategy
from omni_agent.data.prefetcher import AsyncPrefetcher
from omni_agent.monitoring.metrics import RuntimeMetrics

logger = logging.getLogger(__name__)


class TaskStatus(enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PREEMPTED = "preempted"
    RECOVERING = "recovering"


@dataclass
class TaskSpec:
    """Specification for a distributed ML task."""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    fn: Optional[Callable] = None
    args: Tuple = field(default_factory=tuple)
    kwargs: Dict = field(default_factory=dict)
    priority: int = 0               # Higher = higher priority
    max_retries: int = 3
    timeout_s: float = 3600.0
    checkpoint_every_n: int = 100   # Checkpoint every N iterations
    resource_requirements: Dict[str, float] = field(default_factory=lambda: {"num_cpus": 1, "num_gpus": 0})
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskState:
    spec: TaskSpec
    status: TaskStatus = TaskStatus.PENDING
    retries: int = 0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    last_checkpoint_step: int = 0
    result: Optional[Any] = None
    error: Optional[str] = None
    worker_id: Optional[str] = None


@ray.remote
class DistributedWorker:
    """
    Ray actor representing a persistent compute worker.

    Executes tasks, manages local state, and coordinates
    checkpointing with the central CheckpointManager.
    """

    def __init__(
        self,
        worker_id: str,
        checkpoint_dir: str,
        device: Optional[str] = None,
    ) -> None:
        self.worker_id = worker_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_manager = CheckpointManager(
            base_dir=checkpoint_dir,
            worker_id=worker_id,
        )
        self._current_task_id: Optional[str] = None
        self._task_count = 0
        self._prefetcher: Optional[AsyncPrefetcher] = None

        logger.info(f"Worker {worker_id} initialized on {self.device}")

    def execute(self, spec: TaskSpec) -> Dict[str, Any]:
        """
        Execute a task with fault-tolerant iteration.

        Resumes from latest checkpoint if one exists.
        Checkpoints periodically during execution.
        """
        self._current_task_id = spec.task_id
        start_step = 0

        # Attempt to resume from checkpoint
        ckpt = self.checkpoint_manager.load_latest(spec.task_id)
        if ckpt is not None:
            start_step = ckpt.get("step", 0)
            logger.info(
                f"Worker {self.worker_id}: resuming task {spec.task_id} from step {start_step}"
            )

        t0 = time.perf_counter()
        result = None
        exception = None

        try:
            result = spec.fn(
                *spec.args,
                start_step=start_step,
                checkpoint_fn=lambda step, state: self.checkpoint_manager.save(
                    spec.task_id, step, state
                ),
                **spec.kwargs,
            )
        except Exception as e:
            exception = str(e)
            logger.error(f"Worker {self.worker_id}: task {spec.task_id} failed: {e}")
            raise

        self._task_count += 1
        elapsed = time.perf_counter() - t0

        return {
            "task_id": spec.task_id,
            "worker_id": self.worker_id,
            "result": result,
            "elapsed_s": elapsed,
            "start_step": start_step,
        }

    def health(self) -> Dict:
        return {
            "worker_id": self.worker_id,
            "device": self.device,
            "tasks_completed": self._task_count,
            "current_task": self._current_task_id,
        }


class PriorityTaskQueue:
    """
    Thread-safe priority queue for task scheduling.
    Higher priority tasks are dispatched first.
    """

    def __init__(self) -> None:
        import heapq
        self._heap: List[Tuple[int, float, TaskSpec]] = []
        self._lock = asyncio.Lock()

    async def put(self, spec: TaskSpec) -> None:
        async with self._lock:
            import heapq
            heapq.heappush(self._heap, (-spec.priority, time.monotonic(), spec))

    async def get(self) -> Optional[TaskSpec]:
        async with self._lock:
            import heapq
            if self._heap:
                _, _, spec = heapq.heappop(self._heap)
                return spec
            return None

    def __len__(self) -> int:
        return len(self._heap)


class OmniAgentRuntime:
    """
    Asynchronous distributed runtime for concurrent ML workloads.

    Features:
    - Priority-based task scheduling with preemption support
    - Automatic fault detection and recovery via configurable policies
    - Efficient checkpointing with zero-copy state migration (Apache Arrow)
    - Integration with Ray (dynamic clusters) and SLURM (HPC)
    - Real-time metrics collection and anomaly detection
    """

    def __init__(
        self,
        n_workers: int,
        checkpoint_dir: str = "./checkpoints",
        recovery_policy: Optional[RecoveryPolicy] = None,
        max_concurrent_tasks: int = 32,
    ) -> None:
        self.n_workers = n_workers
        self.checkpoint_dir = checkpoint_dir
        self.max_concurrent_tasks = max_concurrent_tasks
        self.recovery_policy = recovery_policy or RecoveryPolicy(
            strategy=RecoveryStrategy.EXPONENTIAL_BACKOFF,
            max_retries=3,
            base_delay_s=5.0,
        )
        self.metrics = RuntimeMetrics()

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        self._workers: Dict[str, DistributedWorker] = {}
        self._task_queue: PriorityTaskQueue = PriorityTaskQueue()
        self._task_states: Dict[str, TaskState] = {}
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._shutdown_event = asyncio.Event()

        self._init_workers()

    def _init_workers(self) -> None:
        for i in range(self.n_workers):
            worker_id = f"worker_{i:03d}"
            self._workers[worker_id] = DistributedWorker.options(
                name=worker_id,
                num_cpus=1,
            ).remote(
                worker_id=worker_id,
                checkpoint_dir=self.checkpoint_dir,
            )
        logger.info(f"OmniAgentRuntime: {self.n_workers} workers initialized")

    async def submit(self, spec: TaskSpec) -> str:
        """Submit a task for execution. Returns task_id."""
        state = TaskState(spec=spec, status=TaskStatus.PENDING)
        self._task_states[spec.task_id] = state
        await self._task_queue.put(spec)
        logger.debug(f"Task {spec.task_id} submitted (priority={spec.priority})")
        return spec.task_id

    async def run_until_complete(self) -> Dict[str, TaskState]:
        """
        Main execution loop. Dispatches queued tasks to available workers,
        handles failures with recovery policy, monitors for preemption.
        """
        while not self._shutdown_event.is_set():
            # Drain queue up to concurrency limit
            while (
                len(self._running_tasks) < self.max_concurrent_tasks
                and len(self._task_queue) > 0
            ):
                spec = await self._task_queue.get()
                if spec is None:
                    break
                asyncio.create_task(self._dispatch(spec))

            # Brief yield to allow tasks to make progress
            await asyncio.sleep(0.05)

            # Check if all work is done
            pending = sum(
                1 for s in self._task_states.values()
                if s.status in (TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.RECOVERING)
            )
            if pending == 0 and len(self._task_queue) == 0:
                break

        return self._task_states

    async def _dispatch(self, spec: TaskSpec) -> None:
        """Dispatch a single task to an available worker with retry logic."""
        state = self._task_states[spec.task_id]
        state.status = TaskStatus.RUNNING
        state.start_time = time.monotonic()

        worker_id = self._select_worker()
        state.worker_id = worker_id
        worker = self._workers[worker_id]

        for attempt in range(spec.max_retries + 1):
            try:
                future = worker.execute.remote(spec)
                result = await asyncio.wait_for(
                    asyncio.wrap_future(future.future()),
                    timeout=spec.timeout_s,
                )
                state.result = result
                state.status = TaskStatus.COMPLETED
                state.end_time = time.monotonic()
                self.metrics.record_completion(
                    spec.task_id,
                    elapsed=state.end_time - state.start_time,
                )
                logger.info(
                    f"Task {spec.task_id} completed on {worker_id} "
                    f"in {state.end_time - state.start_time:.2f}s"
                )
                return

            except asyncio.TimeoutError:
                logger.warning(f"Task {spec.task_id} timed out on attempt {attempt + 1}")
                state.error = "timeout"

            except Exception as e:
                logger.error(f"Task {spec.task_id} failed on attempt {attempt + 1}: {e}")
                state.error = str(e)

            state.retries += 1
            if attempt < spec.max_retries:
                state.status = TaskStatus.RECOVERING
                delay = self.recovery_policy.compute_delay(attempt)
                logger.info(f"Retrying task {spec.task_id} in {delay:.1f}s")
                await asyncio.sleep(delay)
                # Potentially reassign to different worker
                worker_id = self._select_worker(exclude={worker_id})
                state.worker_id = worker_id
                worker = self._workers[worker_id]

        state.status = TaskStatus.FAILED
        state.end_time = time.monotonic()
        self.metrics.record_failure(spec.task_id)
        logger.error(f"Task {spec.task_id} permanently failed after {spec.max_retries + 1} attempts")

    def _select_worker(self, exclude: Optional[Set[str]] = None) -> str:
        """Round-robin worker selection with exclusion list."""
        available = [
            wid for wid in self._workers
            if exclude is None or wid not in exclude
        ]
        if not available:
            available = list(self._workers.keys())
        # Simple round-robin via task count
        running_counts = {
            wid: sum(1 for s in self._task_states.values() if s.worker_id == wid and s.status == TaskStatus.RUNNING)
            for wid in available
        }
        return min(running_counts, key=running_counts.get)

    async def shutdown(self, graceful: bool = True) -> None:
        """Shutdown the runtime, optionally waiting for running tasks."""
        self._shutdown_event.set()
        if graceful:
            await asyncio.gather(*self._running_tasks.values(), return_exceptions=True)
        for worker in self._workers.values():
            ray.kill(worker)
        logger.info("OmniAgentRuntime shut down")

    def get_task_status(self, task_id: str) -> Optional[TaskState]:
        return self._task_states.get(task_id)

    def summary(self) -> Dict:
        statuses = [s.status for s in self._task_states.values()]
        return {
            "total": len(statuses),
            "completed": statuses.count(TaskStatus.COMPLETED),
            "failed": statuses.count(TaskStatus.FAILED),
            "running": statuses.count(TaskStatus.RUNNING),
            "pending": statuses.count(TaskStatus.PENDING),
            "metrics": self.metrics.summary(),
        }
