"""Runtime metrics for task execution monitoring."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TaskMetric:
    task_id: str
    elapsed_s: float
    success: bool
    timestamp: float = field(default_factory=time.time)


class RuntimeMetrics:
    def __init__(self) -> None:
        self._completions: List[TaskMetric] = []
        self._failures: List[TaskMetric] = []

    def record_completion(self, task_id: str, elapsed: float) -> None:
        self._completions.append(TaskMetric(task_id, elapsed, success=True))

    def record_failure(self, task_id: str) -> None:
        self._failures.append(TaskMetric(task_id, elapsed_s=0.0, success=False))

    def summary(self) -> Dict:
        total = len(self._completions) + len(self._failures)
        if not total:
            return {"total": 0}
        elapsed_times = [m.elapsed_s for m in self._completions]
        return {
            "total": total,
            "completed": len(self._completions),
            "failed": len(self._failures),
            "success_rate": len(self._completions) / total,
            "avg_elapsed_s": sum(elapsed_times) / max(len(elapsed_times), 1),
            "p95_elapsed_s": sorted(elapsed_times)[int(0.95 * len(elapsed_times))] if elapsed_times else 0,
        }
