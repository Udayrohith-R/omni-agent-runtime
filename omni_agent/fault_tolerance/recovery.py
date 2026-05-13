"""Recovery strategies for failed distributed tasks."""

from __future__ import annotations

import enum
import math
import random
from dataclasses import dataclass


class RecoveryStrategy(enum.Enum):
    IMMEDIATE = "immediate"
    FIXED_DELAY = "fixed_delay"
    EXPONENTIAL_BACKOFF = "exponential_backoff"
    JITTERED_BACKOFF = "jittered_backoff"


@dataclass
class RecoveryPolicy:
    strategy: RecoveryStrategy = RecoveryStrategy.EXPONENTIAL_BACKOFF
    max_retries: int = 3
    base_delay_s: float = 5.0
    max_delay_s: float = 300.0
    backoff_factor: float = 2.0
    jitter_fraction: float = 0.2

    def compute_delay(self, attempt: int) -> float:
        """Compute retry delay for the given attempt number (0-indexed)."""
        if self.strategy == RecoveryStrategy.IMMEDIATE:
            return 0.0

        if self.strategy == RecoveryStrategy.FIXED_DELAY:
            delay = self.base_delay_s

        elif self.strategy == RecoveryStrategy.EXPONENTIAL_BACKOFF:
            delay = self.base_delay_s * (self.backoff_factor ** attempt)

        elif self.strategy == RecoveryStrategy.JITTERED_BACKOFF:
            delay = self.base_delay_s * (self.backoff_factor ** attempt)
            jitter = delay * self.jitter_fraction * (2 * random.random() - 1)
            delay += jitter
        else:
            delay = self.base_delay_s

        return min(delay, self.max_delay_s)
