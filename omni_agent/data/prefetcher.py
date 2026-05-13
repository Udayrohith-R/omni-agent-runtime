"""
Async data prefetcher with memory pinning to eliminate GPU idle time.

Prefetches the next N batches into pinned CPU memory while the GPU
processes the current batch, overlapping data transfer with compute.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from typing import Callable, Iterator, Optional

import torch

logger = logging.getLogger(__name__)


class AsyncPrefetcher:
    """
    Background thread prefetcher that pins tensors to page-locked memory
    for fast H2D (host-to-device) transfer.

    Usage:
        prefetcher = AsyncPrefetcher(dataloader, n_prefetch=2, device="cuda:0")
        for batch in prefetcher:
            # batch is already on GPU
            loss = model(batch)
    """

    def __init__(
        self,
        loader: Iterator,
        n_prefetch: int = 2,
        device: str = "cuda",
        transform: Optional[Callable] = None,
    ) -> None:
        self.loader = loader
        self.n_prefetch = n_prefetch
        self.device = torch.device(device)
        self.transform = transform

        self._queue: queue.Queue = queue.Queue(maxsize=n_prefetch)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stream = torch.cuda.Stream(device=self.device)

    def _prefetch_worker(self) -> None:
        """Background thread: load batches, pin memory, enqueue."""
        for batch in self.loader:
            if self._stop_event.is_set():
                break

            if self.transform is not None:
                batch = self.transform(batch)

            # Pin to page-locked memory for async H2D transfer
            pinned = self._pin_batch(batch)
            self._queue.put(pinned)

        self._queue.put(None)  # Sentinel

    def _pin_batch(self, batch):
        """Recursively pin tensors to page-locked memory."""
        if isinstance(batch, torch.Tensor):
            return batch.pin_memory() if not batch.is_pinned() else batch
        if isinstance(batch, dict):
            return {k: self._pin_batch(v) for k, v in batch.items()}
        if isinstance(batch, (list, tuple)):
            pinned = [self._pin_batch(x) for x in batch]
            return type(batch)(pinned)
        return batch

    def _to_device_nonblocking(self, batch):
        """Move pinned batch to device using non-blocking transfer on CUDA stream."""
        with torch.cuda.stream(self._stream):
            if isinstance(batch, torch.Tensor):
                return batch.to(self.device, non_blocking=True)
            if isinstance(batch, dict):
                return {k: self._to_device_nonblocking(v) for k, v in batch.items()}
            if isinstance(batch, (list, tuple)):
                moved = [self._to_device_nonblocking(x) for x in batch]
                return type(batch)(moved)
        return batch

    def __iter__(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._prefetch_worker, daemon=True)
        self._thread.start()

        while True:
            batch = self._queue.get()
            if batch is None:
                break

            # Synchronize: ensure H2D transfer from previous batch is complete
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
            batch_on_device = self._to_device_nonblocking(batch)
            yield batch_on_device

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
