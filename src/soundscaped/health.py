from __future__ import annotations

from collections.abc import Callable
import threading
import time

from prometheus_client import CollectorRegistry, Histogram, ProcessCollector

INFERENCE_BUCKETS = (0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)


class Health:
    """Thread-safe runtime metrics shared across reader, consumer, and HTTP server."""

    def __init__(self, queue_depth_fn: Callable[[], int] = lambda: 0) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._last_audio_at: float | None = None
        self._last_processed_at: float | None = None
        self._dropped_windows = 0
        self._last_inference_ms = 0.0
        self._ffmpeg_restarts = 0
        self._queue_depth_fn = queue_depth_fn
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        self.inference_seconds = Histogram(
            "soundscaped_inference_seconds",
            "Per-window inference duration in seconds",
            buckets=INFERENCE_BUCKETS,
            registry=self.registry,
        )

    def mark_audio(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._last_audio_at = ts

    def mark_processed(self, elapsed_ms: float, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._last_processed_at = ts
            self._last_inference_ms = elapsed_ms
        self.inference_seconds.observe(elapsed_ms / 1000.0)

    def inc_dropped(self, n: int = 1) -> None:
        with self._lock:
            self._dropped_windows += n

    def inc_restarts(self, n: int = 1) -> None:
        with self._lock:
            self._ffmpeg_restarts += n

    def snapshot(self, now: float | None = None) -> dict[str, float | int]:
        ts = time.monotonic() if now is None else now
        with self._lock:
            uptime = max(0.0, ts - self._started_at)
            audio_age = max(0.0, ts - (self._last_audio_at if self._last_audio_at is not None else self._started_at))
            inf_age = max(0.0, ts - (self._last_processed_at if self._last_processed_at is not None else self._started_at))
            dropped = self._dropped_windows
            inf_ms = self._last_inference_ms
            restarts = self._ffmpeg_restarts
        return {
            "audio_age_seconds": round(audio_age, 3),
            "inference_age_seconds": round(inf_age, 3),
            "queue_depth": self._queue_depth_fn(),
            "dropped_windows": dropped,
            "last_inference_ms": round(inf_ms, 2),
            "ffmpeg_restarts": restarts,
            "uptime_seconds": round(uptime, 2),
        }
