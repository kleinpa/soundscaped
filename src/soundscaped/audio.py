from __future__ import annotations

from collections.abc import Callable
import logging
import queue
import re
import select
import subprocess
import threading
import time
from typing import IO

import numpy as np
import soxr

from soundscaped.config import AudioConfig
from soundscaped.health import Health

log = logging.getLogger(__name__)


class Window:
    """Immutable int16 audio window with lazily cached float32 resamplings.

    Carries wall-clock timestamps (start_ts/end_ts) for persistence and a
    monotonic timestamp (end_mono) for gap/duration timing immune to NTP steps.
    """

    __slots__ = ("samples", "sample_rate", "end_ts", "start_ts", "end_mono", "_cache")

    def __init__(self, samples: np.ndarray, sample_rate: int, end_ts: float, end_mono: float | None = None) -> None:
        self.samples = samples
        self.sample_rate = sample_rate
        self.end_ts = end_ts
        self.start_ts = end_ts - len(samples) / sample_rate
        self.end_mono = end_ts if end_mono is None else end_mono
        self._cache: dict[int, np.ndarray] = {}

    def float32(self, rate: int) -> np.ndarray:
        cached = self._cache.get(rate)
        if cached is not None:
            return cached
        base = self._cache.get(self.sample_rate)
        if base is None:
            base = self.samples.astype(np.float32) / 32768.0
            self._cache[self.sample_rate] = base
        if rate == self.sample_rate:
            return base
        resampled = soxr.resample(base, self.sample_rate, rate).astype(np.float32, copy=False)
        self._cache[rate] = resampled
        return resampled


class RollingBuffer:
    """Fixed-size int16 rolling window supporting both overlapping and non-overlapping hops."""

    def __init__(self, window_samples: int, hop_samples: int) -> None:
        if not (0 < hop_samples <= window_samples):
            raise ValueError("hop_samples must satisfy 0 < hop_samples <= window_samples")
        self.window_samples = window_samples
        self.hop_samples = hop_samples
        self._buf = np.empty(window_samples, dtype=np.int16)
        self._filled = 0

    def reset(self) -> None:
        self._filled = 0

    def push(self, hop: np.ndarray) -> np.ndarray | None:
        """Push one hop of int16 samples; returns a copy of the full window once ready."""
        n = len(hop)
        if n != self.hop_samples:
            raise ValueError(f"Expected {self.hop_samples} samples, got {n}")
        if n == self.window_samples:
            self._buf[:] = hop
            self._filled = self.window_samples
            return self._buf.copy()

        self._buf[:-n] = self._buf[n:]
        self._buf[-n:] = hop
        self._filled = min(self.window_samples, self._filled + n)
        return self._buf.copy() if self._filled == self.window_samples else None


class BoundedWindowQueue:
    """Bounded queue that drops the oldest item instead of blocking when full."""

    def __init__(self, maxsize: int, on_drop: Callable[[], None] | None = None) -> None:
        self._q: queue.Queue[Window] = queue.Queue(maxsize=maxsize)
        self._lock = threading.Lock()
        self._on_drop = on_drop

    def put_drop_oldest(self, window: Window) -> None:
        with self._lock:
            if self._q.full():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass
                if self._on_drop is not None:
                    self._on_drop()
            self._q.put_nowait(window)

    def get(self, timeout: float | None = None) -> Window:
        return self._q.get(timeout=timeout)

    def get_nowait(self) -> Window:
        return self._q.get_nowait()

    def qsize(self) -> int:
        return self._q.qsize()


def build_ffmpeg_cmd(source: str, sample_rate: int) -> list[str]:
    if source.startswith("rtsp://"):
        inp = ["-rtsp_transport", "tcp", "-i", source]
    elif source.startswith("alsa:"):
        inp = ["-f", "alsa", "-i", source[5:]]
    elif source.startswith("fifo:"):
        inp = ["-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", source[5:]]
    else:
        raise ValueError(f"Unsupported audio source: {source}")
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        *inp,
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "pipe:1",
    ]


_CRED_RE = re.compile(r"(rtsp://)([^/@\s]+)@")


def _redact_url(text: str) -> str:
    return _CRED_RE.sub(r"\1***@", text)


def _drain_stderr(stream: IO[bytes]) -> None:
    try:
        for raw in stream:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                log.warning("ffmpeg: %s", _redact_url(line))
    except OSError:
        pass


class AudioReader(threading.Thread):
    """Owns the ffmpeg subprocess and emits fixed-size audio windows without blocking."""

    STABLE_SECONDS = 60.0
    MAX_BACKOFF_SECONDS = 30.0

    def __init__(self, cfg: AudioConfig, out_queue: BoundedWindowQueue, health: Health, stop_event: threading.Event) -> None:
        super().__init__(name="audio-reader", daemon=True)
        self._cfg = cfg
        self._queue = out_queue
        self._health = health
        self._stop_event = stop_event
        self._proc: subprocess.Popen[bytes] | None = None
        self._proc_lock = threading.Lock()
        self._window_samples = round(cfg.window_seconds * cfg.sample_rate)
        self._hop_samples = round(cfg.hop_seconds * cfg.sample_rate)

    def terminate_subprocess(self) -> None:
        with self._proc_lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        except OSError:
            pass

    def run(self) -> None:
        cmd = build_ffmpeg_cmd(self._cfg.source, self._cfg.sample_rate)
        rolling = RollingBuffer(self._window_samples, self._hop_samples)
        hop_bytes = self._hop_samples * 2
        raw_buf = bytearray(hop_bytes)
        mv = memoryview(raw_buf)
        backoff = 1.0
        first_attempt = True

        while not self._stop_event.is_set():
            if not first_attempt:
                self._health.inc_restarts()
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2.0, self.MAX_BACKOFF_SECONDS)
            first_attempt = False
            rolling.reset()

            log.info("Starting ffmpeg: %s", _redact_url(" ".join(cmd)))
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            except OSError as exc:
                log.error("Failed to start ffmpeg: %s", exc)
                continue

            with self._proc_lock:
                self._proc = proc
            started_at = time.monotonic()

            assert proc.stdout is not None and proc.stderr is not None
            err_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), name="ffmpeg-stderr", daemon=True)
            err_thread.start()

            try:
                fd = proc.stdout.fileno()
                last_byte = started_at
                pos = 0

                while not self._stop_event.is_set():
                    remaining = self._cfg.stall_seconds - (time.monotonic() - last_byte)
                    if remaining <= 0:
                        log.warning("Audio stream stalled for %.1fs; restarting ffmpeg", self._cfg.stall_seconds)
                        break
                    ready, _, _ = select.select([fd], [], [], min(0.5, remaining))
                    if not ready:
                        continue
                    n = proc.stdout.readinto(mv[pos:])
                    if not n:
                        log.warning("ffmpeg exited (code=%s)", proc.poll())
                        break
                    pos += n
                    now_mono = time.monotonic()
                    last_byte = now_mono
                    self._health.mark_audio(now_mono)
                    if now_mono - started_at >= self.STABLE_SECONDS:
                        backoff = 1.0

                    if pos == hop_bytes:
                        end_ts = time.time()
                        pos = 0
                        hop_arr = np.frombuffer(raw_buf, dtype="<i2")
                        win_samples = rolling.push(hop_arr)
                        if win_samples is not None:
                            self._queue.put_drop_oldest(Window(win_samples, self._cfg.sample_rate, end_ts, end_mono=now_mono))
            finally:
                self.terminate_subprocess()
                err_thread.join(timeout=1.0)
                with self._proc_lock:
                    self._proc = None
