from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from soundscaped.analyzers import Detection
from soundscaped.audio import Window
from soundscaped.clips import ClipManager
from soundscaped.store import Store


@dataclass
class _OpenEpisode:
    id: int
    model: str
    label: str
    sci_name: str | None
    gap_seconds: float
    start_mono: float
    last_hit_mono: float
    last_hit_end_ts: float
    last_db_write_mono: float
    hits: int
    peak_score: float
    peak_samples: np.ndarray
    sample_rate: int
    pre_chunks: list[np.ndarray] = field(default_factory=list)
    post_chunks: list[np.ndarray] = field(default_factory=list)
    post_needed: int = 0


class EpisodeEngine:
    """Groups per-window detections into sustained episodes with throttled DB writes.

    Uses monotonic timestamps for gap, max-duration, and write-throttling decisions,
    and wall-clock timestamps only for persisted start_ts/end_ts fields.
    """

    def __init__(
        self,
        store: Store,
        clips: ClipManager | None,
        *,
        max_duration_seconds: float,
        write_interval_seconds: float,
        pad_windows: int = 0,
    ) -> None:
        self._store = store
        self._clips = clips
        self._max_duration = max_duration_seconds
        self._write_interval = write_interval_seconds
        self._pad_windows = pad_windows
        self._open: dict[tuple[str, str], _OpenEpisode] = {}
        self._recent: deque[np.ndarray] = deque(maxlen=pad_windows)
        self._last_window_mono: float | None = None

    @property
    def open_count(self) -> int:
        return len(self._open)

    def process(self, window: Window, detections: list[Detection]) -> None:
        best_by_key: dict[tuple[str, str], Detection] = {}
        for det in detections:
            key = (det.model, det.label)
            prev = best_by_key.get(key)
            if prev is None or det.score > prev.score:
                best_by_key[key] = det

        win_dur = len(window.samples) / window.sample_rate
        win_start_mono = window.end_mono - win_dur
        if self._last_window_mono is not None and (window.end_mono - self._last_window_mono > win_dur + 2.0):
            # Audio gap/restart: don't splice pre-outage audio onto new episodes.
            self._recent.clear()
        peaked_keys: set[tuple[str, str]] = set()

        for key, det in best_by_key.items():
            ep = self._open.get(key)
            if ep is None:
                new_label = not self._store.has_label(det.model, det.label)
                ep_id = self._store.insert_episode(
                    model=det.model,
                    label=det.label,
                    sci_name=det.sci_name,
                    start_ts=window.start_ts,
                    end_ts=window.end_ts,
                    peak_score=det.score,
                    hits=1,
                    status="open",
                    new_label=new_label,
                )
                self._open[key] = _OpenEpisode(
                    id=ep_id,
                    model=det.model,
                    label=det.label,
                    sci_name=det.sci_name,
                    gap_seconds=det.gap_seconds,
                    start_mono=win_start_mono,
                    last_hit_mono=window.end_mono,
                    last_hit_end_ts=window.end_ts,
                    last_db_write_mono=window.end_mono,
                    hits=1,
                    peak_score=det.score,
                    peak_samples=window.samples.copy(),
                    sample_rate=window.sample_rate,
                    pre_chunks=list(self._recent),
                    post_needed=self._pad_windows,
                )
                peaked_keys.add(key)
            else:
                ep.last_hit_mono = window.end_mono
                ep.last_hit_end_ts = window.end_ts
                ep.hits += 1
                new_peak = det.score > ep.peak_score
                if new_peak:
                    ep.peak_score = det.score
                    ep.peak_samples = window.samples.copy()
                    ep.pre_chunks = list(self._recent)
                    ep.post_chunks = []
                    ep.post_needed = self._pad_windows
                    peaked_keys.add(key)
                if new_peak or (window.end_mono - ep.last_db_write_mono >= self._write_interval):
                    self._store.update_episode(
                        ep.id,
                        end_ts=ep.last_hit_end_ts,
                        peak_score=ep.peak_score,
                        hits=ep.hits,
                        status="open",
                    )
                    ep.last_db_write_mono = window.end_mono

        if self._pad_windows > 0:
            for key, ep in self._open.items():
                if key not in peaked_keys and ep.post_needed > 0:
                    ep.post_chunks.append(window.samples.copy())
                    ep.post_needed -= 1
            self._recent.append(window.samples.copy())

        self._last_window_mono = window.end_mono
        self._close_expired(window.end_mono)

    def tick(self, now_mono: float, *, overdue_after: float = 0.0) -> None:
        """Close expired episodes only when windows are overdue (outage); process() owns gaps while audio flows."""
        if self._last_window_mono is None or now_mono - self._last_window_mono <= overdue_after:
            return
        self._close_expired(now_mono)

    def _close_expired(self, now_mono: float) -> None:
        to_close = [
            key
            for key, ep in self._open.items()
            if (now_mono - ep.last_hit_mono > ep.gap_seconds)
            or (ep.last_hit_mono - ep.start_mono > self._max_duration)
        ]
        for key in to_close:
            self._close_episode(self._open.pop(key))

    def close_all(self) -> None:
        for ep in list(self._open.values()):
            self._close_episode(ep)
        self._open.clear()

    def _close_episode(self, ep: _OpenEpisode) -> None:
        clip_name: str | None = None
        clip_bytes: int | None = None
        if self._clips is not None:
            parts = [*ep.pre_chunks, ep.peak_samples, *ep.post_chunks]
            samples = np.concatenate(parts) if len(parts) > 1 else ep.peak_samples
            saved = self._clips.save(ep.id, ep.label, samples, ep.sample_rate)
            if saved is not None:
                clip_name, clip_bytes = saved
        self._store.update_episode(
            ep.id,
            end_ts=ep.last_hit_end_ts,
            peak_score=ep.peak_score,
            hits=ep.hits,
            status="closed",
            clip=clip_name,
            clip_bytes=clip_bytes,
        )
        if clip_name is not None and self._clips is not None:
            self._clips.prune(self._store)
