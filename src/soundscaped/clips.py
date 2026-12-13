from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import wave

import numpy as np

from soundscaped.config import ClipsConfig
from soundscaped.store import Store

log = logging.getLogger(__name__)


class ClipManager:
    """Writes mono int16 WAV clips atomically and prunes oldest clips under max_bytes."""

    def __init__(self, cfg: ClipsConfig) -> None:
        self._cfg = cfg
        if cfg.enabled:
            cfg.dir.mkdir(parents=True, exist_ok=True)
            os.chmod(cfg.dir, 0o700)
            for leftover in cfg.dir.glob("*.tmp"):
                leftover.unlink(missing_ok=True)

    @property
    def directory(self) -> Path:
        return self._cfg.dir

    def save(self, episode_id: int, label: str, samples: np.ndarray, sample_rate: int) -> tuple[str, int] | None:
        if not self._cfg.enabled or label in self._cfg.skip_labels:
            return None
        try:
            free = shutil.disk_usage(self._cfg.dir).free
        except OSError as exc:
            log.warning("Skipping clip for episode %d: disk_usage failed: %s", episode_id, exc)
            return None
        if free < self._cfg.min_free_bytes:
            log.warning("Skipping clip for episode %d: free space %d < min_free_bytes %d", episode_id, free, self._cfg.min_free_bytes)
            return None

        filename = f"{episode_id}.wav"
        final_path = self._cfg.dir / filename
        tmp_path = self._cfg.dir / f"{filename}.tmp"
        pcm = np.ascontiguousarray(samples, dtype="<i2")
        try:
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm.tobytes())
            os.replace(tmp_path, final_path)
            return filename, final_path.stat().st_size
        except OSError as exc:
            log.warning("Failed to write clip for episode %d: %s", episode_id, exc)
            tmp_path.unlink(missing_ok=True)
            return None

    def prune(self, store: Store) -> int:
        if not self._cfg.enabled:
            return 0
        total = store.total_clip_bytes()
        if total <= self._cfg.max_bytes:
            return 0
        pruned = 0
        for ep_id, filename, size in store.oldest_clips():
            if total <= self._cfg.max_bytes:
                break
            try:
                (self._cfg.dir / filename).unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Failed to remove clip %s: %s", filename, exc)
            store.clear_clip(ep_id)
            total -= size
            pruned += 1
        return pruned
