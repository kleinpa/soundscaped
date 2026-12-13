from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np

from soundscaped.analyzers import load_interpreter


def date_to_week(dt: datetime) -> int:
    """Map a calendar date to BirdNET's 48-week year (4 weeks per month, 1..48)."""
    return (dt.month - 1) * 4 + min((dt.day - 1) // 7, 3) + 1


def encode_week(week: int) -> float:
    """BirdNET-Analyzer seasonal week encoding: cos(radians(week * 7.5)) + 1.0, or -1.0."""
    return math.cos(math.radians(week * 7.5)) + 1.0 if 1 <= week <= 48 else -1.0


class RangeFilter:
    """BirdNET spatiotemporal species filter cached by 48-week index."""

    def __init__(
        self,
        *,
        enabled: bool,
        labels: list[str],
        lat: float,
        lon: float,
        threshold: float,
        meta_model_path: Path | None = None,
        threads: int = 1,
        interpreter: Any | None = None,
    ) -> None:
        self._enabled = enabled
        self._labels = labels
        self._lat = float(lat)
        self._lon = float(lon)
        self._threshold = float(threshold)
        self._cached_week: int | None = None
        self._cached_allowed: frozenset[str] | None = None
        self._interp: Any | None = None
        self._in_idx = 0
        self._out_idx = 0

        if enabled:
            if interpreter is not None:
                self._interp = interpreter
            elif meta_model_path is not None:
                self._interp = load_interpreter(meta_model_path, num_threads=threads)
            else:
                raise ValueError("RangeFilter requires meta_model_path or interpreter when enabled")
            self._in_idx = self._interp.get_input_details()[0]["index"]
            self._out_idx = self._interp.get_output_details()[0]["index"]

    def allowed(self, now: datetime | None = None) -> frozenset[str] | None:
        if not self._enabled:
            return None
        dt = datetime.now(timezone.utc) if now is None else now
        week = date_to_week(dt)
        if week == self._cached_week and self._cached_allowed is not None:
            return self._cached_allowed

        assert self._interp is not None
        meta = np.array([[self._lat, self._lon, encode_week(week)]], dtype=np.float32)
        self._interp.set_tensor(self._in_idx, meta)
        self._interp.invoke()
        scores = np.squeeze(self._interp.get_tensor(self._out_idx))
        allowed = frozenset(
            label for label, score in zip(self._labels, scores, strict=False) if float(score) >= self._threshold
        )
        self._cached_week = week
        self._cached_allowed = allowed
        return allowed
