from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from soundscaped.analyzers import Detection, load_interpreter
from soundscaped.analyzers.range_filter import RangeFilter
from soundscaped.audio import Window
from soundscaped.config import BirdnetConfig, LocationConfig


def flat_sigmoid(x: np.ndarray, sensitivity: float = -1.0) -> np.ndarray:
    """BirdNET-Analyzer sigmoid converting raw logits to confidence scores."""
    return 1.0 / (1.0 + np.exp(sensitivity * np.clip(x, -15.0, 15.0)))


def load_birdnet_labels(path: Path) -> list[tuple[str | None, str]]:
    """Parse 'Scientific name_Common Name' lines into (sci_name, common_name) pairs."""
    out: list[tuple[str | None, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if "_" in line:
            sci, common = line.split("_", 1)
            out.append((sci.strip() or None, common.strip()))
        else:
            out.append((None, line))
    return out


class BirdnetAnalyzer:
    """BirdNET v2.4 TFLite analyzer (48 kHz, 3 s float32 input)."""

    name = "birdnet"
    SAMPLE_RATE = 48000

    def __init__(
        self,
        cfg: BirdnetConfig,
        location: LocationConfig,
        *,
        interpreter: Any | None = None,
        range_filter: RangeFilter | None = None,
    ) -> None:
        self._cfg = cfg
        self._labels = load_birdnet_labels(cfg.labels_path)
        self._interp = interpreter if interpreter is not None else load_interpreter(cfg.model_path, cfg.threads)
        in_detail = self._interp.get_input_details()[0]
        self._in_idx: int = in_detail["index"]
        self._in_len: int = int(in_detail["shape"][-1])
        self._out_idx: int = self._interp.get_output_details()[0]["index"]
        self._range_filter = range_filter if range_filter is not None else RangeFilter(
            enabled=cfg.range_filter,
            labels=[common for _, common in self._labels],
            lat=location.lat,
            lon=location.lon,
            threshold=cfg.range_threshold,
            meta_model_path=cfg.meta_model_path if cfg.range_filter else None,
            threads=1,
        )

    def detect(self, window: Window) -> list[Detection]:
        audio = window.float32(self.SAMPLE_RATE)
        if len(audio) < self._in_len:
            buf = np.zeros(self._in_len, dtype=np.float32)
            buf[: len(audio)] = audio
            audio = buf
        elif len(audio) > self._in_len:
            audio = audio[: self._in_len]

        self._interp.set_tensor(self._in_idx, np.expand_dims(audio, axis=0))
        self._interp.invoke()
        logits = np.squeeze(self._interp.get_tensor(self._out_idx))
        scores = flat_sigmoid(logits)

        allowed = self._range_filter.allowed(datetime.fromtimestamp(window.end_ts, tz=timezone.utc))
        hits = np.flatnonzero(scores >= self._cfg.min_confidence)
        results: list[Detection] = []
        for idx in hits:
            i = int(idx)
            if i >= len(self._labels):
                continue
            sci, common = self._labels[i]
            if allowed is not None and common not in allowed:
                continue
            results.append(
                Detection(
                    model=self.name,
                    label=common,
                    sci_name=sci,
                    score=float(scores[i]),
                    gap_seconds=self._cfg.gap_seconds,
                )
            )
        results.sort(key=lambda d: d.score, reverse=True)
        return results
