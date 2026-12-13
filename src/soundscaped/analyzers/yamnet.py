from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from soundscaped.analyzers import Detection, load_interpreter
from soundscaped.audio import Window
from soundscaped.config import YamnetConfig


def load_yamnet_class_map(path: Path) -> dict[str, int]:
    """Parse YAMNet AudioSet CSV (index,mid,display_name) -> {display_name: index}."""
    mapping: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mapping[row["display_name"].strip()] = int(row["index"])
    return mapping


class YamnetAnalyzer:
    """YAMNet TFLite analyzer (16 kHz mono float32, fixed 15600-sample patches) with group max-pooling."""

    name = "yamnet"
    SAMPLE_RATE = 16000
    PATCH_SAMPLES = 15600
    PATCH_HOP = 7800

    def __init__(self, cfg: YamnetConfig, *, interpreter: Any | None = None) -> None:
        class_map = load_yamnet_class_map(cfg.class_map_path)
        self._groups: list[tuple[str, np.ndarray, float, float, str | None]] = []
        for gname, gcfg in cfg.groups.items():
            missing = [c for c in gcfg.classes if c not in class_map]
            if missing:
                raise ValueError(f"Unknown YAMNet class name(s) in group '{gname}': {', '.join(missing)}")
            idxs = np.array([class_map[c] for c in gcfg.classes], dtype=np.intp)
            self._groups.append((gname, idxs, gcfg.min_score, gcfg.gap_seconds, gcfg.sci_name))

        self._interp = interpreter if interpreter is not None else load_interpreter(cfg.model_path, cfg.threads)
        in_detail = self._interp.get_input_details()[0]
        self._in_idx: int = in_detail["index"]
        in_shape = tuple(int(d) for d in in_detail["shape"])
        if in_shape[-1] != self.PATCH_SAMPLES:
            raise ValueError(f"Expected YAMNet fixed input length {self.PATCH_SAMPLES}, got shape {in_shape}")
        self._expand = len(in_shape) == 2
        self._out_idx: int = self._interp.get_output_details()[0]["index"]

    def detect(self, window: Window) -> list[Detection]:
        if not self._groups:
            return []
        audio = window.float32(self.SAMPLE_RATE)
        n = len(audio)
        if n <= self.PATCH_SAMPLES:
            patch = np.zeros(self.PATCH_SAMPLES, dtype=np.float32)
            patch[:n] = audio
            patches = [patch]
        else:
            patches = [audio[i : i + self.PATCH_SAMPLES] for i in range(0, n - self.PATCH_SAMPLES + 1, self.PATCH_HOP)]

        scores_list: list[np.ndarray] = []
        for p in patches:
            inp = np.expand_dims(p, axis=0) if self._expand else p
            self._interp.set_tensor(self._in_idx, inp)
            self._interp.invoke()
            scores_list.append(np.squeeze(self._interp.get_tensor(self._out_idx)))
        scores = np.vstack(scores_list)

        results: list[Detection] = []
        for gname, idxs, min_score, gap_s, sci_name in self._groups:
            peak = float(scores[:, idxs].max())
            if peak >= min_score:
                results.append(Detection(model=self.name, label=gname, sci_name=sci_name, score=peak, gap_seconds=gap_s))
        results.sort(key=lambda d: d.score, reverse=True)
        return results
