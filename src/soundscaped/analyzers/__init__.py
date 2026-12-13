from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from soundscaped.audio import Window


@dataclass(frozen=True)
class Detection:
    model: str
    label: str
    sci_name: str | None
    score: float
    gap_seconds: float = 0.0


class Analyzer(Protocol):
    name: str

    def detect(self, window: Window) -> list[Detection]: ...


def load_interpreter(model_path: Path, num_threads: int = 1) -> Any:
    """Load a TFLite Interpreter via ai_edge_litert (with tflite_runtime fallback)."""
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(mod_name, fromlist=["Interpreter"])
            interp = mod.Interpreter(model_path=str(model_path), num_threads=num_threads)
            interp.allocate_tensors()
            return interp
        except ImportError:
            continue
    raise RuntimeError("No TFLite runtime available (install ai-edge-litert on Python 3.11–3.12)")
