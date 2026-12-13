from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from soundscaped.analyzers.birdnet import BirdnetAnalyzer, flat_sigmoid
from soundscaped.analyzers.range_filter import RangeFilter
from soundscaped.analyzers.yamnet import YamnetAnalyzer
from soundscaped.audio import Window
from soundscaped.config import BirdnetConfig, LocationConfig, YamnetConfig, YamnetGroupConfig


class _FakeInterp:
    def __init__(self, in_shape: list[int], output_fn) -> None:
        self._in_shape = in_shape
        self._output_fn = output_fn
        self._input = None
        self.calls = 0

    def get_input_details(self):
        return [{"index": 0, "shape": np.array(self._in_shape)}]

    def get_output_details(self):
        return [{"index": 1}]

    def resize_tensor_input(self, idx: int, shape: list[int], strict: bool = False) -> None:
        self._in_shape = list(shape)

    def allocate_tensors(self) -> None:
        pass

    def set_tensor(self, idx: int, val: np.ndarray) -> None:
        self._input = val

    def invoke(self) -> None:
        self.calls += 1

    def get_tensor(self, idx: int) -> np.ndarray:
        return self._output_fn(self._input, self.calls)


class TestAnalyzers(unittest.TestCase):
    def test_flat_sigmoid(self) -> None:
        s = flat_sigmoid(np.array([0.0, 10.0, -10.0]))
        self.assertAlmostEqual(float(s[0]), 0.5, places=5)
        self.assertGreater(float(s[1]), 0.99)
        self.assertLess(float(s[2]), 0.01)

    def test_birdnet_analyzer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            labels = Path(td) / "labels.txt"
            labels.write_text("Turdus migratorius_American Robin\nCorvus brachyrhynchos_American Crow\n", encoding="utf-8")
            cfg = BirdnetConfig(
                enabled=True,
                model_path=Path(td) / "m.tflite",
                labels_path=labels,
                meta_model_path=Path(td) / "meta.tflite",
                threads=1,
                min_confidence=0.5,
                range_filter=False,
                range_threshold=0.03,
                gap_seconds=10.0,
            )
            fake = _FakeInterp([1, 144000], lambda _x, _c: np.array([[2.0, -2.0]], dtype=np.float32))
            rf = RangeFilter(enabled=False, labels=["American Robin", "American Crow"], lat=0, lon=0, threshold=0.03)
            bn = BirdnetAnalyzer(cfg, LocationConfig(0.0, 0.0), interpreter=fake, range_filter=rf)
            win = Window(np.zeros(144000, dtype=np.int16), 48000, 100.0)
            dets = bn.detect(win)
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0].label, "American Robin")
            self.assertEqual(dets[0].sci_name, "Turdus migratorius")
            self.assertGreater(dets[0].score, 0.8)

    def test_yamnet_groups_and_unknown_class(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmap = Path(td) / "class_map.csv"
            cmap.write_text("index,mid,display_name\n0,/m/0,Speech\n1,/m/1,Car\n2,/m/2,Fart\n", encoding="utf-8")
            cfg = YamnetConfig(
                enabled=True,
                model_path=Path(td) / "y.tflite",
                class_map_path=cmap,
                threads=1,
                groups={
                    "person": YamnetGroupConfig(classes=("Speech",), min_score=0.5, gap_seconds=10.0),
                    "fart": YamnetGroupConfig(classes=("Fart",), min_score=0.4, gap_seconds=10.0, sci_name="Flatus Maximus"),
                },
            )
            fake = _FakeInterp([15600], lambda _x, c: np.array([0.1, 0.2, 0.7 if c == 3 else 0.1], dtype=np.float32))
            yn = YamnetAnalyzer(cfg, interpreter=fake)
            win = Window(np.zeros(48000 * 3, dtype=np.int16), 48000, 100.0)
            dets = yn.detect(win)
            self.assertEqual(fake.calls, 5)
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0].label, "fart")
            self.assertEqual(dets[0].sci_name, "Flatus Maximus")
            self.assertAlmostEqual(dets[0].score, 0.7, places=5)

            bad_cfg = YamnetConfig(
                enabled=True,
                model_path=Path(td) / "y.tflite",
                class_map_path=cmap,
                threads=1,
                groups={"x": YamnetGroupConfig(classes=("NonExistentClass",), min_score=0.5, gap_seconds=5.0)},
            )
            with self.assertRaises(ValueError):
                YamnetAnalyzer(bad_cfg, interpreter=fake)
