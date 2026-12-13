from __future__ import annotations

from datetime import datetime, timezone
import unittest

import numpy as np

from soundscaped.analyzers.range_filter import RangeFilter, date_to_week, encode_week


class _FakeMetaInterpreter:
    def __init__(self, scores_by_call: list[list[float]]) -> None:
        self._scores = scores_by_call
        self.calls = 0
        self.last_input: np.ndarray | None = None

    def get_input_details(self):
        return [{"index": 0, "shape": np.array([1, 3])}]

    def get_output_details(self):
        return [{"index": 1, "shape": np.array([1, len(self._scores[0])])}]

    def set_tensor(self, idx: int, val: np.ndarray) -> None:
        self.last_input = val.copy()

    def invoke(self) -> None:
        self.calls += 1

    def get_tensor(self, idx: int) -> np.ndarray:
        return np.array([self._scores[self.calls - 1]], dtype=np.float32)


class TestRangeFilter(unittest.TestCase):
    def test_date_to_week_and_encode(self) -> None:
        self.assertEqual(date_to_week(datetime(2026, 1, 1, tzinfo=timezone.utc)), 1)
        self.assertEqual(date_to_week(datetime(2026, 1, 8, tzinfo=timezone.utc)), 2)
        self.assertEqual(date_to_week(datetime(2026, 12, 31, tzinfo=timezone.utc)), 48)
        self.assertAlmostEqual(encode_week(48), 2.0, places=5)
        self.assertAlmostEqual(encode_week(24), 0.0, places=5)
        self.assertEqual(encode_week(-1), -1.0)

    def test_disabled_returns_none(self) -> None:
        rf = RangeFilter(enabled=False, labels=["Robin"], lat=0.0, lon=0.0, threshold=0.03)
        self.assertIsNone(rf.allowed(datetime(2026, 5, 1, tzinfo=timezone.utc)))

    def test_caching_and_week_rollover(self) -> None:
        fake = _FakeMetaInterpreter([[0.5, 0.01], [0.01, 0.8]])
        rf = RangeFilter(
            enabled=True,
            labels=["Robin", "Owl"],
            lat=42.0,
            lon=-76.0,
            threshold=0.03,
            interpreter=fake,
        )
        d1 = datetime(2026, 1, 2, tzinfo=timezone.utc)  # week 1
        d2 = datetime(2026, 1, 5, tzinfo=timezone.utc)  # still week 1
        d3 = datetime(2026, 1, 9, tzinfo=timezone.utc)  # week 2

        self.assertEqual(rf.allowed(d1), frozenset({"Robin"}))
        self.assertEqual(rf.allowed(d2), frozenset({"Robin"}))
        self.assertEqual(fake.calls, 1)

        self.assertEqual(rf.allowed(d3), frozenset({"Owl"}))
        self.assertEqual(fake.calls, 2)
