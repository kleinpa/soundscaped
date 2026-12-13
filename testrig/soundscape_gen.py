#!/usr/bin/env python3
"""Realtime random soundscape generator with Poisson arrivals, occasional overlaps, and varying volumes."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

RATE = 48000
CHUNK_SEC = 0.1
CHUNK_SAMPLES = int(RATE * CHUNK_SEC)
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


@dataclass
class _ActiveClip:
    name: str
    audio: np.ndarray
    pos: int = 0


def _decode_pcm(path: Path) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _load_library(samples_dir: Path) -> list[tuple[str, np.ndarray, float]]:
    """Return list of (name, float32_audio, relative_weight)."""
    lib: list[tuple[str, np.ndarray, float]] = []
    for p in sorted(samples_dir.glob("*.opus")):
        name = p.stem
        weight = 1.5 if name.startswith("bird_") else (0.5 if name.startswith("fart_") else 0.7)
        lib.append((name, _decode_pcm(p), weight))

    if shutil.which("espeak-ng"):
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(
                ["espeak-ng", "-w", tmp.name, "-s", "145", "Testing random soundscape speech in Boston."],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            lib.append(("speech", _decode_pcm(Path(tmp.name)), 0.6))

    if not lib:
        raise SystemExit(f"No .opus samples found in {samples_dir}")
    return lib


def _open_sink(out: str) -> tuple[subprocess.Popen[bytes] | None, object]:
    if out == "stdout":
        return None, sys.stdout.buffer
    if out.startswith("fifo:"):
        return None, open(out[5:], "wb", buffering=0)
    if out == "speakers":
        proc = subprocess.Popen(
            ["pw-play", "--raw", "--rate", str(RATE), "--channels", "1", "--format", "s16", "-"],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        return proc, proc.stdin
    if out.startswith("rtsp://"):
        proc = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "warning",
                "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
                "-c:a", "aac", "-b:a", "128k",
                "-f", "rtsp", "-rtsp_transport", "tcp", out,
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        return proc, proc.stdin
    raise SystemExit(f"Unsupported --out '{out}' (use 'speakers', 'stdout', 'fifo:<path>', or 'rtsp://...')")


def main() -> int:
    ap = argparse.ArgumentParser(description="Realtime random soundscape generator")
    ap.add_argument("--out", default="speakers", help="Output: 'speakers' (default), 'stdout', 'fifo:<path>', or 'rtsp://...'")
    ap.add_argument("--tee-speakers", action="store_true", help="Also play audio to local speakers via pw-play")
    ap.add_argument("--rate", type=float, default=0.13, help="Mean events per second (Poisson; default 0.13 ≈ 1 every 7.7s)")
    ap.add_argument("--max-overlap", type=int, default=3, help="Maximum simultaneous clips (default 3)")
    ap.add_argument("--min-db", type=float, default=-16.0, help="Minimum clip gain in dB (default -16)")
    ap.add_argument("--max-db", type=float, default=-2.0, help="Maximum clip gain in dB (default -2)")
    ap.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = infinite)")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    lib = _load_library(SAMPLES_DIR)
    weights = [w for _, _, w in lib]
    proc, sink = _open_sink(args.out)
    tee_proc = None
    if args.tee_speakers and args.out != "speakers":
        tee_proc = subprocess.Popen(
            ["pw-play", "--raw", "--rate", str(RATE), "--channels", "1", "--format", "s16", "-"],
            stdin=subprocess.PIPE,
        )

    stop = False

    def _on_sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    active: list[_ActiveClip] = []
    # Poisson inter-arrival time; trigger first event quickly (within ~0.5s)
    next_arrival = rng.uniform(0.1, 0.6)
    elapsed = 0.0
    t0 = time.monotonic()
    chunk_idx = 0

    print(
        f"Streaming {len(lib)} sounds -> {args.out} (rate={args.rate}/s, gain={args.min_db}..{args.max_db} dB)",
        file=sys.stderr,
        flush=True,
    )

    try:
        while not stop and (args.duration <= 0 or elapsed < args.duration):
            # Trigger new sound(s) when Poisson timer expires
            if elapsed >= next_arrival:
                if len(active) < args.max_overlap:
                    name, audio, _ = rng.choices(lib, weights=weights, k=1)[0]
                    gain_db = rng.uniform(args.min_db, args.max_db)
                    gain = 10.0 ** (gain_db / 20.0)
                    active.append(_ActiveClip(name=name, audio=audio * gain))
                    ts = time.strftime("%H:%M:%S")
                    print(f"[{ts}] + {name:20s} ({gain_db:+5.1f} dB)  active={len(active)}", file=sys.stderr, flush=True)
                next_arrival = elapsed + rng.expovariate(args.rate)

            mix = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
            still_active: list[_ActiveClip] = []
            for clip in active:
                rem = len(clip.audio) - clip.pos
                n = min(CHUNK_SAMPLES, rem)
                mix[:n] += clip.audio[clip.pos : clip.pos + n]
                clip.pos += n
                if clip.pos < len(clip.audio):
                    still_active.append(clip)
            active = still_active

            # Gentle soft-clip when loud overlaps occur
            raw_bytes = (np.tanh(mix) * 32767.0).astype("<i2").tobytes()
            try:
                sink.write(raw_bytes)
                sink.flush()
            except BrokenPipeError:
                break
            if tee_proc is not None and tee_proc.stdin is not None:
                try:
                    tee_proc.stdin.write(raw_bytes)
                except BrokenPipeError:
                    tee_proc = None

            chunk_idx += 1
            elapsed = chunk_idx * CHUNK_SEC
            # Pace to realtime (important for stdout / rtsp; pw-play also paces naturally)
            sleep_s = (t0 + elapsed) - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        if proc is not None:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=3)
        elif args.out.startswith("fifo:"):
            sink.close()  # type: ignore[attr-defined]
        if tee_proc is not None:
            if tee_proc.stdin:
                tee_proc.stdin.close()
            tee_proc.wait(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
