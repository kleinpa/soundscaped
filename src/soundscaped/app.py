from __future__ import annotations

import logging
from pathlib import Path
import queue
import signal
import threading
import time
import wave

import numpy as np

from soundscaped.analyzers import Analyzer, Detection
from soundscaped.analyzers.birdnet import BirdnetAnalyzer
from soundscaped.analyzers.yamnet import YamnetAnalyzer
from soundscaped.api import SoundscapedHTTPServer
from soundscaped.audio import AudioReader, BoundedWindowQueue, Window
from soundscaped.clips import ClipManager
from soundscaped.config import Config
from soundscaped.episodes import EpisodeEngine
from soundscaped.health import Health
from soundscaped.store import Store

log = logging.getLogger(__name__)


def build_analyzers(cfg: Config) -> list[Analyzer]:
    analyzers: list[Analyzer] = []
    if cfg.birdnet.enabled:
        analyzers.append(BirdnetAnalyzer(cfg.birdnet, cfg.location))
    if cfg.yamnet.enabled:
        analyzers.append(YamnetAnalyzer(cfg.yamnet))
    return analyzers


def _run_analyzers(analyzers: list[Analyzer], window: Window) -> tuple[list[Detection], float]:
    t0 = time.monotonic()
    detections: list[Detection] = []
    for analyzer in analyzers:
        detections.extend(analyzer.detect(window))
    return detections, (time.monotonic() - t0) * 1000.0


def _process_window(
    analyzers: list[Analyzer],
    engine: EpisodeEngine,
    health: Health,
    window: Window,
    warn_ms: float,
    hop_seconds: float,
) -> None:
    try:
        detections, elapsed_ms = _run_analyzers(analyzers, window)
        health.mark_processed(elapsed_ms)
        if elapsed_ms > warn_ms:
            log.warning("Inference took %.1f ms (>70%% of %.1fs hop)", elapsed_ms, hop_seconds)
        engine.process(window, detections)
    except Exception:
        log.exception("Failed to process audio window; continuing")


def _run_loop(
    stop_event: threading.Event,
    win_queue: BoundedWindowQueue,
    analyzers: list[Analyzer],
    engine: EpisodeEngine,
    health: Health,
    hop_seconds: float,
) -> None:
    warn_ms = hop_seconds * 700.0
    while not stop_event.is_set():
        try:
            win = win_queue.get(timeout=0.5)
        except queue.Empty:
            try:
                engine.tick(time.monotonic(), overdue_after=hop_seconds + 1.0)
            except Exception:
                log.exception("Failed during episode tick; continuing")
            continue
        _process_window(analyzers, engine, health, win, warn_ms, hop_seconds)


def _shutdown(
    stop_event: threading.Event,
    reader: AudioReader,
    win_queue: BoundedWindowQueue,
    analyzers: list[Analyzer],
    engine: EpisodeEngine,
    health: Health,
    server: SoundscapedHTTPServer,
    store: Store,
    hop_seconds: float,
) -> None:
    stop_event.set()
    reader.terminate_subprocess()
    reader.join(timeout=5.0)
    warn_ms = hop_seconds * 700.0
    while True:
        try:
            win = win_queue.get_nowait()
        except queue.Empty:
            break
        _process_window(analyzers, engine, health, win, warn_ms, hop_seconds)
    engine.close_all()
    server.shutdown()
    server.server_close()
    store.close()
    log.info("Shutdown complete")


def run_daemon(cfg: Config) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log.level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    store = Store(cfg.store.db_path)
    recovered = store.recover_open_episodes()
    if recovered:
        log.info("Recovered %d open episode(s) from previous run", recovered)

    clips = ClipManager(cfg.clips)
    engine = EpisodeEngine(
        store,
        clips,
        max_duration_seconds=cfg.episodes.max_duration_seconds,
        write_interval_seconds=cfg.episodes.write_interval_seconds,
        pad_windows=cfg.clips.pad_windows,
    )
    analyzers = build_analyzers(cfg)
    log.info("Loaded analyzers: %s", [a.name for a in analyzers] or "none")

    stop_event = threading.Event()
    health = Health(queue_depth_fn=lambda: win_queue.qsize())
    win_queue = BoundedWindowQueue(cfg.audio.queue_size, on_drop=health.inc_dropped)

    server = SoundscapedHTTPServer(cfg.api, store, health, clips.directory)
    threading.Thread(target=server.serve_forever, name="http-api", daemon=True).start()
    log.info("HTTP API listening on %s", cfg.api.bind)

    reader = AudioReader(cfg.audio, win_queue, health, stop_event)
    reader.start()

    def _on_signal(signum: int, _frame: object) -> None:
        log.info("Received signal %d; shutting down", signum)
        stop_event.set()
        reader.terminate_subprocess()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        _run_loop(stop_event, win_queue, analyzers, engine, health, cfg.audio.hop_seconds)
    finally:
        _shutdown(stop_event, reader, win_queue, analyzers, engine, health, server, store, cfg.audio.hop_seconds)


def run_probe(cfg: Config, wav_path: Path) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log.level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    analyzers = build_analyzers(cfg)
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Only 16-bit PCM WAV files are supported (got {wf.getsampwidth() * 8}-bit)")
        rate = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    pcm = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)

    win_n = round(cfg.audio.window_seconds * rate)
    hop_n = round(cfg.audio.hop_seconds * rate)
    base_ts = time.time()

    offset = 0
    while offset < len(pcm):
        chunk = pcm[offset : offset + win_n]
        if len(chunk) < win_n:
            padded = np.zeros(win_n, dtype=np.int16)
            padded[: len(chunk)] = chunk
            chunk = padded
        t_start = offset / rate
        t_end = (offset + win_n) / rate
        win = Window(chunk, rate, base_ts + t_end)
        detections, elapsed_ms = _run_analyzers(analyzers, win)
        print(f"[{t_start:6.1f}s - {t_end:6.1f}s] ({elapsed_ms:.1f} ms)")
        for d in detections:
            sci = f" ({d.sci_name})" if d.sci_name else ""
            print(f"  {d.model:8s} {d.score:.3f}  {d.label}{sci}")
        if offset + win_n >= len(pcm):
            break
        offset += hop_n
