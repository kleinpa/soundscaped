#!/usr/bin/env python3
"""Self-contained end-to-end test: runs MediaMTX (native or single docker container) + local ffmpeg + soundscaped."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

RIG_DIR = Path(__file__).resolve().parent
API_BASE = "http://127.0.0.1:18080"
CONTAINER_NAME = "soundscaped-e2e-mediamtx"


def get_json(path: str) -> dict:
    with urlopen(f"{API_BASE}{path}", timeout=5) as resp:
        return json.loads(resp.read())


def wait_for_health(timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            get_json("/healthz")
            return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("soundscaped HTTP API did not become ready")


def _stop(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _start_mediamtx() -> subprocess.Popen[bytes]:
    if shutil.which("mediamtx"):
        return subprocess.Popen(["mediamtx"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return subprocess.Popen(
        ["docker", "run", "--rm", "--name", CONTAINER_NAME, "-p", "8554:8554", "bluenviron/mediamtx:latest"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _start_publisher(fixture: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-re", "-stream_loop", "-1", "-i", str(fixture),
            "-c:a", "aac", "-b:a", "128k",
            "-f", "rtsp", "-rtsp_transport", "tcp", "rtsp://127.0.0.1:8554/test",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> int:
    fixture = RIG_DIR / "fixture.wav"
    if not fixture.exists():
        print(f"Missing {fixture} — run testrig/make_fixture.sh first", file=sys.stderr)
        return 1

    spec = json.loads((RIG_DIR / "expected.json").read_text(encoding="utf-8"))
    expected = {(e["model"], e["label"]) for e in spec["expected"]}
    loop_s = float(spec.get("loop_seconds", 75))

    state_dir = Path("/tmp/soundscaped-testrig")
    if state_dir.exists():
        shutil.rmtree(state_dir)

    mtx = pub = daemon = None
    try:
        mtx = _start_mediamtx()
        time.sleep(2.0)
        pub = _start_publisher(fixture)
        time.sleep(1.0)
        daemon = subprocess.Popen(
            [sys.executable, "-m", "soundscaped", "--config", str(RIG_DIR / "config.toml")],
            cwd=RIG_DIR.parent,
        )

        wait_for_health()
        seen_closed: set[tuple[str, str]] = set()
        rev = 0
        deadline = time.monotonic() + 2 * loop_s

        while time.monotonic() < deadline and not expected.issubset(seen_closed):
            data = get_json(f"/episodes?after_rev={rev}&limit=100")
            rev = data["next_rev"]
            for ep in data["episodes"]:
                if ep["status"] == "closed":
                    seen_closed.add((ep["model"], ep["label"]))
                    if ep["label"] == "person":
                        assert not ep["has_clip"], "person episodes must not save clips"
            time.sleep(2.0)

        missing = expected - seen_closed
        assert not missing, f"Missing closed episodes: {missing} (seen: {seen_closed})"

        # Restart MediaMTX + publisher and verify reconnect
        before_restarts = get_json("/healthz")["ffmpeg_restarts"]
        _stop(pub)
        _stop(mtx)
        if not shutil.which("mediamtx"):
            subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)
        mtx = _start_mediamtx()
        time.sleep(2.0)
        pub = _start_publisher(fixture)

        reconnect_deadline = time.monotonic() + loop_s
        reconnected = False
        while time.monotonic() < reconnect_deadline:
            health = get_json("/healthz")
            data = get_json(f"/episodes?after_rev={rev}&limit=100")
            if health["ffmpeg_restarts"] > before_restarts and data["episodes"]:
                reconnected = True
                break
            time.sleep(2.0)

        assert reconnected, "Did not observe ffmpeg restart and new episodes after MediaMTX restart"
        print("E2E passed!")
        return 0
    finally:
        _stop(daemon)
        _stop(pub)
        _stop(mtx)
        if not shutil.which("mediamtx"):
            subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    raise SystemExit(main())
