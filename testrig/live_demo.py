#!/usr/bin/env python3
"""Run the full soundscaped server against soundscape_gen.py and stream live detections to stdout."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

RIG_DIR = Path(__file__).resolve().parent
REPO_DIR = RIG_DIR.parent


def _stop(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full soundscaped daemon against realtime random soundscape")
    ap.add_argument("--port", type=int, default=18080, help="HTTP API port (default 18080)")
    ap.add_argument("--rate", type=float, default=0.13, help="Mean events/sec (default 0.13)")
    ap.add_argument("--speakers", action="store_true", help="Also play the generated soundscape to your speakers")
    ap.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = run until Ctrl-C)")
    ap.add_argument("--no-range-filter", action="store_true", help="Disable BirdNET Boston range filter")
    args = ap.parse_args()

    work = Path("/tmp/soundscaped-demo")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    fifo_path = work / "audio.pcm"
    os.mkfifo(fifo_path)

    base_cfg = (RIG_DIR / "config.toml").read_text(encoding="utf-8")
    demo_cfg = (
        base_cfg
        .replace('source = "rtsp://127.0.0.1:8554/test"', f'source = "fifo:{fifo_path}"')
        .replace('bind = "127.0.0.1:18080"', f'bind = "127.0.0.1:{args.port}"')
        .replace("/tmp/soundscaped-testrig", str(work))
    )
    if args.no_range_filter:
        demo_cfg = demo_cfg.replace("range_filter = true", "range_filter = false")
    cfg_path = work / "config.toml"
    cfg_path.write_text(demo_cfg, encoding="utf-8")

    api = f"http://127.0.0.1:{args.port}"
    print(f"API endpoints:\n  {api}/episodes?after_rev=0\n  {api}/labels\n  {api}/healthz\n  {api}/clips/<id>\n", flush=True)

    stop = False

    def _on_sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    daemon = gen = None
    try:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "soundscaped", "--config", str(cfg_path)],
            cwd=REPO_DIR,
        )
        gen_cmd = [
            sys.executable, str(RIG_DIR / "soundscape_gen.py"),
            "--out", f"fifo:{fifo_path}",
            "--rate", str(args.rate),
        ]
        if args.speakers:
            gen_cmd.append("--tee-speakers")
        if args.duration > 0:
            gen_cmd += ["--duration", str(args.duration)]
        gen = subprocess.Popen(gen_cmd, cwd=REPO_DIR)

        # Wait for HTTP API
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not stop:
            try:
                urlopen(f"{api}/livez", timeout=1).read()
                break
            except Exception:
                time.sleep(0.25)

        rev = 0
        t0 = time.monotonic()
        while not stop:
            if args.duration > 0 and (time.monotonic() - t0) >= args.duration + 4:
                break
            try:
                data = json.loads(urlopen(f"{api}/episodes?after_rev={rev}&limit=100", timeout=2).read())
            except Exception:
                time.sleep(0.5)
                continue
            rev = data["next_rev"]
            for ep in data["episodes"]:
                ts = time.strftime("%H:%M:%S")
                tag = "NEW " if ep["new_label"] and ep["status"] == "open" else "    "
                clip = f"  clip={api}/clips/{ep['id']}" if ep["has_clip"] else ""
                print(
                    f"[{ts}] {tag}{ep['status'].upper():6s} #{ep['id']:<3d} "
                    f"{ep['model']:7s} {ep['label']:24s} peak={ep['peak_score']:.2f} hits={ep['hits']}{clip}",
                    flush=True,
                )
            time.sleep(0.5)
    finally:
        _stop(gen)
        _stop(daemon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
