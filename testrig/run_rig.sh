#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
FIXTURE="$DIR/fixture.wav"
[[ -f "$FIXTURE" ]] || { echo "Missing $FIXTURE — run testrig/make_fixture.sh first" >&2; exit 1; }

if ! command -v mediamtx >/dev/null 2>&1; then
    echo "mediamtx not found on PATH (install single binary from https://github.com/bluenviron/mediamtx/releases)" >&2
    exit 1
fi

mediamtx >/dev/null 2>&1 &
MTX_PID=$!
trap 'kill "$MTX_PID" 2>/dev/null || true' EXIT INT TERM

sleep 1
echo "Publishing $FIXTURE to rtsp://127.0.0.1:8554/test (Ctrl-C to stop)"
ffmpeg -hide_banner -loglevel warning -re -stream_loop -1 -i "$FIXTURE" \
    -c:a aac -b:a 128k -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/test
