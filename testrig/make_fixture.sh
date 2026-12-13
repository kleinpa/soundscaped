#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
SAMPLES="$DIR/samples"
OUT="$DIR/fixture.wav"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Generate ~4 s of speech via espeak-ng
espeak-ng -w "$TMP/speech_raw.wav" -s 145 \
    "Testing soundscaped speech detection in Boston. One, two, three, four, five."

# 6-second silence separator (more natural spacing; multiple of 3s window)
ffmpeg -hide_banner -loglevel error -y -f lavfi -i anullsrc=r=48000:cl=mono -t 6 -c:a pcm_s16le "$TMP/silence.wav"

# Format: "filename:gain_db" — varying playback volumes from quiet (-14 dB) to loud (-2 dB)
ITEMS=(
    "bird_chickadee.opus:-3dB"
    "bird_cardinal.opus:-10dB"
    "helicopter.opus:-6dB"
    "bird_blue_jay.opus:-14dB"
    "bird_robin.opus:-2dB"
    "bird_downy_woodpecker.opus:-6dB"
    "fart_1.opus:-8dB"
    "bird_mourning_dove.opus:-12dB"
    "bird_crow.opus:-5dB"
    "bird_canada_goose.opus:-7dB"
    "plane.opus:-4dB"
    "bird_song_sparrow.opus:-6dB"
    "bird_rw_blackbird.opus:-10dB"
    "bird_titmouse.opus:-4dB"
    "fart_2.opus:-12dB"
    "bird_nuthatch.opus:-4dB"
    "bird_house_finch.opus:-2dB"
    "bird_junco.opus:-4dB"
)

CONCAT="$TMP/concat.txt"
: > "$CONCAT"
echo "file '$TMP/silence.wav'" >> "$CONCAT"

i=0
for entry in "${ITEMS[@]}"; do
    file="${entry%%:*}"
    gain="${entry##*:}"
    src="$SAMPLES/$file"
    [[ -f "$src" ]] || { echo "Missing $src" >&2; exit 1; }
    out_wav="$TMP/clip_${i}.wav"
    ffmpeg -hide_banner -loglevel error -y -i "$src" \
        -ac 1 -ar 48000 -af "volume=${gain},apad=whole_dur=6" -t 6 -c:a pcm_s16le "$out_wav"
    echo "file '$out_wav'" >> "$CONCAT"
    echo "file '$TMP/silence.wav'" >> "$CONCAT"
    i=$((i + 1))
done

# Add speech at -9 dB
ffmpeg -hide_banner -loglevel error -y -i "$TMP/speech_raw.wav" \
    -ac 1 -ar 48000 -af "volume=-9dB" -c:a pcm_s16le "$TMP/speech.wav"
echo "file '$TMP/speech.wav'" >> "$CONCAT"
echo "file '$TMP/silence.wav'" >> "$CONCAT"

ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$CONCAT" -c:a pcm_s16le "$OUT"
dur="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT")"
echo "Built $OUT (${dur} s, $((i + 1)) clips at varying volumes)"
