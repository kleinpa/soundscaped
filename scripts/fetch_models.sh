#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-/opt/soundscaped/models}"
mkdir -p "$DEST"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Official model sources:
# - BirdNET v2.4 archive: official URL from birdnet-team/BirdNET-Analyzer v2.4.0 (utils.py)
# - YAMNet TFLite: Google MediaPipe official float32 TFLite model
# - YAMNet class map: TensorFlow models repo (AudioSet 521 classes)
BIRDNET_ZIP_URL="https://tuc.cloud/index.php/s/886x39f5N3sdsAM/download/V2.4.zip"
YAMNET_MODEL_URL="https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
YAMNET_MAP_URL="https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"

echo "Fetching BirdNET v2.4 archive..."
curl -fsSL --retry 3 -o "$TMP/V2.4.zip" "$BIRDNET_ZIP_URL"
python3 - "$TMP/V2.4.zip" "$DEST" <<'PY'
from pathlib import Path
import sys, zipfile

wanted = {
    "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite": "birdnet.tflite",
    "BirdNET_GLOBAL_6K_V2.4_MData_Model_V2_FP16.tflite": "birdnet_meta.tflite",
    "BirdNET_GLOBAL_6K_V2.4_Labels.txt": "birdnet_labels.txt",
}
dest = Path(sys.argv[2])
found = set()
with zipfile.ZipFile(sys.argv[1]) as zf:
    for info in zf.infolist():
        base = Path(info.filename).name
        if base in wanted:
            out = dest / wanted[base]
            out.write_bytes(zf.read(info))
            found.add(base)
missing = set(wanted) - found
if missing:
    raise SystemExit(f"Missing expected files in V2.4.zip: {sorted(missing)}")
PY

fetch() {
    local url="$1"
    local out="$DEST/$2"
    echo "Fetching $2..."
    curl -fsSL --retry 3 -o "${out}.tmp" "$url"
    mv "${out}.tmp" "$out"
}

fetch "$YAMNET_MODEL_URL" "yamnet.tflite"
fetch "$YAMNET_MAP_URL"   "yamnet_class_map.csv"

echo "Verifying SHA-256 checksums..."
(
    cd "$DEST"
    sha256sum -c - <<'EOF'
55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c  birdnet.tflite
1226f23fc20362617deb09178f366111b70cf085c2c82893f2814e5acedce6c2  birdnet_meta.tflite
7399780d6743a806d79857f3dea16d8be2ecbd44b745f7e378555bdb7742e685  birdnet_labels.txt
4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf  yamnet.tflite
cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2  yamnet_class_map.csv
EOF
)
echo "Models verified and saved to $DEST (note: BirdNET models are CC BY-NC-SA 4.0)"
