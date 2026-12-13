# soundscaped

Headless audio classification daemon that reads PCM from an `ffmpeg` source (ALSA or RTSP), runs BirdNET v2.4 and YAMNet TFLite models, groups detections into episodes in SQLite, saves WAV clips, and serves a minimal HTTP JSON API.

## Quick start

```bash
uv sync
./scripts/fetch_models.sh ./models
soundscaped --config /path/to/config.toml
```

Run analyzers over a local WAV without touching the database or writing clips:

```bash
soundscaped probe sample.wav --config /path/to/config.toml
```

## Documentation

- [Architecture](docs/architecture.md)
- [HTTP API reference](docs/api.md)
- [Raspberry Pi deployment](docs/deploy-pi.md)
- [Kubernetes deployment](docs/deploy-k8s.md)

## Notes

- **Python version**: `ai-edge-litert` wheels target Python `<3.13`; on hosts with newer system Python, let `uv` manage Python 3.12 (`uv sync --python 3.12`).
- **Model URLs**: `scripts/fetch_models.sh` pulls BirdNET v2.4 FP32/Meta/Labels from the official `birdnet-team/BirdNET-Analyzer` v2.4.0 archive (`tuc.cloud`), YAMNet float32 TFLite from `storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite`, and `yamnet_class_map.csv` from `tensorflow/models`.
