# Raspberry Pi Deployment

Run `soundscaped` directly on a Raspberry Pi under `systemd`, ingesting from a USB/I2S ALSA microphone or an RTSP stream.

## Prerequisites

```bash
sudo apt update
sudo apt install -y ffmpeg curl pipx
pipx install uv
```

## Install

```bash
sudo useradd --system --home-dir /var/lib/soundscaped --shell /usr/sbin/nologin soundscaped
sudo usermod -aG audio soundscaped

sudo mkdir -p /opt/soundscaped /etc/soundscaped
sudo chown "$USER":"$USER" /opt/soundscaped
git clone <repo-url> /opt/soundscaped
cd /opt/soundscaped

# Use Python 3.12 if system Python lacks ai-edge-litert wheels
uv sync --python 3.12 --no-dev
./scripts/fetch_models.sh /opt/soundscaped/models
```

Verify TFLite imports cleanly:

```bash
/opt/soundscaped/.venv/bin/python -c "import ai_edge_litert.interpreter; print('ok')"
```

## Configure

Find your capture device with `arecord -l` (use `alsa:plughw:1,0` if hardware rate conversion is needed) and write `/etc/soundscaped/config.toml`:

```toml
[audio]
source = "alsa:hw:1,0"
sample_rate = 48000
window_seconds = 3.0
hop_seconds = 3.0
queue_size = 4
stall_seconds = 15

[location]
lat = 42.3601
lon = -71.0589

[birdnet]
enabled = true
model_path = "/opt/soundscaped/models/birdnet.tflite"
labels_path = "/opt/soundscaped/models/birdnet_labels.txt"
meta_model_path = "/opt/soundscaped/models/birdnet_meta.tflite"
threads = 2
min_confidence = 0.65
range_filter = true
range_threshold = 0.08
gap_seconds = 10

[yamnet]
enabled = true
model_path = "/opt/soundscaped/models/yamnet.tflite"
class_map_path = "/opt/soundscaped/models/yamnet_class_map.csv"
threads = 1

[yamnet.groups.person]
classes = ["Speech", "Conversation", "Child speech, kid speaking", "Laughter"]
min_score = 0.6
gap_seconds = 10

[yamnet.groups.aircraft]
classes = ["Fixed-wing aircraft, airplane"]
min_score = 0.55
gap_seconds = 30

[yamnet.groups.helicopter]
classes = ["Helicopter"]
min_score = 0.55
gap_seconds = 30

[yamnet.groups.car]
classes = ["Car", "Car passing by", "Vehicle horn, car horn, honking"]
min_score = 0.75
gap_seconds = 10

[yamnet.groups.siren]
classes = ["Siren", "Emergency vehicle", "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)", "Civil defense siren"]
min_score = 0.48
gap_seconds = 15

[yamnet.groups.dog]
classes = ["Dog", "Bark", "Howl", "Whimper (dog)", "Canidae, dogs, wolves"]
min_score = 0.6
gap_seconds = 15

[yamnet.groups.frog]
classes = ["Frog", "Croak"]
min_score = 0.6
gap_seconds = 30

[yamnet.groups.insect]
classes = ["Insect", "Cricket", "Bee, wasp, etc."]
min_score = 0.6
gap_seconds = 30

[yamnet.groups.thunder]
classes = ["Thunder"]
min_score = 0.85
gap_seconds = 30

[yamnet.groups.rain]
classes = ["Rain", "Raindrop", "Rain on surface"]
min_score = 0.6
gap_seconds = 60

[yamnet.groups.bell]
classes = ["Church bell", "Wind chime"]
min_score = 0.6
gap_seconds = 15

[yamnet.groups.fart]
classes = ["Fart"]
min_score = 0.55
gap_seconds = 10
sci_name = "Flatus Maximus"

[episodes]
max_duration_seconds = 600
write_interval_seconds = 10

[clips]
enabled = true
dir = "/var/lib/soundscaped/clips"
max_bytes = 1073741824
min_free_bytes = 536870912
# Set skip_labels = [] to record "person" (speech) clips for detection tuning/analysis.
skip_labels = ["person"]

[store]
db_path = "/var/lib/soundscaped/soundscaped.db"

[api]
bind = "127.0.0.1:8080"
serve_clips = true
health_stale_seconds = 30

[log]
level = "info"
```

Keep `hop_seconds = 3.0` (`== window_seconds`) until you verify `last_inference_ms` in `/healthz` is well under `hop_seconds * 1000`.

## Enable service

Raspberry Pi boards have no hardware RTC, so enable `systemd-time-wait-sync` to ensure `time-sync.target` waits for NTP before `soundscaped` starts:

```bash
sudo systemctl enable --now systemd-time-wait-sync.service
sudo cp /opt/soundscaped/deploy/soundscaped.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now soundscaped
sudo systemctl status soundscaped
```

Check health and logs:

```bash
curl -s http://127.0.0.1:8080/healthz
journalctl -u soundscaped -f
```
