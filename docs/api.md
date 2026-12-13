# HTTP API

All endpoints return `application/json` except `/clips/<episode_id>` (`audio/wav`). No authentication is built in.

## CORS & privacy

Set optional `api.cors_origins = ["http://localhost:5173"]` (or `["*"]`) in `config.toml` to emit `Access-Control-Allow-Origin` on `GET` responses for browser clients. Plain `GET` requests without custom headers do not trigger preflight `OPTIONS` requests.

Because clips may contain background speech, keep `api.bind = "127.0.0.1:8080"` on a LAN and tunnel with `ssh -L 8080:127.0.0.1:8080 pi` rather than binding `0.0.0.0` unless your network is trusted.

## `GET /`

API index for discovery:

```json
{"api_version": 1, "endpoints": ["/episodes", "/labels", "/clips/<id>", "/healthz", "/livez"]}
```

## `GET /episodes`

Supports both **incremental sync** (`order=asc`, `after_rev=<last>`) and **stateless "latest N"** queries (`order=desc&limit=10`).

**Query parameters:**

| Name | Default | Description |
| --- | --- | --- |
| `after_rev` | `0` | Return episodes with `rev > after_rev` (`order=asc` only; returns `400` if combined with `order=desc`). |
| `limit` | `100` | Maximum episodes to return (`1..1000`). |
| `order` | `asc` | `asc` sorts by `rev ASC` (incremental sync); `desc` sorts by `end_ts DESC, id DESC` (latest-N snapshot). |
| `status` | *(any)* | Optional filter: `open` or `closed`. |
| `since` | *(none)* | Optional Unix epoch seconds (UTC); only return episodes with `end_ts >= since`. |

**Response (`200 OK`):**

```json
{
  "episodes": [
    {
      "id": 42,
      "rev": 87,
      "model": "birdnet",
      "label": "American Robin",
      "sci_name": "Turdus migratorius",
      "start_ts": 1734112200.0,
      "end_ts": 1734112212.0,
      "peak_score": 0.91,
      "hits": 4,
      "status": "closed",
      "new_label": true,
      "has_clip": true
    }
  ],
  "next_rev": 87,
  "max_rev": 87
}
```

**Client notes:**
- **Timestamps** (`start_ts`, `end_ts`) are Unix epoch seconds in UTC. `start_ts` is the start of the first window; an open episode's `end_ts` may lag by up to `episodes.write_interval_seconds`.
- **`hits`** is the number of 3-second windows that matched (not a count of individual calls).
- **`peak_score`** values from `birdnet` and `yamnet` are on different scales and should not be compared or sorted together.
- **Database reset detection**: if `max_rev < after_rev`, the database was reset and the client should resync from `after_rev=0`.
- **Polling open episodes**: do not poll incrementally with `status=open` (closures leave the filtered stream). Either sync without `status` and upsert by `id`, or fetch a stateless snapshot with `/episodes?order=desc&limit=20&status=open`.

## `GET /labels`

Aggregated summary per `(model, label)`, ordered by `last_seen` descending.

**Query parameters:**

| Name | Default | Description |
| --- | --- | --- |
| `limit` | *(all)* | Optional maximum labels to return (`1..1000`). |
| `since` | *(none)* | Optional Unix epoch seconds (UTC); aggregate only episodes with `end_ts >= since`. |
| `model` | *(any)* | Optional filter: `birdnet` or `yamnet`. |

**Response (`200 OK`):**

```json
{
  "labels": [
    {
      "model": "birdnet",
      "label": "American Robin",
      "sci_name": "Turdus migratorius",
      "episodes": 12,
      "first_seen": 1734000000.0,
      "last_seen": 1734112212.0,
      "peak_score": 0.94,
      "last_episode_id": 42
    }
  ]
}
```

`last_episode_id` is the most recent episode id in the filtered range.

## `GET /clips/<episode_id>`

Returns the mono 16-bit PCM WAV for the episode's peak window (padded by optional `clips.pad_windows` windows on each side, default `1` → up to 9 s; `Content-Type: audio/wav`, `Cache-Control: public, max-age=31536000, immutable`).

- Looks up the filename strictly by integer `episode_id` in SQLite (never constructs paths from user input).
- Returns `404` if the episode has no clip, the file is missing, or `api.serve_clips = false`.

## `GET /healthz`

Readiness check returning runtime health metrics. Status is `200 OK` when both `audio_age_seconds <= api.health_stale_seconds` and `inference_age_seconds <= api.health_stale_seconds`, and `503 Service Unavailable` otherwise.

```json
{
  "audio_age_seconds": 0.42,
  "inference_age_seconds": 1.15,
  "queue_depth": 0,
  "dropped_windows": 0,
  "last_inference_ms": 68.4,
  "ffmpeg_restarts": 0,
  "uptime_seconds": 3612.5
}
```

## `GET /livez`

Process liveness check for Kubernetes. Always returns `200 OK` (`{"ok":true}`) while the HTTP server is responsive, so upstream RTSP outages do not trigger restart loops.

## `GET /metrics`

Prometheus exposition format via `prometheus_client`:
- **Inference histogram**: `soundscaped_inference_seconds_{bucket,sum,count}` (gives p50/p95/p99 and mean latency) + `soundscaped_last_inference_seconds`.
- **Runtime**: `soundscaped_audio_age_seconds`, `soundscaped_inference_age_seconds`, `soundscaped_queue_depth`, `soundscaped_dropped_windows_total`, `soundscaped_ffmpeg_restarts_total`, `soundscaped_clips_bytes`, plus standard `process_*` CPU/memory/start-time/FD metrics.
- **Per-label**: `soundscaped_episodes_total{model,label}` and `soundscaped_label_last_seen_timestamp_seconds{model,label}`.
