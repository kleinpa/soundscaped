# Architecture

## Data flow

```
ffmpeg (ALSA, RTSP, or local fifo: testing hook)
  │ s16le PCM (mono, 48 kHz)
  ▼
AudioReader thread ──► RollingBuffer ──► BoundedWindowQueue (drop-oldest)
                                                │ Window (int16 + wall & monotonic ts)
                                                ▼
Main thread (consumer)
  ├─► BirdnetAnalyzer (48 kHz, 3 s, flat_sigmoid + 48-week RangeFilter)
  ├─► YamnetAnalyzer  (16 kHz via soxr, 15600-sample patches, group max)
  │         │ list[Detection(model, label, sci_name, score, gap_seconds)]
  │         ▼
  ├─► EpisodeEngine (windows decide gaps; tick() only handles outages)
  │         ├─► Store (SQLite WAL, single writer)
  │         └─► ClipManager (atomic WAV write on close + pruning)
  │
HTTP thread (ThreadingHTTPServer)
  └─► Store (short-lived PRAGMA query_only=ON connections) + Health
```

**Audio sources:** `rtsp://<url>` (TCP transport), `alsa:<device>`, or `fifo:<path>` (local testing hook used by `testrig/live_demo.py`; the writer must supply raw mono `s16le` PCM at the exact configured `audio.sample_rate`).

## Two clocks

- **Monotonic clock (`time.monotonic()`)**: drives stall detection, episode gap timeouts, max-duration close, DB write throttling, and `/healthz` ages. Immune to NTP steps on a Raspberry Pi without an RTC.
- **Wall clock (`time.time()`)**: used only for persisted `start_ts`/`end_ts` and BirdNET's calendar week lookup.

## Episode state machine

Each `(model, label)` has at most one open episode in memory:

```
  [none] ──(hit)──► [open]  (inserted immediately, new_label = first time seen)
                      │
                      ├──(hit)────────────────► [open]  (update peak/hits; write DB on new peak or write_interval)
                      ├──(gap elapsed via process(), or tick() during outage)──► [closed] (write peak WAV, prune, end_ts = last_hit_end_ts)
                      ├──(duration > max_duration)───────────► [closed]
                      ├──(SIGTERM / SIGINT shutdown)─────────► [closed]
                      └──(process crash)─────────────────────► [closed on next startup, no clip]
```

## `rev` sync contract

- There is **one SQLite writer** (the consumer thread).
- Every insert, update, clip prune, or startup recovery assigns `rev = MAX(rev) + 1` inside the same transaction.
- Clients fetch history with `GET /episodes?after_rev=0` and poll live updates with `after_rev=<previous next_rev>`, upserting rows by `id`.
