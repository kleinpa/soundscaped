from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

LOG_LEVELS = frozenset({"debug", "info", "warning", "error", "critical"})


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed, or out of range."""


@dataclass(frozen=True)
class AudioConfig:
    source: str
    sample_rate: int
    window_seconds: float
    hop_seconds: float
    queue_size: int
    stall_seconds: float


@dataclass(frozen=True)
class LocationConfig:
    lat: float
    lon: float


@dataclass(frozen=True)
class BirdnetConfig:
    enabled: bool
    model_path: Path
    labels_path: Path
    meta_model_path: Path
    threads: int
    min_confidence: float
    range_filter: bool
    range_threshold: float
    gap_seconds: float


@dataclass(frozen=True)
class YamnetGroupConfig:
    classes: tuple[str, ...]
    min_score: float
    gap_seconds: float
    sci_name: str | None = None


@dataclass(frozen=True)
class YamnetConfig:
    enabled: bool
    model_path: Path
    class_map_path: Path
    threads: int
    groups: dict[str, YamnetGroupConfig]


@dataclass(frozen=True)
class EpisodesConfig:
    max_duration_seconds: float
    write_interval_seconds: float


@dataclass(frozen=True)
class ClipsConfig:
    enabled: bool
    dir: Path
    max_bytes: int
    min_free_bytes: int
    skip_labels: frozenset[str]
    pad_windows: int = 1


@dataclass(frozen=True)
class StoreConfig:
    db_path: Path


@dataclass(frozen=True)
class ApiConfig:
    bind: str
    serve_clips: bool
    health_stale_seconds: float
    cors_origins: tuple[str, ...] = ()

    @property
    def host_port(self) -> tuple[str, int]:
        host, port_s = self.bind.rsplit(":", 1)
        return host.strip("[]"), int(port_s)


@dataclass(frozen=True)
class LogConfig:
    level: str


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    location: LocationConfig
    birdnet: BirdnetConfig
    yamnet: YamnetConfig
    episodes: EpisodesConfig
    clips: ClipsConfig
    store: StoreConfig
    api: ApiConfig
    log: LogConfig


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _req_table(data: dict[str, Any], key: str) -> dict[str, Any]:
    val = data.get(key)
    _check(isinstance(val, dict), f"Missing or invalid section [{key}]")
    return val  # type: ignore[return-value]


def _coerce(val: Any, typ: type, key: str) -> Any:
    if typ is bool:
        _check(isinstance(val, bool), f"{key} must be a boolean")
        return val
    if typ is int:
        _check(isinstance(val, int) and not isinstance(val, bool), f"{key} must be an integer")
        return val
    if typ is float:
        _check(isinstance(val, (int, float)) and not isinstance(val, bool), f"{key} must be a number")
        return float(val)
    if typ is str:
        _check(isinstance(val, str), f"{key} must be a string")
        return val
    if typ is Path:
        _check(isinstance(val, str) and len(val) > 0, f"{key} must be a non-empty path string")
        return Path(val)
    if typ in (frozenset, tuple):
        _check(isinstance(val, list) and all(isinstance(x, str) for x in val), f"{key} must be a list of strings")
        return typ(val)
    raise ConfigError(f"Unsupported type {typ} for {key}")


def _parse_fields(raw: dict[str, Any], section: str, spec: dict[str, type]) -> dict[str, Any]:
    unknown = set(raw) - set(spec)
    _check(not unknown, f"Unknown keys in [{section}]: {', '.join(sorted(unknown))}")
    out: dict[str, Any] = {}
    for name, typ in spec.items():
        _check(name in raw, f"Missing required key '{name}' in [{section}]")
        out[name] = _coerce(raw[name], typ, f"{section}.{name}")
    return out


def load_config(path: str | Path) -> Config:
    p = Path(path)
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Cannot read config file {p}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {p}: {exc}") from exc

    known = {"audio", "location", "birdnet", "yamnet", "episodes", "clips", "store", "api", "log"}
    unknown_top = set(raw) - known
    _check(not unknown_top, f"Unknown top-level sections: {', '.join(sorted(unknown_top))}")

    audio = AudioConfig(**_parse_fields(_req_table(raw, "audio"), "audio", {
        "source": str, "sample_rate": int, "window_seconds": float,
        "hop_seconds": float, "queue_size": int, "stall_seconds": float,
    }))
    _check(
        audio.source.startswith("rtsp://")
        or (audio.source.startswith("alsa:") and len(audio.source) > 5)
        or (audio.source.startswith("fifo:") and len(audio.source) > 5),
        "audio.source must start with 'rtsp://', 'alsa:<device>', or 'fifo:<path>'",
    )
    _check(audio.sample_rate > 0 and audio.sample_rate % 16000 == 0, "audio.sample_rate must be a positive multiple of 16000")
    _check(audio.window_seconds > 0, "audio.window_seconds must be > 0")
    _check(0 < audio.hop_seconds <= audio.window_seconds, "audio.hop_seconds must satisfy 0 < hop_seconds <= window_seconds")
    _check(audio.queue_size >= 1, "audio.queue_size must be >= 1")
    _check(audio.stall_seconds > 0, "audio.stall_seconds must be > 0")

    location = LocationConfig(**_parse_fields(_req_table(raw, "location"), "location", {"lat": float, "lon": float}))
    _check(-90.0 <= location.lat <= 90.0, "location.lat must be in [-90, 90]")
    _check(-180.0 <= location.lon <= 180.0, "location.lon must be in [-180, 180]")

    birdnet = BirdnetConfig(**_parse_fields(_req_table(raw, "birdnet"), "birdnet", {
        "enabled": bool, "model_path": Path, "labels_path": Path, "meta_model_path": Path,
        "threads": int, "min_confidence": float, "range_filter": bool,
        "range_threshold": float, "gap_seconds": float,
    }))
    _check(birdnet.threads >= 1, "birdnet.threads must be >= 1")
    _check(0.0 <= birdnet.min_confidence <= 1.0, "birdnet.min_confidence must be in [0, 1]")
    _check(0.0 <= birdnet.range_threshold <= 1.0, "birdnet.range_threshold must be in [0, 1]")
    _check(birdnet.gap_seconds >= 0, "birdnet.gap_seconds must be >= 0")
    if birdnet.enabled:
        _check(audio.window_seconds == 3.0, "audio.window_seconds must be 3.0 when BirdNET is enabled")

    yam_raw = _req_table(raw, "yamnet")
    groups_raw = yam_raw.get("groups", {})
    _check(isinstance(groups_raw, dict), "yamnet.groups must be a table")
    groups: dict[str, YamnetGroupConfig] = {}
    for gname, gdata in groups_raw.items():
        _check(isinstance(gdata, dict), f"yamnet.groups.{gname} must be a table")
        gkw = _parse_fields(
            {k: v for k, v in gdata.items() if k != "sci_name"},
            f"yamnet.groups.{gname}",
            {"classes": tuple, "min_score": float, "gap_seconds": float},
        )
        sci_name = _coerce(gdata["sci_name"], str, f"yamnet.groups.{gname}.sci_name") if "sci_name" in gdata else None
        grp = YamnetGroupConfig(**gkw, sci_name=sci_name)
        _check(len(grp.classes) > 0, f"yamnet.groups.{gname}.classes must not be empty")
        _check(0.0 <= grp.min_score <= 1.0, f"yamnet.groups.{gname}.min_score must be in [0, 1]")
        _check(grp.gap_seconds >= 0, f"yamnet.groups.{gname}.gap_seconds must be >= 0")
        groups[gname] = grp

    yam_kw = _parse_fields({k: v for k, v in yam_raw.items() if k != "groups"}, "yamnet", {
        "enabled": bool, "model_path": Path, "class_map_path": Path, "threads": int,
    })
    yamnet = YamnetConfig(**yam_kw, groups=groups)
    _check(yamnet.threads >= 1, "yamnet.threads must be >= 1")

    episodes = EpisodesConfig(**_parse_fields(_req_table(raw, "episodes"), "episodes", {
        "max_duration_seconds": float, "write_interval_seconds": float,
    }))
    _check(episodes.max_duration_seconds > 0, "episodes.max_duration_seconds must be > 0")
    _check(episodes.write_interval_seconds >= 0, "episodes.write_interval_seconds must be >= 0")

    clips_raw = _req_table(raw, "clips")
    clips_kw = _parse_fields(
        {k: v for k, v in clips_raw.items() if k != "pad_windows"},
        "clips",
        {"enabled": bool, "dir": Path, "max_bytes": int, "min_free_bytes": int, "skip_labels": frozenset},
    )
    pad_windows = _coerce(clips_raw["pad_windows"], int, "clips.pad_windows") if "pad_windows" in clips_raw else 1
    clips = ClipsConfig(**clips_kw, pad_windows=pad_windows)
    _check(clips.max_bytes >= 0, "clips.max_bytes must be >= 0")
    _check(clips.min_free_bytes >= 0, "clips.min_free_bytes must be >= 0")
    _check(clips.pad_windows >= 0, "clips.pad_windows must be >= 0")

    store = StoreConfig(**_parse_fields(_req_table(raw, "store"), "store", {"db_path": Path}))

    api_raw = _req_table(raw, "api")
    api_kw = _parse_fields(
        {k: v for k, v in api_raw.items() if k != "cors_origins"},
        "api",
        {"bind": str, "serve_clips": bool, "health_stale_seconds": float},
    )
    cors_origins = _coerce(api_raw["cors_origins"], tuple, "api.cors_origins") if "cors_origins" in api_raw else ()
    api = ApiConfig(**api_kw, cors_origins=cors_origins)
    _check(":" in api.bind, "api.bind must be in 'host:port' format")
    try:
        _, port = api.host_port
    except ValueError as exc:
        raise ConfigError(f"Invalid port in api.bind '{api.bind}'") from exc
    _check(1 <= port <= 65535, "api.bind port must be in 1..65535")
    _check(api.health_stale_seconds > 0, "api.health_stale_seconds must be > 0")

    log_cfg = LogConfig(**_parse_fields(_req_table(raw, "log"), "log", {"level": str}))
    _check(log_cfg.level.lower() in LOG_LEVELS, f"log.level must be one of {sorted(LOG_LEVELS)}")

    return Config(
        audio=audio, location=location, birdnet=birdnet, yamnet=yamnet,
        episodes=episodes, clips=clips, store=store, api=api,
        log=LogConfig(level=log_cfg.level.lower()),
    )
