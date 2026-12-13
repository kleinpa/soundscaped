from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from soundscaped.app import run_daemon, run_probe
from soundscaped.config import ConfigError, load_config


def _resolve_config_path(arg: str | None) -> Path:
    path = arg or os.environ.get("SOUNDSCAPED_CONFIG")
    if not path:
        raise ConfigError("Config path required via --config or SOUNDSCAPED_CONFIG")
    return Path(path)


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="soundscaped", description="Headless audio classification daemon")
    parser.add_argument("--config", "-c", help="Path to TOML config file (or set SOUNDSCAPED_CONFIG)")

    if args_list and args_list[0] == "probe":
        probe_p = argparse.ArgumentParser(prog="soundscaped probe", description="Run analyzers over a WAV file")
        probe_p.add_argument("wav", type=Path, help="Input 16-bit PCM WAV file")
        probe_p.add_argument("--config", "-c", help="Path to TOML config file (or set SOUNDSCAPED_CONFIG)")
        ns = probe_p.parse_args(args_list[1:])
        try:
            cfg = load_config(_resolve_config_path(ns.config))
            run_probe(cfg, ns.wav)
        except (ConfigError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    ns = parser.parse_args(args_list)
    try:
        cfg = load_config(_resolve_config_path(ns.config))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    run_daemon(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
