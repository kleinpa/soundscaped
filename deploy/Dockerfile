# amd64 container image for RTSP ingestion
FROM --platform=linux/amd64 python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /opt/soundscaped

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts/fetch_models.sh ./scripts/fetch_models.sh

# Note: BirdNET v2.4 models are licensed CC BY-NC-SA 4.0 (non-commercial).
# Keep images containing bundled models private or mount models at runtime for commercial use.
RUN uv sync --frozen --no-dev \
    && chmod +x ./scripts/fetch_models.sh \
    && ./scripts/fetch_models.sh /opt/soundscaped/models

RUN useradd --system --home-dir /var/lib/soundscaped --create-home --shell /usr/sbin/nologin soundscaped \
    && mkdir -p /var/lib/soundscaped/clips \
    && chmod 0700 /var/lib/soundscaped/clips \
    && chown -R soundscaped:soundscaped /var/lib/soundscaped

USER soundscaped
ENV PATH="/opt/soundscaped/.venv/bin:${PATH}"
ENV SOUNDSCAPED_CONFIG="/etc/soundscaped/config.toml"

EXPOSE 8080
ENTRYPOINT ["soundscaped"]
