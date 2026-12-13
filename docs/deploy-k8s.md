# Kubernetes Deployment

Run `soundscaped` on an `amd64` cluster ingesting audio over RTSP.

## Build image

The image fetches BirdNET and YAMNet models at build time and runs as a non-root user:

```bash
docker build -f deploy/Dockerfile -t ghcr.io/your-org/soundscaped:latest .
docker push ghcr.io/your-org/soundscaped:latest
```

## Manifests

Example manifests live in `deploy/k8s/`:

- `configmap.yaml`: full TOML configuration mounted at `/etc/soundscaped/config.toml` (`SOUNDSCAPED_CONFIG`). Binds `0.0.0.0:8080`. Update `audio.source`, `location.lat`, and `location.lon`.
- `pvc.yaml`: `ReadWriteOnce` volume for the SQLite database and WAV clips.
  - **Do not use NFS.** SQLite WAL mode relies on POSIX shared-memory locking (`-shm`), which breaks or corrupts on NFS. Use block/local storage (`local-path`, Longhorn, EBS, GCE PD, etc.).
- `deployment.yaml`: single-replica `Deployment` with `strategy: Recreate` (SQLite is single-writer and the PVC is RWO), a `Service` on port `8080`, a `livenessProbe` on `/livez`, and a `readinessProbe` on `/healthz`. Prometheus metrics are served at `GET /metrics` on port `8080`.

> **License note:** BirdNET v2.4 models are CC BY-NC-SA 4.0 (non-commercial). Keep images with bundled models private, or mount models at runtime if deploying commercially.

## Apply

```bash
kubectl apply -f deploy/k8s/configmap.yaml
kubectl apply -f deploy/k8s/pvc.yaml
kubectl apply -f deploy/k8s/deployment.yaml
```

Verify rollout and health:

```bash
kubectl rollout status deployment/soundscaped
kubectl port-forward svc/soundscaped 8080:8080
curl -s http://127.0.0.1:8080/healthz
```
