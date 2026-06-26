# SANA-Sprint Docker API Server

OpenAI-compatible image generation API serving [SANA-Sprint](https://github.com/NVlabs/SANA) (1.6B) via FastAPI.

## Requirements

- Docker + Docker Compose
- NVIDIA GPU driver >= 550 (CUDA 12.4)
- NVIDIA Container Toolkit
- ~12 GB VRAM (L40S, A100, RTX 4090, etc.)
- ~20 GB disk for model files

## Step 1 — Install NVIDIA Container Toolkit

Skip if already installed (`docker run --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` works).

```bash
# Ubuntu/Debian
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Step 2 — Clone this repo

```bash
git clone <this-repo-url> sana-docker
cd sana-docker
```

## Step 3 — Pre-download the model (recommended)

Downloads ~17 GB to `./models/sana-sprint` on the host. The container mounts this folder — no re-download on restart.

```bash
pip install huggingface-hub

huggingface-cli download \
  Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers \
  --local-dir ./models/sana-sprint
```

> **Skip this step** to let the container auto-download on first start (requires internet access inside the container). First startup will be slow (~17 GB download).

## Step 4 — Build the Docker image

```bash
docker compose build
```

Build time: ~10–20 min (compiles flash-linear-attention, installs CUDA deps).

## Step 5 — Start the server

```bash
docker compose up -d
```

Check logs:

```bash
docker compose logs -f
```

Wait for:
```
Pipeline ready on cuda
INFO:     Application startup complete.
```

First startup takes ~2 min to load the model into VRAM.

## Step 6 — Test

### Health check

```bash
curl http://localhost:8118/health
```

Expected:
```json
{"status":"ok","device":"cuda","model":"/models/sana-sprint"}
```

### List models

```bash
curl http://localhost:8118/v1/models
```

### Generate image (curl)

```bash
curl -X POST http://localhost:8118/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a tiny astronaut hatching from an egg on the moon",
    "size": "1024x1024",
    "n": 1
  }'
```

Response contains base64-encoded PNG in `data[0].b64_json`.

### Generate image (Python client)

`generate.py` takes a prompt, calls the API, saves a timestamped PNG.

Install dependency:
```bash
pip install requests
```

Basic usage:
```bash
python generate.py "a tiny astronaut hatching from an egg on the moon"
# → sana_20260626_235201.png
```

All options:
```bash
python generate.py "portrait of a cat" \
  --size 512x512 \
  --steps 4 \
  --guidance 4.5 \
  --seed 42 \
  --out ./output
```

| Flag | Default | Description |
|------|---------|-------------|
| `--size` | `1024x1024` | Output size as `WxH` |
| `--steps` | `2` | Inference steps (1–4) |
| `--guidance` | `4.5` | CFG guidance scale |
| `--seed` | random | Fixed seed for reproducibility |
| `--out` | `.` | Output directory |

## API Reference

### `POST /v1/images/generations`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `prompt` | string | required | Text prompt |
| `n` | int | 1 | Number of images (1–8) |
| `size` | string | `1024x1024` | Output size as `WxH` |
| `response_format` | string | `b64_json` | `b64_json` only |
| `seed` | int | null | Fixed seed for reproducibility |
| `num_inference_steps` | int | 2 | Denoising steps (1–4) |
| `guidance_scale` | float | 4.5 | CFG scale |

### `GET /health`
Returns server status and device info.

### `GET /v1/models`
Returns model list (OpenAI-compatible).

## Configuration

Edit environment variables in `docker-compose.yml`:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `/models/sana-sprint` | Path to model inside container |
| `NUM_INFERENCE_STEPS` | `2` | Default inference steps |
| `GUIDANCE_SCALE` | `4.5` | Default CFG scale |
| `HF_HOME` | `/models/hf_cache` | HuggingFace cache dir |
| `HUGGING_FACE_HUB_TOKEN` | — | HF token (uncomment if needed) |

## Directory Layout

```
sana-docker/
  Dockerfile
  docker-compose.yml
  server.py
  models/               ← host volume (auto-created)
    sana-sprint/        ← model weights (~17 GB)
    hf_cache/           ← HuggingFace cache
```

## Stop / Restart

```bash
docker compose down      # stop
docker compose up -d     # start
docker compose restart   # restart
```

## Hardware Reference

| GPU | VRAM | Status |
|-----|------|--------|
| L40S | 46 GB | Tested |
| A100 40/80 GB | 40–80 GB | Works |
| RTX 4090 | 24 GB | Works |
| RTX 3090 | 24 GB | Works |
| RTX 4080 | 16 GB | Works |
| RTX 3080 10 GB | 10 GB | Insufficient |
