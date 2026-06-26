"""
OpenAI-compatible image generation endpoint for SANA-Sprint.

POST /v1/images/generations
  body: { "prompt": "...", "n": 1, "size": "1024x1024", "response_format": "b64_json"|"url" }

GET  /health
GET  /v1/models
"""
from __future__ import annotations

import base64
import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/sana-sprint")
HF_MODEL_ID = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
NUM_INFERENCE_STEPS = int(os.environ.get("NUM_INFERENCE_STEPS", "2"))
GUIDANCE_SCALE = float(os.environ.get("GUIDANCE_SCALE", "4.5"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="SANA-Sprint API", version="1.0.0")
pipeline = None


def load_pipeline():
    global pipeline
    from diffusers import SanaSprintPipeline

    model_dir = Path(MODEL_PATH)
    if model_dir.exists() and any(model_dir.iterdir()):
        log.info("Loading SANA-Sprint from local path: %s", MODEL_PATH)
        source = MODEL_PATH
    else:
        log.info("Local model not found at %s — loading from HuggingFace: %s", MODEL_PATH, HF_MODEL_ID)
        source = HF_MODEL_ID

    pipeline = SanaSprintPipeline.from_pretrained(
        source,
        torch_dtype=torch.bfloat16,
    )
    pipeline = pipeline.to(DEVICE)
    log.info("Pipeline ready on %s", DEVICE)


def parse_size(size: str) -> tuple[int, int]:
    """'1024x1024' → (1024, 1024)"""
    try:
        w, h = size.lower().split("x")
        return int(w), int(h)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid size format '{size}'. Use WxH e.g. '1024x1024'.")


def tensor_to_b64(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── Request / Response schemas ────────────────────────────────────────────────

class ImageGenerationRequest(BaseModel):
    prompt: str
    n: int = Field(default=1, ge=1, le=8)
    size: str = Field(default="1024x1024")
    response_format: Literal["b64_json", "url"] = "b64_json"
    seed: Optional[int] = None
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    model: Optional[str] = None  # ignored, here for OpenAI compat


class ImageObject(BaseModel):
    b64_json: Optional[str] = None
    url: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageGenerationResponse(BaseModel):
    created: int
    data: list[ImageObject]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
def startup():
    load_pipeline()


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model": MODEL_PATH}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "sana-sprint",
                "object": "model",
                "created": 0,
                "owned_by": "NVlabs",
            }
        ],
    }


@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
def generate_image(req: ImageGenerationRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    width, height = parse_size(req.size)
    steps = req.num_inference_steps or NUM_INFERENCE_STEPS
    scale = req.guidance_scale or GUIDANCE_SCALE

    generator = None
    if req.seed is not None:
        generator = torch.Generator(device=DEVICE).manual_seed(req.seed)

    log.info("Generating %d image(s): prompt='%s' size=%dx%d steps=%d", req.n, req.prompt[:80], width, height, steps)
    t0 = time.time()

    try:
        result = pipeline(
            prompt=req.prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=scale,
            num_images_per_prompt=req.n,
            generator=generator,
        )
    except Exception as exc:
        log.exception("Inference failed")
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed = time.time() - t0
    log.info("Done in %.2fs (%.2fs/img)", elapsed, elapsed / req.n)

    images = result.images
    data: list[ImageObject] = []

    for img in images:
        if req.response_format == "b64_json":
            data.append(ImageObject(b64_json=tensor_to_b64(img), revised_prompt=req.prompt))
        else:
            # "url" format not supported in local deployment — return b64 anyway
            data.append(ImageObject(b64_json=tensor_to_b64(img), revised_prompt=req.prompt))

    return ImageGenerationResponse(created=int(t0), data=data)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
