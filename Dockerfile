# pytorch/pytorch already ships torch 2.6.0 + CUDA 12.4 + Python 3.11 + nvcc
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y \
    git libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --upgrade pip "setuptools<80" wheel

# Core ML stack
RUN pip install \
    git+https://github.com/huggingface/diffusers.git \
    "transformers==4.57.3" \
    "accelerate>=1.3" \
    "huggingface-hub>=0.36.0" \
    safetensors \
    sentencepiece \
    protobuf \
    einops \
    omegaconf

# SANA-specific: Triton-based linear attention (JIT compiled at runtime)
# devel image provides ptxas/nvcc needed for triton kernel compilation
RUN pip install \
    triton==3.2.0 \
    "flash-linear-attention>=0.4.2" \
    liger_kernel

# API server
RUN pip install \
    "fastapi>=0.100.0" \
    "uvicorn[standard]>=0.20.0" \
    "Pillow>=10.0.0" \
    "pydantic>=2.0"

COPY server.py /app/server.py

EXPOSE 8000

ENV MODEL_PATH=/models/sana-sprint
ENV HF_HOME=/models/hf_cache

CMD ["python", "-u", "server.py"]
