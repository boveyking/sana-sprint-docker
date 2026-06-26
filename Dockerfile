FROM nvcr.io/nvidia/cuda:12.4.1-cudnn9-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Python 3.11 required by triton 3.5
RUN apt-get update && apt-get install -y \
    software-properties-common curl git \
    libgl1-mesa-glx libglib2.0-0 \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y \
    python3.11 python3.11-dev python3.11-distutils \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

RUN pip install --upgrade pip "setuptools<80" wheel

# PyTorch cu124 — host driver 550 supports CUDA 12.4 max
RUN pip install \
    torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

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
