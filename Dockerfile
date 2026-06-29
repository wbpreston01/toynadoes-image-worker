# Dockerfile — Toynadoes Studio OWNED still-image worker (FLUX.1-dev on RunPod).
# CUDA 12.8 so it runs on Blackwell (RTX 5090) AND older Ampere/Ada cards.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git && rm -rf /var/lib/apt/lists/*

# Torch (cu128) + the diffusion stack.
RUN pip3 install --upgrade pip && \
    pip3 install torch --index-url https://download.pytorch.org/whl/cu128
RUN pip3 install \
        "diffusers>=0.31" "transformers>=4.44" accelerate safetensors \
        sentencepiece protobuf pillow runpod

COPY handler.py /app/handler.py
WORKDIR /app
CMD ["python3", "handler.py"]
