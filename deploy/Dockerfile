# Dockerfile — Multi-stage build for SegFormer + GPU inference service
# Base: CUDA 12.8 + cuDNN + Ubuntu 22.04
# Inference: onnxruntime-gpu (不需要 trtexec，比 TensorRT 更易部署)
# Target size: < 9 GB | Startup: < 25 s

FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install Python 3.10, pip, and build dependencies
RUN apt-get update && apt-get install -y \
    python3.10 python3-pip python3.10-dev git curl \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m pip install --upgrade pip

# ── Stage 2: Runtime image ──────────────────────────────────────────
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

WORKDIR /app

# Install runtime deps
RUN apt-get update && apt-get install -y \
    python3.10 python3-pip libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download model weights (optional — build from checkpoint at runtime)
# ENV MODEL_URL=https://...
# RUN curl -o checkpoints/model.onnx "$MODEL_URL"

EXPOSE 6006

ENTRYPOINT ["uvicorn", "deploy.fastapi_app.main:app", "--host", "0.0.0.0", "--port", "6006", "--workers", "4"]
