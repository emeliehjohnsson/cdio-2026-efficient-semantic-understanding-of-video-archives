FROM mcr.microsoft.com/devcontainers/python:3.12-bookworm

USER root

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ENV LD_LIBRARY_PATH="/usr/local/lib/python3.12/site-packages/nvidia/npp/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.12/site-packages/nvidia/curand/lib"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        tmux \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_docker.txt /tmp/requirements_docker.txt

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r /tmp/requirements_docker.txt \
    && python -m pip check

RUN python -m pip install --no-cache-dir insightface==2.1 "scikit-image<2.2" \
    && python -m pip uninstall -y onnxruntime onnxruntime-gpu \
    && python -m pip install --no-cache-dir onnxruntime-gpu==1.20.2

WORKDIR /workspaces/app