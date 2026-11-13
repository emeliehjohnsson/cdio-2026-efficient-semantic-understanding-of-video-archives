FROM mcr.microsoft.com/devcontainers/python:3.12-bookworm

USER root

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ENV LD_LIBRARY_PATH="/usr/local/lib/python3.12/site-packages/nvidia/npp/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib"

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

WORKDIR /workspaces/app