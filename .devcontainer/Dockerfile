FROM mcr.microsoft.com/devcontainers/python:1-3.10-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV SAM2_BUILD_CUDA=0
ENV SAM2_BUILD_ALLOW_ERRORS=1

RUN find /etc/apt/sources.list.d -maxdepth 1 -type f \
        \( -name '*.list' -o -name '*.sources' \) \
        -exec grep -l 'dl.yarnpkg.com/debian' {} + | xargs -r rm -f \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        build-essential \
        ffmpeg \
        git \
        jq \
        libavcodec-dev \
        libavformat-dev \
        libavutil-dev \
        libffi-dev \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libswscale-dev \
        libxext6 \
        pkg-config \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
