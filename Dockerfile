FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 可在构建时通过 --build-arg 覆盖镜像源（默认使用官方源，适配阿里云 ACR 海外机器构建；国内本地构建可传入 mirrors.aliyun.com）
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple/
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu118

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODELS_ROOT=/mnt/models \
    TORCH_HOME=/mnt/models/torch_cache \
    XDG_CACHE_HOME=/mnt/models/cache \
    HF_HOME=/mnt/models/hf_cache \
    HF_ENDPOINT=https://hf-mirror.com \
    OMP_NUM_THREADS=4

# 可选替换 apt 源（失败则回退保留默认源）
RUN if [ -n "${APT_MIRROR}" ]; then \
        sed -i "s|http://archive.ubuntu.com|http://${APT_MIRROR}|g; s|http://security.ubuntu.com|http://${APT_MIRROR}|g" /etc/apt/sources.list || true; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        ffmpeg \
        libsndfile1 \
        sox \
        libsox-fmt-all \
        git \
        curl \
        build-essential \
        ca-certificates && \
    ln -sf /usr/bin/python3 /usr/local/bin/python && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 关键兼容性锁定：pip>=24.1 会拒绝 omegaconf==2.0.6 / fairseq 的旧版 metadata，cython>=3 会导致 fairseq 编译报错
RUN python -m pip install -i "${PIP_INDEX_URL}" \
    pip==24.0 \
    setuptools==69.5.1 \
    wheel==0.43.0 \
    "cython<3"

# 先安装与 CUDA 11.8 匹配的 PyTorch / torchaudio
RUN python -m pip install --index-url "${PYTORCH_INDEX_URL}" \
    torch==2.1.1+cu118 \
    torchaudio==2.1.1+cu118

# 使用 constraints 锁定 torch / torchaudio / numpy 版本，防止被 rvc-python / demucs 依赖覆盖
COPY requirements.txt /app/requirements.txt
RUN printf "torch==2.1.1+cu118\ntorchaudio==2.1.1+cu118\nnumpy==1.23.5\n" > /tmp/constraints.txt && \
    python -m pip install -i "${PIP_INDEX_URL}" \
      --extra-index-url "${PYTORCH_INDEX_URL}" \
      -c /tmp/constraints.txt \
      -r /app/requirements.txt && \
    rm -f /tmp/constraints.txt

# 仅打包业务代码，所有模型权重均放在阿里云 NAS (/mnt/models)
COPY app /app/app

EXPOSE 9000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9000", "--workers", "1", "--timeout-keep-alive", "180"]
