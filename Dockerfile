# syntax=docker/dockerfile:1

ARG CUDA_VERSION=13.0.3
ARG UBUNTU_VERSION=24.04

FROM ubuntu:${UBUNTU_VERSION} AS python
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
RUN uv python install 3.13

FROM python AS main-env
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=src/parallax/requirements/main.txt,target=/tmp/main.txt \
    uv venv /opt/venv \
 && uv pip install --python /opt/venv --index-strategy unsafe-best-match -r /tmp/main.txt

FROM python AS docling-env
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=src/parallax/requirements/docling.txt,target=/tmp/docling.txt \
    uv venv /opt/docling-venv \
 && uv pip install --python /opt/docling-venv --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      -r /tmp/docling.txt torch==2.14.1+cu130 torchvision==0.29.1+cu130

FROM python AS vllm-env
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=src/parallax/requirements/vllm.txt,target=/tmp/vllm.txt \
    uv venv /opt/vllm-venv \
 && uv pip install --python /opt/vllm-venv -r /tmp/vllm.txt

FROM main-env AS models
ARG BAKE_MODELS=true
ENV HF_HOME=/models/hf
RUN --mount=type=secret,id=hf_token,env=HF_TOKEN \
    --mount=type=bind,source=src/parallax/requirements/pins.json,target=/tmp/pins.json \
    --mount=type=bind,source=docker/download_models.py,target=/tmp/download_models.py \
    mkdir -p /models/hf \
 && if [ "$BAKE_MODELS" = "true" ]; then /opt/venv/bin/python /tmp/download_models.py /tmp/pins.json; fi

FROM main-env AS app
COPY pyproject.toml /build/
COPY src /build/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv --no-deps /build

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tini libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && (userdel --remove ubuntu 2>/dev/null || true) \
 && useradd --create-home --uid 1000 parallax \
 && install -d -o parallax -g parallax /data /models

COPY --link --from=python /opt/python /opt/python
COPY --link --from=app /opt/venv /opt/venv
COPY --link --from=docling-env /opt/docling-venv /opt/docling-venv
COPY --link --from=vllm-env /opt/vllm-venv /opt/vllm-venv
COPY --link --from=models --chown=1000:1000 /models /models
COPY --link docker/gpu_check.py docker/entrypoint.sh /opt/parallax/

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    PARALLAX_DATA_DIR=/data \
    PARALLAX_API_HOST=0.0.0.0 \
    PARALLAX_DOCLING_VENV=/opt/docling-venv \
    PARALLAX_VLLM_VENV=/opt/vllm-venv

RUN parallax --help > /dev/null \
 && python -c "import parallax.main, lightrag" \
 && /opt/docling-venv/bin/python -c "import docling_serve" \
 && /opt/vllm-venv/bin/python -c "import vllm"

USER parallax
WORKDIR /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1
ENTRYPOINT ["tini", "--", "/opt/parallax/entrypoint.sh"]
CMD ["python", "-m", "parallax.main"]
