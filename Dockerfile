ARG CUDA_VERSION=13.0.3
ARG UBUNTU=ubuntu24.04
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS deps

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# main environment: the pinned set from src/parallax/requirements/main.txt (torch comes from the cu130 index named in that file)
RUN uv venv --python 3.13 --seed /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY src/parallax/requirements/main.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# docling-serve in its own environment (~80 extra packages). Docling runs on the CPU by default, so it gets the CPU build
# of torch (several GB smaller); point DOCLING_TORCH_INDEX at .../whl/cu130 to run it on the GPU instead.
ARG DOCLING_TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN uv venv --python 3.13 --seed /opt/docling-venv \
 && /opt/docling-venv/bin/pip install torch==2.14.1 torchvision --index-url ${DOCLING_TORCH_INDEX}
COPY src/parallax/requirements/docling.txt /tmp/requirements-docling.txt
RUN /opt/docling-venv/bin/pip install -r /tmp/requirements-docling.txt

# vLLM in its own environment: it serves Qwen3.5-9B (4-bit AWQ) over an OpenAI-compatible API and pins its own torch
# (2.13.0, CUDA 13.0) and transformers, so it cannot share the main environment. Prebuilt wheels; nothing is compiled.
RUN uv venv --python 3.13 --seed /opt/vllm-venv
COPY src/parallax/requirements/vllm.txt /tmp/requirements-vllm.txt
RUN /opt/vllm-venv/bin/pip install -r /tmp/requirements-vllm.txt


# ---------------------------------------------------------------------------------------------------------------------
# models: every Hugging Face model the pipeline needs, at the commits pinned in src/parallax/requirements/pins.json, downloaded into
# the normal Hugging Face cache (Qwen3.5-9B 4-bit AWQ for vLLM, ~8.4 GB; the embedder; Docling's layout and table models). OCR needs no download: its
# models ship inside the rapidocr pip package.
# ---------------------------------------------------------------------------------------------------------------------
FROM deps AS models
ARG BAKE_MODELS=true
ENV HF_HOME=/models/hf
COPY src/parallax/requirements/pins.json /tmp/pins.json
COPY docker/download_models.py /tmp/download_models.py
# Needs only what the deps stage already has: Python, huggingface_hub (+ hf-xet, its fast transfer client), CA certificates and
# network access. For a gated or private model, pass a token without leaving it in the image:
#   docker build --secret id=hf_token,env=HF_TOKEN .
RUN --mount=type=secret,id=hf_token,required=false \
    mkdir -p /models/hf \
 && if [ "$BAKE_MODELS" = "true" ]; then \
      if [ -f /run/secrets/hf_token ]; then export HF_TOKEN="$(cat /run/secrets/hf_token)"; fi; \
      python /tmp/download_models.py /tmp/pins.json; \
    fi


# ---------------------------------------------------------------------------------------------------------------------
# wheel: build the parallax wheel from source and install it into the main environment (the only stage code changes touch)
# ---------------------------------------------------------------------------------------------------------------------
FROM deps AS wheel
COPY pyproject.toml /build/pyproject.toml
COPY src /build/src
RUN pip wheel /build --no-deps -w /wheels && pip install --no-deps /wheels/parallax-*.whl


# ---------------------------------------------------------------------------------------------------------------------
# runtime: CUDA runtime only; no compilers
# ---------------------------------------------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU} AS runtime

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tini libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && (userdel --remove ubuntu 2>/dev/null || true) \
 && useradd --create-home --uid 1000 parallax \
 && mkdir -p /data /models && chown parallax:parallax /data /models

COPY --from=deps /opt/python /opt/python
COPY --from=wheel /opt/venv /opt/venv
COPY --from=deps /opt/docling-venv /opt/docling-venv
COPY --from=deps /opt/vllm-venv /opt/vllm-venv
COPY --from=models --chown=parallax:parallax /models /models
COPY docker/gpu_check.py docker/entrypoint.sh /opt/parallax/

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PARALLAX_DATA_DIR=/data \
    PARALLAX_DOCLING_VENV=/opt/docling-venv \
    PARALLAX_VLLM_VENV=/opt/vllm-venv \
    PARALLAX_API_HOST=0.0.0.0 \
    PARALLAX_DOCLING_DEVICE=cpu \
    HF_HOME=/models/hf

RUN parallax --help > /dev/null && python -c "import parallax.main, lightrag, docling" \
 && /opt/vllm-venv/bin/python -c "import vllm"

USER parallax
WORKDIR /data
VOLUME ["/data", "/models"]
EXPOSE 8000

# the first start brings up the vLLM server (compiles and caches its kernels) and docling-serve, so allow time before the first check
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# entrypoint.sh exits 1 unless a CUDA GPU is usable (docker run --gpus all); `docker build` cannot see a GPU, so build with
# docker/build.sh, which fails the build when the host or the finished image has no usable GPU
ENTRYPOINT ["tini", "--", "/opt/parallax/entrypoint.sh"]
CMD ["python", "-m", "parallax.main"]
