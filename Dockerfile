# syntax=docker/dockerfile:1.7
#
# Parallax: PDF -> Docling -> LightRAG knowledge graph -> chat, with Qwen3.5-9B (4-bit) on the GPU.
#
#   docker build -t parallax .                              # bakes the pinned models into the Hugging Face cache (~18.6 GB of models)
#   docker build -t parallax --build-arg BAKE_MODELS=false .   # small image; the same pinned models download into the /models volume on first start
#   docker run --gpus all -p 8000:8000 -v parallax-data:/data -v parallax-models:/models parallax
#
# The host needs an NVIDIA driver that supports CUDA 13 and the NVIDIA Container Toolkit.
# Run one container per GPU: the Qwen model lives inside the server process.
# Add -e HF_HUB_OFFLINE=1 to guarantee nothing is fetched at run time (Docling asks the Hub for 'main' of its layout model).

ARG CUDA_VERSION=13.0.3
ARG UBUNTU=ubuntu24.04


# ---------------------------------------------------------------------------------------------------------------------
# deps: Python 3.13, the pinned dependencies, the causal-conv1d kernel (needs nvcc) and the separate docling-serve
# environment. No parallax source is copied here, so editing the code never rebuilds this stage or the model downloads.
# ---------------------------------------------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS deps

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# main environment: the pinned set from requirements.txt (torch comes from the cu130 index named in that file)
RUN uv venv --python 3.13 --seed /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# causal-conv1d: the fast kernel for Qwen3.5's linear-attention layers. Without it transformers falls back to a slower
# PyTorch path. Compiled only for the architectures in CAUSAL_CONV1D_ARCHS (the build is long if you add more).
ARG BUILD_CAUSAL_CONV1D=true
ARG CAUSAL_CONV1D_ARCHS="80 89 90 120"
COPY docker/patch_causal_conv1d.py /tmp/patch_causal_conv1d.py
RUN if [ "$BUILD_CAUSAL_CONV1D" = "true" ]; then \
      pip install ninja packaging \
   && pip download causal-conv1d==1.7.0 --no-deps --no-binary :all: --no-build-isolation -d /tmp/cc \
   && tar xzf /tmp/cc/causal_conv1d-1.7.0.tar.gz -C /tmp/cc \
   && CAUSAL_CONV1D_ARCHS="$CAUSAL_CONV1D_ARCHS" python /tmp/patch_causal_conv1d.py /tmp/cc/causal_conv1d-1.7.0/setup.py \
   && CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=4 CUDA_HOME=/usr/local/cuda \
      pip install --no-build-isolation --no-deps /tmp/cc/causal_conv1d-1.7.0 \
   && rm -rf /tmp/cc; \
    fi

# docling-serve in its own environment (~80 extra packages). Docling runs on the CPU by default, so it gets the CPU build
# of torch (several GB smaller); point DOCLING_TORCH_INDEX at .../whl/cu130 to run it on the GPU instead.
ARG DOCLING_TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN uv venv --python 3.13 --seed /opt/docling-venv \
 && /opt/docling-venv/bin/pip install torch==2.14.1 torchvision --index-url ${DOCLING_TORCH_INDEX}
COPY parallax/parsing/requirements-docling.txt /tmp/requirements-docling.txt
RUN /opt/docling-venv/bin/pip install -r /tmp/requirements-docling.txt


# ---------------------------------------------------------------------------------------------------------------------
# models: every Hugging Face model the pipeline needs, at the commits pinned in parallax/models/pins.json, downloaded into
# the normal Hugging Face cache (Qwen3.5-9B, the embedder, Docling's layout and table models). OCR needs no download: its
# models ship inside the rapidocr pip package.
# ---------------------------------------------------------------------------------------------------------------------
FROM deps AS models
ARG BAKE_MODELS=true
ENV HF_HOME=/models/hf
COPY parallax/models/pins.json /tmp/pins.json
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
COPY pyproject.toml /src/pyproject.toml
COPY parallax /src/parallax
RUN pip wheel /src --no-deps -w /wheels && pip install --no-deps /wheels/parallax-*.whl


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
COPY --from=models --chown=parallax:parallax /models /models

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PARALLAX_DATA_DIR=/data \
    PARALLAX_DOCLING_VENV=/opt/docling-venv \
    HF_HOME=/models/hf

RUN parallax --help > /dev/null && python -c "import parallax.api.app, lightrag, docling"

USER parallax
WORKDIR /data
VOLUME ["/data", "/models"]
EXPOSE 8000

# the first start loads the 4-bit model and starts docling-serve, so allow time before the first check
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["tini", "--"]
CMD ["parallax", "serve", "--host", "0.0.0.0", "--port", "8000"]
