#!/usr/bin/env bash
# Build the parallax image, failing outright if there is no usable GPU.
#
#   docker/build.sh [tag] [docker build args...]      e.g. docker/build.sh parallax:latest --build-arg BAKE_MODELS=false
#
# `docker build` itself never sees a GPU, so the checks run around it:
#   1. before: the host has an NVIDIA GPU, a driver new enough for CUDA 13, and Docker can pass the GPU into a container
#   2. after:  the built image runs a CUDA kernel from its vLLM environment (docker/gpu_check.py); if not, the image is removed
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${1:-parallax:latest}"
shift || true
CUDA_IMAGE="nvidia/cuda:13.0.3-base-ubuntu24.04"
MIN_DRIVER=580                                                     # CUDA 13.0 needs driver >= 580

fail() { echo "build.sh: FAILED: $*" >&2; exit 1; }

echo "== checking the GPU on the host"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: no NVIDIA driver on this host"
nvidia-smi -L | grep -q "^GPU" || fail "nvidia-smi lists no GPU"
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
[ "${driver%%.*}" -ge "$MIN_DRIVER" ] || fail "NVIDIA driver $driver is too old for CUDA 13.0 (need >= $MIN_DRIVER)"
nvidia-smi -L

echo "== checking that Docker can use the GPU"
command -v docker >/dev/null || fail "docker not found"
docker run --rm --gpus all "$CUDA_IMAGE" nvidia-smi -L >/dev/null \
  || fail "Docker cannot pass the GPU to a container; install the NVIDIA Container Toolkit and restart Docker"

echo "== building $TAG"
docker build -t "$TAG" "$@" .

echo "== checking the GPU from inside $TAG"
if ! docker run --rm --gpus all "$TAG" true; then
  docker image rm "$TAG" >/dev/null || true
  fail "the image cannot use the GPU; removed $TAG"
fi
echo "== $TAG built and verified on the GPU"
