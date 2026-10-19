#!/bin/sh
# Container entrypoint (under tini): refuse to start without a GPU, then run the command.
# PARALLAX_REQUIRE_GPU=0 skips the check (e.g. `docker run parallax parallax --help` on a machine without a GPU).
set -e
if [ "${PARALLAX_REQUIRE_GPU:-1}" != "0" ]; then
  /opt/vllm-venv/bin/python /opt/parallax/gpu_check.py
fi
exec "$@"
