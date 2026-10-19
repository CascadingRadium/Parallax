"""VllmService: runs the vLLM server that serves the LLM (Qwen3.5-9B, 4-bit AWQ) to the LightRAG worker.

vLLM is installed in its own virtualenv (`Settings.vllm_venv`, from requirements-vllm.txt); this module creates that venv,
starts and stops the server, and waits for its health check. The command line is built from `Settings`:

    --max-num-seqs            llm_max_seqs            requests batched together
    --max-model-len           llm_max_model_len       prompt + reply per request
    --max-num-batched-tokens  llm_max_batched_tokens  tokens per forward pass (long prompts are prefilled in chunks)
    --gpu-memory-utilization  llm_gpu_memory          share of the GPU: weights + activations, the rest is KV cache

vLLM reserves its KV cache at startup, so a request that does not fit waits in its queue; it does not run out of memory.
The server holds nearly the whole GPU while it runs, so the pipeline starts it for the LightRAG worker's GPU turn and stops it
afterwards (`stop()` returns once every process of the server is gone, so the GPU memory is free).
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from parallax.config import REPO_ROOT, Settings
from parallax.models.pins import revision_of
from parallax.parsing.docling_service import _die_with_parent

REQUIREMENTS = REPO_ROOT / "requirements-vllm.txt"         # install() is for source checkouts; the image builds this venv itself
# FlashInfer's sampler is compiled on first use and needs CUDA headers the venv does not have; greedy decoding does not need it
SERVER_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # the health check is always local


def serve_args(settings: Settings) -> list[str]:
    """`vllm serve` arguments (everything after the executable)."""
    s = settings
    return ["serve", s.llm_id, "--revision", s.llm_revision or revision_of(s.llm_id),
            "--served-model-name", s.llm_served_name, "--host", s.llm_host, "--port", str(s.llm_port),
            "--max-num-seqs", str(s.llm_max_seqs), "--max-model-len", str(s.llm_max_model_len),
            "--max-num-batched-tokens", str(s.llm_max_batched_tokens), "--enable-chunked-prefill",
            "--gpu-memory-utilization", str(s.llm_gpu_memory),
            "--limit-mm-per-prompt", json.dumps({"image": s.llm_max_images, "video": 0}),
            "--mm-processor-kwargs", json.dumps({"max_pixels": s.llm_max_pixels}),
            "--reasoning-parser", "qwen3"]


class VllmService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._proc: subprocess.Popen | None = None
        self.log_path = settings.data_dir / "logs" / "vllm.log"

    # -- installation ------------------------------------------------------------------------------------------

    @property
    def executable(self) -> Path:
        return self.settings.vllm_venv / "bin" / "vllm"

    def installed(self) -> bool:
        return self.executable.exists()

    def install(self) -> None:
        """Create the venv and install vLLM into it (large download: it brings its own torch)."""
        venv = self.settings.vllm_venv
        if not (venv / "bin" / "python").exists():
            subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        subprocess.run([str(venv / "bin" / "pip"), "install", "-r", str(REQUIREMENTS)], check=True)

    # -- process control ---------------------------------------------------------------------------------------

    def is_healthy(self) -> bool:
        try:
            with _NO_PROXY.open(f"{self.settings.llm_endpoint}/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def start(self) -> "VllmService":
        """Start the server and block until it answers /health. Does nothing if one is already up."""
        if self.is_healthy():
            return self
        if not self.installed():
            raise RuntimeError(f"vLLM is not installed in {self.settings.vllm_venv}; call install()")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as log:
            self._proc = subprocess.Popen([str(self.executable), *serve_args(self.settings)], stdout=log, stderr=subprocess.STDOUT,
                                          env={**os.environ, **SERVER_ENV}, start_new_session=True, preexec_fn=_die_with_parent)
        atexit.register(self.stop)
        deadline = time.monotonic() + self.settings.llm_startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                code, self._proc = self._proc.returncode, None
                raise RuntimeError(f"the vLLM server exited with code {code}; see {self.log_path}")
            if self.is_healthy():
                return self
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"the vLLM server was not healthy after {self.settings.llm_startup_timeout}s; see {self.log_path}")

    def stop(self) -> None:
        """Stop the server we started and wait until all of its processes are gone (its engine core is a child process that
        holds the GPU memory). A server that was already running when we called start() is not ours and is left alone."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        _signal_group(proc.pid, signal.SIGTERM)
        if not _group_gone(proc, 60):
            _signal_group(proc.pid, signal.SIGKILL)
            _group_gone(proc, 30)

    def __enter__(self) -> "VllmService":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def __repr__(self) -> str:
        state = "running" if self.is_healthy() else "stopped"
        return f"VllmService({self.settings.llm_endpoint}, {state}, venv={self.settings.vllm_venv})"


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)                                      # start_new_session made the server its own group leader
    except ProcessLookupError:
        pass


def _group_gone(proc: subprocess.Popen, timeout: float) -> bool:
    """Wait until the server and every process in its group have exited."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        proc.poll()                                               # reap the leader so it does not linger as a zombie
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.5)
    return False
