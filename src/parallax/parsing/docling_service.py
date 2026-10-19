"""DoclingService: runs the local docling-serve process that LightRAG's Docling engine sends PDFs to.

No Docling code lives here. docling-serve is installed in its own virtualenv (`Settings.docling_venv`,
from requirements-docling.txt); this module creates that venv, starts and stops the process, waits for
its health check, and builds the DOCLING_* environment LightRAG reads.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from parallax.config import REPO_ROOT, Settings

REQUIREMENTS = REPO_ROOT / "requirements-docling.txt"      # install() is for source checkouts; the image builds this venv itself
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # the health check is always local


def _die_with_parent() -> None:
    """Linux: ask the kernel to SIGTERM this child if the parent dies (even by SIGKILL), so no docling-serve is orphaned."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)       # PR_SET_PDEATHSIG
    except Exception:
        pass


class DoclingService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._proc: subprocess.Popen | None = None
        self.log_path = settings.data_dir / "logs" / "docling-serve.log"

    # -- installation ------------------------------------------------------------------------------------------

    @property
    def executable(self) -> Path:
        return self.settings.docling_venv / "bin" / "docling-serve"

    def installed(self) -> bool:
        return self.executable.exists()

    def install(self) -> None:
        """Create the venv and install docling-serve into it (large download: it brings its own torch)."""
        venv = self.settings.docling_venv
        if not (venv / "bin" / "python").exists():
            subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        subprocess.run([str(venv / "bin" / "pip"), "install", "-r", str(REQUIREMENTS)], check=True)

    # -- process control ---------------------------------------------------------------------------------------

    def is_healthy(self) -> bool:
        try:
            with _NO_PROXY.open(f"{self.settings.docling_endpoint}/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def start(self) -> "DoclingService":
        """Start docling-serve and block until it answers /health. Does nothing if it is already up."""
        if self.is_healthy():
            return self
        if not self.installed():
            raise RuntimeError(f"docling-serve is not installed in {self.settings.docling_venv}; call install()")
        s = self.settings
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "DOCLING_SERVE_ENG_LOC_NUM_WORKERS": str(s.docling_workers),
               "DOCLING_DEVICE": s.docling_device, "DOCLING_NUM_THREADS": str(s.docling_threads),
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        with self.log_path.open("ab") as log:
            self._proc = subprocess.Popen(
                [str(self.executable), "run", "--host", s.docling_host, "--port", str(s.docling_port)],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True, preexec_fn=_die_with_parent)
        atexit.register(self.stop)
        deadline = time.monotonic() + s.docling_startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"docling-serve exited with code {self._proc.returncode}; see {self.log_path}")
            if self.is_healthy():
                return self
            time.sleep(1)
        self.stop()
        raise TimeoutError(f"docling-serve not healthy after {s.docling_startup_timeout}s; see {self.log_path}")

    def stop(self) -> None:
        """Stop the server we started, with its worker processes (they share its process group). A server that was already
        running when we called start() is not ours and is left alone."""
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        self._signal_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self._signal_group(proc, signal.SIGKILL)
            proc.wait()

    @staticmethod
    def _signal_group(proc: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)                              # start_new_session made the server its own group leader
        except ProcessLookupError:
            pass

    def __enter__(self) -> "DoclingService":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- LightRAG ----------------------------------------------------------------------------------------------

    def lightrag_env(self) -> dict[str, str]:
        """The DOCLING_* variables LightRAG's Docling engine reads; apply with os.environ.update before building LightRAG."""
        ocr = "true" if self.settings.docling_ocr else "false"
        poll = 5                                                   # seconds per poll (LightRAG's default); the budget is in polls
        return {"DOCLING_ENDPOINT": self.settings.docling_endpoint, "DOCLING_DO_OCR": ocr, "DOCLING_FORCE_OCR": ocr,
                "DOCLING_POLL_INTERVAL_SECONDS": str(poll), "DOCLING_MAX_POLLS": str(-(-self.settings.docling_timeout // poll))}

    def __repr__(self) -> str:
        state = "running" if self.is_healthy() else "stopped"
        return f"DoclingService({self.settings.docling_endpoint}, {state}, venv={self.settings.docling_venv})"
