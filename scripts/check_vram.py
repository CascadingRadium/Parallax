"""Do the VLM, Docling and the encoder fit on the GPU at the same time?

    python check_vram.py [--gpu-memory 0.68] [--max-model-len 32768]

It starts vLLM (the VLM, with an image request as a check), then docling-serve (and converts a tiny PDF with OCR forced on, which is
what loads Docling's models), then the bge-large encoder on the GPU, and prints the GPU memory after each step and the peak. At the
end it asks vLLM for an image again, to show the others did not starve it. It prints progress as it goes, gives up on each step after
--timeout seconds, and always kills everything it started.

Needs ./vllm-venv (vLLM) and ./docling-venv (docling-serve) in the folder you run it from, or --vllm-venv / --docling-venv, and a
python with sentence-transformers and a CUDA torch for the encoder (--encoder-python, default: the python running this script).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from pathlib import Path

LLM = "cyankiwi/Qwen3.5-4B-AWQ-4bit"
ENCODER = "BAAI/bge-large-en-v1.5"
KEY = re.compile(
    r"Model loading took|Available KV cache memory|GPU KV cache size|Maximum concurrency|"
    r"Estimated maximum model length|ValueError|RuntimeError|OutOfMemory|out of memory|"
    r"Ninja build failed|FAILED:|nvcc|CUDA_HOME|fatal error|error:|Traceback|Error:"
)
CUDA_USABLE_MIB = 11038  # CUDA reported 10.78 GiB free of this card's 11.99 GiB at startup: the rest is not usable
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost: never through a proxy

ENCODER_CODE = """
import sys, time
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(sys.argv[1], device="cuda")
m.encode(["warm up"] * 8)
print("READY", flush=True)
time.sleep(10**6)
"""


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        return int(float(out.strip().splitlines()[0]))
    except Exception:
        return None


def gpu_total_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        return int(float(out.strip().splitlines()[0]))
    except Exception:
        return None


def gpu() -> str:
    used = gpu_used_mib()
    return "unknown" if used is None else f"{used} MiB used"


class Peak(threading.Thread):
    """Samples GPU memory every second and remembers the highest reading and the step it happened in."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stage, self.peak, self.where = "start", 0, "start"
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            used = gpu_used_mib()
            if used is not None and used > self.peak:
                self.peak, self.where = used, self.stage
            self._halt.wait(1)

    def finish(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def red_png(size: int = 224) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def tiny_pdf() -> bytes:
    """A one-page PDF with a line of text, built by hand so the script needs no PDF library."""
    text = b"BT /F1 24 Tf 72 700 Td (Parallax VRAM check: revenue was 42 million.) Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(text) + text + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref


def vision_check(port: int) -> str:
    url = "data:image/png;base64," + base64.b64encode(red_png()).decode()
    content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What color is this?"}]
    body = {"model": "qwen", "messages": [{"role": "user", "content": content}], "max_tokens": 16}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    try:
        with OPENER.open(req, timeout=60) as r:
            return f"ok ({json.load(r)['usage']['prompt_tokens']} prompt tokens)"
    except Exception as e:
        return f"FAILED {type(e).__name__}: {e}"


def convert_check(port: int, result: dict) -> None:
    """Convert the tiny PDF with OCR forced on. Runs in a thread; the answer goes into `result`."""
    boundary = uuid.uuid4().hex
    fields = {"do_ocr": "true", "force_ocr": "true", "to_formats": "md"}
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="check.pdf"\r\n'.encode()
        + b"Content-Type: application/pdf\r\n\r\n"
        + tiny_pdf()
        + b"\r\n"
    )
    data = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/convert/file", data, {"content-type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        with OPENER.open(req, timeout=900) as r:
            result["answer"] = f"ok ({json.load(r).get('status', 'done')})"
    except urllib.error.HTTPError as e:
        result["answer"] = f"FAILED HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
    except Exception as e:
        result["answer"] = f"FAILED {type(e).__name__}: {e}"


def healthy(port: int) -> bool:
    try:
        with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def libcuda_dir() -> str | None:
    """A folder with a `libcuda.so` link to the driver's `libcuda.so.1`. The box has only the .so.1, and FlashInfer's kernel build
    links with -lcuda, which needs the plain name. Returns None when no driver library is found."""
    candidates = ["/usr/lib/wsl/lib/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"]
    try:
        listing = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=10).stdout
        found = re.search(r"libcuda\.so\.1 .*=> (\S+)", listing)
        if found:
            candidates.insert(0, found.group(1))
    except Exception:
        pass
    for path in candidates:
        if Path(path).exists():
            folder = Path(tempfile.mkdtemp(prefix="libcuda_"))
            (folder / "libcuda.so").symlink_to(path)
            return str(folder)
    return None


def start(cmd: list[str], env: dict[str, str], log: Path) -> subprocess.Popen:
    with log.open("wb") as f:
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env}, start_new_session=True)


def kill(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        print("warning: a process did not exit; check nvidia-smi and kill it by hand")


def watch(name: str, proc: subprocess.Popen, log: Path, ready, timeout: int) -> str:
    """Wait until ready() is true, the process dies, or the time runs out. Prints the interesting log lines and a heartbeat."""
    pos, start_t = 0, time.monotonic()
    last_beat = start_t

    def show() -> None:
        nonlocal pos
        with log.open("r", errors="replace") as f:
            f.seek(pos)
            text = f.read()
            pos = f.tell()
        for line in text.splitlines():
            if KEY.search(line):
                print("    " + re.sub(r"^\(\w+ pid=\d+\) \w+ [\d-]+ [\d:]+ \[[^\]]+\] ", "", line)[:200], flush=True)

    while time.monotonic() - start_t < timeout:
        show()
        if proc.poll() is not None:
            show()
            return f"DIED (exit {proc.returncode})"
        if ready():
            return "UP"
        if time.monotonic() - last_beat >= 15:
            last_beat = time.monotonic()
            print(f"    ... {name} {int(last_beat - start_t)}s   GPU {gpu()}", flush=True)
        time.sleep(2)
    return "TIMEOUT"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-model-len", type=int, default=32768)
    # vLLM's own default is 0.92 = 11.03 GiB, but CUDA only sees 10.78 of this card's 11.99 GiB free, so the default cannot start here
    ap.add_argument("--gpu-memory", type=float, default=0.68, help="vLLM's share of the card; must stay under 0.89 on this GPU")
    # vLLM's default is 256, but this hybrid model needs one Mamba cache block per sequence and only ~122 exist at 0.7
    ap.add_argument("--max-num-seqs", type=int, default=32, help="most requests running at once")
    ap.add_argument("--vllm-venv", type=Path, default=Path.cwd() / "vllm-venv")
    ap.add_argument("--docling-venv", type=Path, default=Path.cwd() / "docling-venv")
    ap.add_argument("--encoder-python", default=sys.executable, help="a python with sentence-transformers and a CUDA torch")
    ap.add_argument("--vllm-port", type=int, default=8001)
    ap.add_argument("--docling-port", type=int, default=8002)
    ap.add_argument("--timeout", type=int, default=600, help="seconds before giving up on each step")
    args = ap.parse_args()

    vllm_exe = args.vllm_venv / "bin" / "vllm"
    docling_exe = args.docling_venv / "bin" / "docling-serve"
    missing = [p for p in (vllm_exe, docling_exe) if not p.exists()]
    if missing:
        print("not found:", *missing, sep="\n  ")
        return 1
    logs = Path(tempfile.mkdtemp(prefix="check_vram_"))
    total = gpu_total_mib()
    print(f"GPU before: {gpu()} (of {total} MiB)   logs: {logs}")
    print(f"{LLM}, max-model-len {args.max_model_len}, gpu-memory {args.gpu_memory}, max-num-seqs {args.max_num_seqs}\n")

    # download first, with a visible progress bar: vLLM's own download shows nothing in its log and looks like a hang
    print("0. downloading the VLM (files already cached are skipped) ...", flush=True)
    code = "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))"
    if subprocess.run([str(args.vllm_venv / "bin" / "python"), "-c", code, LLM]).returncode != 0:
        print("download FAILED")
        return 1

    steps: list[tuple[str, str]] = []  # (what, GPU memory after it)
    procs: list[subprocess.Popen] = []
    peak = Peak()
    peak.start()
    status = "ALL UP"
    final_vision = "not tested"
    try:
        # 1. the VLM
        peak.stage = "vLLM"
        print("\n1. vLLM ...", flush=True)
        env = {"CUDA_HOME": os.environ.get("CUDA_HOME") or "/opt/conda"}
        stub = libcuda_dir()
        if stub:
            env["LIBRARY_PATH"] = stub + ":" + os.environ.get("LIBRARY_PATH", "")  # where the linker looks for -lcuda
        else:
            print("    warning: no libcuda.so.1 found; the kernel build will fail at -lcuda")
        cmd = [
            str(vllm_exe),
            "serve",
            LLM,
            "--served-model-name",
            "qwen",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.vllm_port),
            "--max-model-len",
            str(args.max_model_len),
            "--gpu-memory-utilization",
            str(args.gpu_memory),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--limit-mm-per-prompt",
            json.dumps({"video": 0}),  # images only; everything else is vLLM's default
            "--reasoning-parser",
            "qwen3",
        ]
        vllm = start(cmd, env, logs / "vllm.log")
        procs.append(vllm)
        state = watch("vLLM", vllm, logs / "vllm.log", lambda: healthy(args.vllm_port), args.timeout)
        if state != "UP":
            status = f"vLLM {state}"
            raise RuntimeError(status)
        print(f"    vision: {vision_check(args.vllm_port)}")
        steps.append(("vLLM up", gpu()))
        print(f"    GPU {gpu()}", flush=True)

        # 2. Docling: start it, then convert a PDF so its models really load onto the GPU
        peak.stage = "Docling"
        print("\n2. docling-serve ...", flush=True)
        docling = start(
            [str(docling_exe), "run", "--host", "127.0.0.1", "--port", str(args.docling_port)],
            {"DOCLING_DEVICE": "cuda", "DOCLING_SERVE_ENG_LOC_NUM_WORKERS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            logs / "docling.log",
        )
        procs.append(docling)
        state = watch("docling", docling, logs / "docling.log", lambda: healthy(args.docling_port), args.timeout)
        if state != "UP":
            status = f"Docling {state}"
            raise RuntimeError(status)
        steps.append(("Docling server up", gpu()))
        print(
            f"    server up, GPU {gpu()}\n    converting a one-page PDF with OCR (this loads the models; first use downloads them) ...",
            flush=True,
        )
        answer: dict = {}
        worker = threading.Thread(target=convert_check, args=(args.docling_port, answer), daemon=True)
        worker.start()
        t0 = time.monotonic()
        while worker.is_alive() and time.monotonic() - t0 < args.timeout:
            worker.join(timeout=15)
            if worker.is_alive():
                print(f"    ... converting {int(time.monotonic() - t0)}s   GPU {gpu()}", flush=True)
        if worker.is_alive():
            status = "Docling conversion TIMEOUT"
            raise RuntimeError(status)
        print(f"    conversion: {answer['answer']}")
        steps.append(("Docling converted a PDF", gpu()))
        if not answer["answer"].startswith("ok"):
            status = "Docling conversion FAILED"
            raise RuntimeError(status)

        # 3. the encoder
        peak.stage = "encoder"
        print("\n3. bge-large encoder on the GPU ...", flush=True)
        enc_log = logs / "encoder.log"
        enc = start([args.encoder_python, "-c", ENCODER_CODE, ENCODER], {}, enc_log)
        procs.append(enc)
        state = watch("encoder", enc, enc_log, lambda: "READY" in enc_log.read_text(errors="replace"), args.timeout)
        if state != "UP":
            status = f"encoder {state}"
            print(f"    (needs sentence-transformers and a CUDA torch in: {args.encoder_python})")
            raise RuntimeError(status)
        steps.append(("encoder loaded", gpu()))
        print(f"    GPU {gpu()}", flush=True)

        # 4. everything is resident: does vLLM still answer?
        peak.stage = "all three"
        time.sleep(3)
        final_vision = vision_check(args.vllm_port)
        steps.append(("vLLM asked again", gpu()))
    except RuntimeError:
        pass
    except KeyboardInterrupt:
        status = "INTERRUPTED"
    finally:
        peak.finish()
        for proc in reversed(procs):
            kill(proc)

    print("\n--- GPU memory after each step ---")
    for what, used in steps:
        print(f"  {what:28} {used}")
    print(f"\npeak: {peak.peak} MiB (during: {peak.where}); CUDA can use about {CUDA_USABLE_MIB} MiB of {total}")
    print(f"headroom at the peak: about {CUDA_USABLE_MIB - peak.peak} MiB")
    print(f"vLLM image request with everything loaded: {final_vision}")
    ok = status == "ALL UP" and final_vision.startswith("ok")
    print(f"\nRESULT: {'all three fit' if ok else status if status != 'ALL UP' else 'vLLM stopped answering'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
