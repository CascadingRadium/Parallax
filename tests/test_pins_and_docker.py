import os
import re
import runpy
import subprocess
import sys
import types
from pathlib import Path

from parallax.models import pins

ROOT = Path(__file__).resolve().parent.parent
PINS = ROOT / "src" / "parallax" / "requirements" / "pins.json"


def test_every_pinned_repo_has_a_full_commit_hash():
    assert set(pins.PINS) == {
        "cyankiwi/Qwen3.5-9B-AWQ-4bit",
        "BAAI/bge-small-en-v1.5",
        "docling-project/docling-layout-heron",
        "docling-project/docling-models",
    }
    for repo, spec in pins.PINS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), repo
        assert spec["used_for"] and isinstance(spec["refs"], list)


def test_revision_of():
    assert pins.revision_of("cyankiwi/Qwen3.5-9B-AWQ-4bit") == pins.PINS["cyankiwi/Qwen3.5-9B-AWQ-4bit"]["revision"]
    assert pins.revision_of("someone/else") is None


def test_only_docling_models_has_a_release_tag():
    assert pins.PINS["docling-project/docling-models"]["release"] == "v2.3.0"
    assert all(pins.PINS[r]["release"] is None for r in pins.PINS if r != "docling-project/docling-models")


def test_download_models_fetches_pinned_commits_and_writes_named_refs(tmp_path, monkeypatch):
    fetched = []

    def fake_snapshot_download(repo, revision):
        fetched.append((repo, revision))
        snap = tmp_path / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        snap.mkdir(parents=True)
        return str(snap)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    monkeypatch.setattr(sys, "argv", ["download_models.py", str(PINS), "docling-project/docling-models"])
    runpy.run_path(str(ROOT / "docker/download_models.py"), run_name="__main__")
    assert fetched == [("docling-project/docling-models", pins.PINS["docling-project/docling-models"]["revision"])]
    ref = tmp_path / "hub/models--docling-project--docling-models/refs/v2.3.0"
    assert ref.read_text() == pins.PINS["docling-project/docling-models"]["revision"]


def test_download_models_with_no_filter_fetches_everything(tmp_path, monkeypatch):
    fetched = []

    def fake_snapshot_download(repo, revision):
        fetched.append(repo)
        snap = tmp_path / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        snap.mkdir(parents=True)
        return str(snap)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    monkeypatch.setattr(sys, "argv", ["download_models.py", str(PINS)])
    runpy.run_path(str(ROOT / "docker/download_models.py"), run_name="__main__")
    assert sorted(fetched) == sorted(pins.PINS)


def test_gpu_check_fails_without_a_gpu():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, str(ROOT / "docker" / "gpu_check.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 1
    assert "no CUDA GPU visible" in r.stderr


def test_image_refuses_to_start_without_the_gpu_check():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY --link docker/gpu_check.py docker/entrypoint.sh /opt/parallax/" in dockerfile
    assert 'ENTRYPOINT ["tini", "--", "/opt/parallax/entrypoint.sh"]' in dockerfile
    entrypoint = (ROOT / "docker" / "entrypoint.sh").read_text()
    assert "/opt/vllm-venv/bin/python /opt/parallax/gpu_check.py" in entrypoint
    assert 'exec "$@"' in entrypoint


def test_build_script_checks_the_gpu_before_and_after_building():
    script = (ROOT / "docker" / "build.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT / "docker" / "build.sh")]).returncode == 0
    order = [
        script.index(s)
        for s in ("nvidia-smi -L", 'docker run --rm --gpus all "$CUDA_IMAGE"', "docker build -t", 'docker run --rm --gpus all "$TAG"')
    ]
    assert order == sorted(order)
    assert "set -euo pipefail" in script


def test_pins_and_requirements_ship_inside_the_package():
    from parallax.models import vllm_service
    from parallax.parsing import docling_service

    assert pins.PINS_FILE == PINS
    assert vllm_service.REQUIREMENTS.exists() and docling_service.REQUIREMENTS.exists()
    dockerfile = (ROOT / "Dockerfile").read_text()
    for name in ("main.txt", "docling.txt", "vllm.txt", "pins.json"):
        assert f"source=src/parallax/requirements/{name}," in dockerfile


def test_the_image_and_the_service_need_the_same_vram():
    import re

    from parallax.pipeline import placement

    check = (ROOT / "docker" / "gpu_check.py").read_text()  # runs in the vLLM environment, which cannot import parallax
    assert int(re.search(r"^MIN_VRAM_GB = (\d+)$", check, re.M).group(1)) == placement.MIN_VRAM_GB
    assert "round(p.total_memory / 2**30)" in check  # the same marketing-size rounding as detect_placement


def test_docling_serve_runs_every_model_on_the_gpu_ocr_included():
    from parallax.parsing.docling_service import DoclingService

    env = DoclingService.server_env()
    assert env["DOCLING_DEVICE"] == "cuda"
