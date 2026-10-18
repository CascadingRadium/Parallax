import json
import re
import runpy
import sys
import textwrap
import types
from pathlib import Path

import pytest

from parallax.models import pins

ROOT = Path(__file__).resolve().parent.parent


def test_every_pinned_repo_has_a_full_commit_hash():
    assert set(pins.PINS) == {"Qwen/Qwen3.5-9B", "BAAI/bge-small-en-v1.5", "docling-project/docling-layout-heron", "docling-project/docling-models"}
    for repo, spec in pins.PINS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), repo
        assert spec["used_for"] and isinstance(spec["refs"], list)


def test_revision_of():
    assert pins.revision_of("Qwen/Qwen3.5-9B") == pins.PINS["Qwen/Qwen3.5-9B"]["revision"]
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
    monkeypatch.setattr(sys, "argv", ["download_models.py", str(ROOT / "parallax/models/pins.json"), "docling-project/docling-models"])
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
    monkeypatch.setattr(sys, "argv", ["download_models.py", str(ROOT / "parallax/models/pins.json")])
    runpy.run_path(str(ROOT / "docker/download_models.py"), run_name="__main__")
    assert sorted(fetched) == sorted(pins.PINS)


SETUP_BLOCK = '''    if bare_metal_version >= Version("11.0"):
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_75,code=sm_75")
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_80,code=sm_80")
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_121,code=sm_121")
    other = 1
'''


def test_patch_causal_conv1d_keeps_only_the_requested_architectures(tmp_path, monkeypatch):
    setup = tmp_path / "setup.py"
    setup.write_text(SETUP_BLOCK)
    monkeypatch.setenv("CAUSAL_CONV1D_ARCHS", "80 89")
    monkeypatch.setattr(sys, "argv", ["patch.py", str(setup)])
    runpy.run_path(str(ROOT / "docker/patch_causal_conv1d.py"), run_name="__main__")
    out = setup.read_text()
    assert "compute_80,code=sm_80" in out and "compute_89,code=sm_89" in out
    assert "sm_75" not in out and "sm_121" not in out and "other = 1" in out
    compile(textwrap.dedent(out), "setup.py", "exec")


def test_patch_causal_conv1d_refuses_a_changed_upstream_file(tmp_path, monkeypatch):
    setup = tmp_path / "setup.py"
    setup.write_text("nothing to patch here\n")
    monkeypatch.setenv("CAUSAL_CONV1D_ARCHS", "89")
    monkeypatch.setattr(sys, "argv", ["patch.py", str(setup)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "docker/patch_causal_conv1d.py"), run_name="__main__")
    assert "no longer has" in str(e.value)
