import dataclasses
from pathlib import Path

import pytest

import parallax.config.settings as config
from parallax.config import Settings


def test_paths_derive_from_data_dir(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert s.pdf_dir == tmp_path / "pdfs"
    assert s.index_dir == tmp_path / "index"
    assert s.docling_dir == tmp_path / "index" / "docling"
    assert s.kg_dir == tmp_path / "index" / "kg"
    assert s.bm25_dir == tmp_path / "index" / "bm25"


def test_each_component_owns_one_folder_under_index(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert {p.parent for p in (s.docling_dir, s.kg_dir, s.bm25_dir)} == {s.index_dir}


def test_docling_endpoint_and_defaults():
    s = Settings()
    assert s.docling_endpoint == "http://127.0.0.1:5001"
    assert s.docling_ocr is True
    assert s.docling_timeout >= 3600


def test_from_env_coerces_each_type(monkeypatch, tmp_path):
    monkeypatch.setenv("PARALLAX_DATA_DIR", "~/somewhere")
    monkeypatch.setenv("PARALLAX_DOCLING_PORT", "6000")
    monkeypatch.setenv("PARALLAX_VLM_ENABLED", "false")
    monkeypatch.setenv("PARALLAX_DOCLING_OCR", "YES")
    monkeypatch.setenv("PARALLAX_LLM_PORT", "9000")
    s = Settings.from_env()
    assert s.data_dir == Path("~/somewhere").expanduser()
    assert s.docling_port == 6000 and s.docling_endpoint.endswith(":6000")
    assert s.vlm_enabled is False and s.docling_ocr is True
    assert s.llm_port == 9000 and s.llm_endpoint == "http://127.0.0.1:9000"


def test_keyword_overrides_beat_the_environment(monkeypatch):
    monkeypatch.setenv("PARALLAX_DOCLING_PORT", "6000")
    assert Settings.from_env(docling_port=7000).docling_port == 7000


@pytest.mark.parametrize(
    "var, value, fragment",
    [
        ("PARALLAX_DOCLING_PORT", "abc", "integer"),
        ("PARALLAX_VLM_ENABLED", "maybe", "true or false"),
    ],
)
def test_bad_environment_values_name_the_variable(monkeypatch, var, value, fragment):
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError) as e:
        Settings.from_env()
    assert var in str(e.value) and fragment in str(e.value)


def test_llm_defaults_point_at_the_local_vllm_server():
    s = Settings()
    assert s.llm_endpoint == "http://127.0.0.1:8100" and s.llm_served_name == "qwen"
    assert s.llm_id == "cyankiwi/Qwen3.5-9B-AWQ-4bit" and s.llm_max_seqs > 1


def test_settings_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().docling_port = 1


def test_default_docling_venv_lives_in_the_checkout_or_the_home_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    assert config._default_docling_venv() == Path.home() / ".parallax" / "venvs" / "docling"  # a wheel install: no pyproject.toml
    (tmp_path / "pyproject.toml").write_text("")
    assert config._default_docling_venv() == tmp_path / ".venvs" / "docling"  # a source checkout


def test_llm_limits_are_validated():
    with pytest.raises(ValueError, match="no room for the prompt"):
        Settings(llm_max_new_tokens=4096, llm_max_model_len=4096)
    with pytest.raises(ValueError, match="llm_max_seqs"):
        Settings(llm_max_seqs=0)
    with pytest.raises(ValueError, match="llm_gpu_memory"):
        Settings(llm_gpu_memory=1.2)
    assert Settings().llm_gpu_memory == 0.88
    assert Settings().llm_max_seqs == 8
    with pytest.raises(ValueError, match="max_parallel_docs"):
        Settings(max_parallel_docs=0)


def test_llm_gpu_memory_reads_a_number_from_the_environment(monkeypatch):
    monkeypatch.setenv("PARALLAX_LLM_GPU_MEMORY", "0.88")
    assert Settings.from_env().llm_gpu_memory == 0.88


def test_an_unknown_parallax_variable_is_reported(monkeypatch, caplog):
    monkeypatch.setenv("PARALLAX_DOCLING_DEVICE", "cpu")  # a setting that was removed
    monkeypatch.setenv("PARALLAX_REQUIRE_GPU", "0")  # the entrypoint's, not a setting
    with caplog.at_level("WARNING"):
        Settings.from_env()
    assert "PARALLAX_DOCLING_DEVICE" in caplog.text and "PARALLAX_REQUIRE_GPU" not in caplog.text
