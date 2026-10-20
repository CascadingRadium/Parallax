import json

from parallax.config import Settings
from parallax.models import pins
from parallax.models.vllm_service import SERVER_ENV, serve_args


def flag(args, name):
    return args[args.index(name) + 1]


def test_serve_args_carry_the_pinned_model_and_every_limit():
    s = Settings(llm_max_seqs=3, llm_max_model_len=16384, llm_max_batched_tokens=2048, llm_gpu_memory=0.8, llm_port=9100)
    args = serve_args(s)
    assert args[:2] == ["serve", s.llm_id]
    assert flag(args, "--revision") == pins.revision_of(s.llm_id)
    assert flag(args, "--max-num-seqs") == "3" and flag(args, "--max-model-len") == "16384"
    assert flag(args, "--max-num-batched-tokens") == "2048"
    assert flag(args, "--gpu-memory-utilization") == "0.8"
    assert flag(serve_args(Settings()), "--gpu-memory-utilization") == "0.88"
    assert flag(args, "--port") == "9100" and flag(args, "--served-model-name") == s.llm_served_name
    assert json.loads(flag(args, "--limit-mm-per-prompt")) == {"image": 2, "video": 0}
    assert json.loads(flag(args, "--mm-processor-kwargs")) == {"max_pixels": s.llm_max_pixels}
    assert SERVER_ENV == {"VLLM_USE_FLASHINFER_SAMPLER": "0"}


def test_stop_waits_until_the_whole_process_group_is_gone(tmp_path):
    """vLLM's engine core is a child process holding the GPU memory: stop() must not return while it still runs."""
    import os
    import subprocess

    from parallax.models.vllm_service import VllmService

    service = VllmService(Settings(data_dir=tmp_path))
    service._proc = subprocess.Popen(["bash", "-c", "sleep 300 & wait"], start_new_session=True)
    pgid = service._proc.pid
    service.stop()
    try:
        os.killpg(pgid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive and service._proc is None


def test_start_refuses_without_the_venv(tmp_path):
    import pytest

    from parallax.models.vllm_service import VllmService

    service = VllmService(Settings(data_dir=tmp_path, vllm_venv=tmp_path / "none", llm_port=1))
    with pytest.raises(RuntimeError, match="not installed"):
        service.start()
