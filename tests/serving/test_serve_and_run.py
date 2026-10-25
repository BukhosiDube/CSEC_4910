"""Runs serving/serve_and_run.sh end to end with a fake vLLM, so the job logic
(start server, wait for health, write endpoint file, run games, clean up) is
tested without a GPU. Needs bash and curl; skipped otherwise."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).with_name("fake_vllm.py")
ENDPOINT = ROOT / "serving" / "endpoints" / "deepseek-v4-pro.json"


def find_bash():
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if sys.platform == "win32":
        return str(git_bash) if git_bash.exists() else None   # avoid WSL's bash.exe
    return shutil.which("bash")


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None or shutil.which("curl") is None, reason="needs bash + curl")


def posix(p) -> str:
    return str(p).replace("\\", "/")


def run_script(tmp_path, **env_overrides):
    cluster_env = tmp_path / "cluster.env"
    cluster_env.write_text(f"CONDA_ENV={posix(tmp_path)}/env\nHF_HOME={posix(tmp_path)}/hf\n")
    env = {
        **os.environ,
        "MODEL_KEY": "deepseek-v4-pro", "TP_SIZE": "8", "EXPERIMENT": "config/experiments/smoke.yaml",
        "CLUSTER_ENV": posix(cluster_env), "PY_CMD": posix(sys.executable),
        "VLLM_CMD": f"{posix(sys.executable)} {posix(FAKE)}",
        "RUN_EXTRA_ARGS": f"--out {posix(tmp_path / 'out')}",
        "HEALTH_TIMEOUT_MIN": "1", "SLURM_JOB_ID": "test",
        **env_overrides,
    }
    return subprocess.run([BASH, "serving/serve_and_run.sh"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=180)


def test_full_job_with_fake_server(tmp_path):
    proc = run_script(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "vLLM healthy" in proc.stdout and "server stopped" in proc.stdout
    assert not ENDPOINT.exists()                                   # cleaned up

    (summary,) = (tmp_path / "out").rglob("*.summary.json")
    s = json.loads(summary.read_text())
    assert s["status"] == "completed" and s["rounds_played"] == 50
    from llm.registry import load_model_configs
    assert s["model_ids_seen"] == [load_model_configs()["deepseek-v4-pro"]["model"]]
    assert s["subject_model"] == "deepseek-v4-pro" and s["experiment"] == "smoke"
    assert s["checks_total"] == 16


def test_prewarm_reads_the_weights_then_serves(tmp_path):
    snapshot = tmp_path / "hf" / "hub" / "models--deepseek-ai--DeepSeek-V4-Pro-0813" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    for i in (1, 2):
        (snapshot / f"model-0000{i}-of-00002.safetensors").write_bytes(b"\0" * 1024)
    proc = run_script(tmp_path, PREWARM_WEIGHTS="1")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "prewarm: reading 2 weight files" in proc.stdout and "prewarm done" in proc.stdout
    assert "vLLM healthy" in proc.stdout


def test_prewarm_without_weights_fails_before_starting_vllm(tmp_path):
    proc = run_script(tmp_path, PREWARM_WEIGHTS="1")
    assert proc.returncode != 0
    assert "No weights found" in proc.stdout and "vLLM healthy" not in proc.stdout


def test_server_that_dies_fails_the_job(tmp_path):
    proc = run_script(tmp_path, VLLM_CMD="false")      # a "server" that exits immediately
    assert proc.returncode != 0
    assert "exited before becoming healthy" in proc.stdout
    assert not ENDPOINT.exists()
