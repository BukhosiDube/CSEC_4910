"""The same model must be served identically on every cluster: its vLLM settings live in
serving/models/<model>.sh, and each cluster's job file only requests resources."""

import re
from pathlib import Path

import pytest

from llm.registry import load_model_configs

ROOT = Path(__file__).resolve().parents[2]
MODELS = set(load_model_configs())
JOB_FILES = sorted(p for p in (ROOT / "serving" / "jobs").rglob("*.sbatch") if p.stem in MODELS)
MODEL_SETTINGS = ("MODEL_KEY", "TP_SIZE", "VLLM_EXTRA_ARGS", "CONCURRENCY")


def test_every_subject_has_a_job_file_on_bouchet():
    assert {p.stem for p in JOB_FILES if p.parent.name == "jobs"} >= {"deepseek-v4-pro", "qwen3.8-2.4t-a95b"}


@pytest.mark.parametrize("job", JOB_FILES, ids=lambda p: str(p.relative_to(ROOT / "serving" / "jobs")))
def test_job_file_takes_vllm_settings_from_the_shared_model_file(job):
    text = job.read_text()
    assert f"source serving/models/{job.stem}.sh" in text
    assert text.rstrip().endswith("source serving/serve_and_run.sh")
    for name in MODEL_SETTINGS:
        assert not re.search(rf"^\s*(export\s+)?{name}=", text, re.M), f"{job.name} sets {name} itself"


@pytest.mark.parametrize("model_file", sorted((ROOT / "serving" / "models").glob("*.sh")), ids=lambda p: p.name)
def test_model_file_names_its_own_model(model_file):
    assert model_file.stem in MODELS
    assert re.search(rf"^MODEL_KEY={re.escape(model_file.stem)}$", model_file.read_text(), re.M)


def test_delta_jobs_name_an_allocation():
    """Delta rejects jobs without --account; GPU jobs bill the GPU allocation."""
    for job in (ROOT / "serving" / "jobs" / "delta").glob("*.sbatch"):
        account = re.search(r"^#SBATCH --account=(\S+)", job.read_text(), re.M)
        assert account, job.name
        assert account.group(1).endswith("-gpu" if job.stem in MODELS else "-cpu"), job.name
