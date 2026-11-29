import json

import pytest

from llm.base import Sampling
from llm.mock import MockBackend, fixed, sequence
from llm.openai_compat import OpenAICompatBackend
from llm.registry import DEFAULT_MODELS_FILE, build_backend, load_model_configs

MESSAGES = [{"role": "user", "content": "hi"}]


# --- mock ----------------------------------------------------------------------

def test_mock_fixed_and_records_calls():
    m = MockBackend(fixed("<move>DEFECT</move>"))
    c = m.complete(MESSAGES, Sampling(temperature=0.7))
    assert c.text == "<move>DEFECT</move>" and c.reasoning is None
    assert m.calls == [(MESSAGES, Sampling(temperature=0.7))]


def test_mock_sequence_repeats_last():
    m = MockBackend(sequence(["a", "b"]))
    assert [m.complete(MESSAGES).text for _ in range(4)] == ["a", "b", "b", "b"]


def test_mock_responder_can_return_reasoning_and_read_prompt():
    m = MockBackend(lambda msgs, s, i: (f"echo:{msgs[-1]['content']}", "thought"))
    c = m.complete(MESSAGES)
    assert (c.text, c.reasoning) == ("echo:hi", "thought")


# --- registry ------------------------------------------------------------------

def write_models(tmp_path, text):
    path = tmp_path / "models.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_real_models_file_is_valid():
    configs = load_model_configs(DEFAULT_MODELS_FILE)
    assert set(configs) == {"deepseek-v4-pro", "qwen3.8-2.4t-a95b", "glm-5.3",
                            "deepseek-v4-pro-api", "qwen3.8-max-api", "glm-5.3-classifier",
                            "glm-5.3-evaluator", "kimi-k3.1-pro-api"}


def test_subjects_both_think_and_share_sampling():
    """Decision: both subjects run with thinking ON (Qwen's open weights can't turn it off)
    and identical temperature / max_tokens, so the comparison is like for like."""
    cfg = load_model_configs(DEFAULT_MODELS_FILE)
    deepseek, qwen = cfg["deepseek-v4-pro"], cfg["qwen3.8-2.4t-a95b"]
    assert deepseek["extra_body"]["chat_template_kwargs"]["thinking"] is True
    assert qwen["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert deepseek["sampling"] == qwen["sampling"]
    efforts = [m["extra_body"]["chat_template_kwargs"]["reasoning_effort"] for m in (deepseek, qwen)]
    assert efforts == ["low", "low"]


def test_base_url_model(tmp_path):
    path = write_models(tmp_path, """
models:
  api-model:
    model: vendor-model
    base_url: https://api.example.com/v1
    api_key_env: EXAMPLE_KEY
    capabilities: [seed]
    sampling: {temperature: 1.0, max_tokens: 512}
    extra_body: {foo: bar}
    max_attempts: 4
""")
    b = build_backend("api-model", path, root=tmp_path)
    assert isinstance(b, OpenAICompatBackend)
    assert b.url == "https://api.example.com/v1/chat/completions"
    assert b.model == "vendor-model" and b.api_key_env == "EXAMPLE_KEY"
    assert b.supports("seed") and not b.supports("logprobs")
    assert b.default_sampling == Sampling(temperature=1.0, max_tokens=512)
    assert b.extra_body == {"foo": "bar"} and b.max_attempts == 4


def test_endpoint_file_model(tmp_path):
    path = write_models(tmp_path, """
models:
  cluster-model:
    model: org/weights
    endpoint_file: serving/endpoints/cluster-model.json
""")
    with pytest.raises(FileNotFoundError, match="Slurm"):
        build_backend("cluster-model", path, root=tmp_path)

    endpoint = tmp_path / "serving" / "endpoints" / "cluster-model.json"
    endpoint.parent.mkdir(parents=True)
    endpoint.write_text(json.dumps({"base_url": "http://gpu-node-07:8000/v1"}))
    b = build_backend("cluster-model", path, root=tmp_path)
    assert b.url == "http://gpu-node-07:8000/v1/chat/completions"


@pytest.mark.parametrize("entry, error", [
    ("model: m\n    base_url: u\n    endpoint_file: f", "exactly one"),
    ("model: m", "exactly one"),
    ("base_url: u", "missing 'model'"),
    ("model: m\n    base_url: u\n    temprature: 1", "unknown keys"),
])
def test_invalid_entries_rejected(tmp_path, entry, error):
    path = write_models(tmp_path, f"models:\n  bad:\n    {entry}\n")
    with pytest.raises(ValueError, match=error):
        load_model_configs(path)


def test_unknown_model_name(tmp_path):
    path = write_models(tmp_path, "models: {}\n")
    with pytest.raises(KeyError):
        build_backend("nope", path, root=tmp_path)


def test_api_subjects_are_pinned_and_like_for_like():
    """Hosted subjects: same sampling and effort, one provider each, no silent fallbacks,
    the right snapshots, and the key only ever named, never stored."""
    cfg = load_model_configs(DEFAULT_MODELS_FILE)
    deepseek, qwen, kimi = cfg["deepseek-v4-pro-api"], cfg["qwen3.8-max-api"], cfg["kimi-k3.1-pro-api"]
    assert deepseek["model"] == "deepseek/deepseek-v4-pro-0813"     # not the 0423 preview
    assert qwen["model"] == "qwen/qwen3.8-max-0902"
    assert kimi["model"] == "moonshotai/kimi-k3.1-pro"
    assert deepseek["sampling"] == qwen["sampling"] == kimi["sampling"]
    assert deepseek["sampling"] == cfg["deepseek-v4-pro"]["sampling"]
    assert {m["extra_body"]["provider"]["order"][0] for m in (deepseek, qwen, kimi)} == {"alibaba"}
    for m in (deepseek, qwen, kimi):
        assert m["extra_body"]["reasoning"] == {"effort": "low"}
        provider = m["extra_body"]["provider"]
        assert len(provider["order"]) == 1 and provider["allow_fallbacks"] is False
        assert m["api_key_env"] == "OPENROUTER_API_KEY"
