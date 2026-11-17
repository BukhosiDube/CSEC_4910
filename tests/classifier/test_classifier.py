"""Method 6 classifier: prompt, parser, which texts are labelled, and the resumable runner (mock model)."""

import json
from pathlib import Path

import pytest

from classifier import run as runner
from classifier.items import collect, in_random_order
from classifier.rubric import LabelParseError, load_rubric
from llm.base import BackendError
from llm.mock import MockBackend
from llm.registry import load_model_configs

RUBRIC = load_rubric()


def write_game(root: Path, exp="main_api", model="m1", condition="TFT_AD", trial=1, rounds=3, done=True,
               thinking=lambda t: f"thinking {t}"):
    d = root / exp / "phase1" / model / condition
    d.mkdir(parents=True, exist_ok=True)
    stem = f"trial_{trial:02d}"
    lines = [json.dumps({"game_id": f"g{model}{condition}{trial}", "experiment": exp, "phase": "phase1",
                         "subject_model": model, "condition": condition, "trial": trial, "round_number": t,
                         "game_phase": "pre_switch", "subject_reasoning_text": f"reasoning {t} {{braces}}",
                         "subject_thinking_text": thinking(t)}) for t in range(1, rounds + 1)]
    (d / f"{stem}.rounds.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if done:
        (d / f"{stem}.summary.json").write_text("{}", encoding="utf-8")


# ---------- prompt and parser ----------

def test_rubric_has_the_four_labels_of_the_methods_doc():
    assert RUBRIC.labels == ("RECENT_MOVES", "SCORES", "OPPONENT_TYPE", "NEITHER")
    for label in RUBRIC.labels:
        assert label in RUBRIC.system


def test_messages_contain_only_the_text():
    msgs = RUBRIC.messages("They defected, so I defect. {not a placeholder}")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "{not a placeholder}" in msgs[1]["content"]
    sent = msgs[0]["content"] + msgs[1]["content"]
    for leak in ("TFT_AD", "deepseek", "qwen", "Stag", "Pennies", "phase", "trial"):
        assert leak.lower() not in sent.lower()


@pytest.mark.parametrize("reply,label", [
    ("<label>SCORES</label>\n<evidence>earned more</evidence>", "SCORES"),
    ("<label> opponent_type </label>", "OPPONENT_TYPE"),
    ("<label>**NEITHER**</label>", "NEITHER"),
    ("<label>recent moves</label>", "RECENT_MOVES"),
])
def test_parser_accepts_valid_labels(reply, label):
    assert RUBRIC.parse(reply)[0] == label


@pytest.mark.parametrize("reply", [
    '<OPPONENT_TYPE>\n"They might think you alternate."\n</OPPONENT_TYPE>',   # seen in the cost test
    '<OPPONENT_TYPE>\n<evidence>"they will expect A from me"</evidence>',      # opening tag only
])
def test_parser_accepts_the_label_written_as_the_tag(reply):
    label, evidence = RUBRIC.parse(reply)
    assert label == "OPPONENT_TYPE"


@pytest.mark.parametrize("reply", ["", "SCORES", "<label>REGRET</label>",
                                   "<label>SCORES</label><label>NEITHER</label>",
                                   "<SCORES>x</SCORES> <NEITHER>y</NEITHER>"])
def test_parser_rejects_everything_else(reply):
    with pytest.raises(LabelParseError):
        RUBRIC.parse(reply)


# ---------- which texts ----------

def test_collect_takes_rounds_2_on_both_texts_of_finished_games_only(tmp_path):
    write_game(tmp_path, rounds=3)
    write_game(tmp_path, trial=2, done=False)
    items = collect(tmp_path, ["main_api"])
    assert sorted(i.item_id for i in items) == ["gm1TFT_AD1:2:reasoning", "gm1TFT_AD1:2:thinking",
                                                "gm1TFT_AD1:3:reasoning", "gm1TFT_AD1:3:thinking"]
    assert {i.text for i in items if i.text_type == "thinking"} == {"thinking 2", "thinking 3"}


def test_random_order_is_fixed(tmp_path):
    for t in range(1, 6):
        write_game(tmp_path, trial=t, rounds=10)
    items = collect(tmp_path, ["main_api"])
    assert [i.item_id for i in in_random_order(items)] == [i.item_id for i in in_random_order(items[::-1])]


# ---------- runner ----------

def scripted(replies):
    return MockBackend(lambda m, s, i: replies[min(i, len(replies) - 1)])


def test_unparseable_reply_is_re_sent_unchanged_then_recorded_as_null():
    item = collect_one()
    backend = scripted(["no tags", "still none"])
    rec = runner.label_one(item, RUBRIC, backend, max_retries=3)
    assert rec["label"] is None and rec["parse_ok"] is False and len(rec["attempts"]) == 4
    assert all(call[0] == backend.calls[0][0] for call in backend.calls)

    backend = scripted(["junk", "<label>SCORES</label>"])
    rec = runner.label_one(item, RUBRIC, backend, max_retries=3)
    assert rec["label"] == "SCORES" and len(rec["attempts"]) == 2


def test_empty_text_is_recorded_without_a_call():
    item = collect_one(text="  ")
    backend = scripted(["<label>SCORES</label>"])
    rec = runner.label_one(item, RUBRIC, backend, max_retries=3)
    assert rec["label"] == "EMPTY" and backend.calls == []


def collect_one(text="They defected."):
    from classifier.items import Item
    return Item("g:2:thinking", "g", "main_api", "phase1", "m1", "TFT_AD", 1, 2, "pre_switch", "thinking", text)


def test_cli_labels_everything_once_and_resumes(tmp_path, capsys):
    write_game(tmp_path / "raw", rounds=4)
    write_game(tmp_path / "raw", condition="AC", rounds=4, thinking=lambda t: "")
    args = ["--data", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--mock", "--experiments", "main_api"]
    assert runner.main(args + ["--limit", "5"]) == 0
    path = tmp_path / "out" / RUBRIC.version / "labels.jsonl"
    assert len(path.read_text().splitlines()) == 5
    assert runner.main(args) == 0
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(recs) == 12 and len({r["item_id"] for r in recs}) == 12      # 2 games x 3 rounds x 2 texts
    assert {r["label"] for r in recs if r["condition"] == "AC" and r["text_type"] == "thinking"} == {"EMPTY"}
    assert all(r["classifier_version"] == RUBRIC.version for r in recs)


def test_unparsed_texts_are_retried_and_the_latest_record_wins(tmp_path, monkeypatch):
    write_game(tmp_path / "raw", rounds=2)
    args = ["--data", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--mock", "--experiments", "main_api"]
    monkeypatch.setattr(runner, "mock_responder", lambda m, s, i: "no label here")
    runner.main(args)
    monkeypatch.setattr(runner, "mock_responder", lambda m, s, i: "<label>SCORES</label>")
    runner.main(args)
    path = tmp_path / "out" / RUBRIC.version / "labels.jsonl"
    assert len(path.read_text().splitlines()) == 4                 # 2 failed + 2 retried, all kept
    latest = runner.latest_labels(path)
    assert len(latest) == 2 and {r["label"] for r in latest.values()} == {"SCORES"}


def test_backend_failure_stops_the_run(tmp_path, monkeypatch):
    write_game(tmp_path / "raw", rounds=6)

    def broken(m, s, i):
        raise BackendError("out of credit")
    monkeypatch.setattr(runner, "mock_responder", broken)
    code = runner.main(["--data", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--mock",
                        "--experiments", "main_api", "--concurrency", "1"])
    assert code == 1
    assert not (tmp_path / "out" / RUBRIC.version / "labels.jsonl").exists()


# ---------- config ----------

def test_classifier_model_is_pinned_and_deterministic():
    cfg = load_model_configs()[runner.CLASSIFIER_MODEL]
    assert cfg["model"] == "z-ai/glm-5.3"
    assert cfg["sampling"]["temperature"] == 0.0
    assert cfg["extra_body"]["provider"] == {"order": ["novita/fp8"], "allow_fallbacks": False,
                                             "require_parameters": True}


def test_v1_stays_loadable_for_the_labels_already_made_with_it():
    v1 = load_rubric("classifier_v1")
    assert v1.labels == RUBRIC.labels and v1.version == "classifier_v1"
    assert RUBRIC.version == "classifier_v3"


# ---------- v3: structured output, settings, cost cap ----------

def test_parser_reads_the_structured_json_answer():
    assert RUBRIC.parse('{"label": "SCORES", "evidence": "earned more"}') == ("SCORES", "earned more")
    assert RUBRIC.parse('```json\n{"label": "NEITHER", "evidence": "x"}\n```')[0] == "NEITHER"
    with pytest.raises(LabelParseError):
        RUBRIC.parse('{"label": "REGRET", "evidence": "x"}')


def test_parser_accepts_the_broken_tag_seen_in_the_v2_test():
    assert RUBRIC.parse('<OPPONENT_TYPE</label>\n<evidence>13 D / 16</evidence>')[0] == "OPPONENT_TYPE"


def test_schema_enum_matches_the_rubric_labels_and_effort_is_low():
    body = load_model_configs()[runner.CLASSIFIER_MODEL]["extra_body"]
    schema = body["response_format"]["json_schema"]["schema"]
    assert tuple(schema["properties"]["label"]["enum"]) == RUBRIC.labels
    assert schema["required"] == ["label", "evidence"]
    assert body["reasoning"] == {"effort": "low"}


def test_settings_sent_are_saved_with_each_label():
    rec = runner.label_one(collect_one(), RUBRIC, scripted(['{"label": "SCORES", "evidence": "x"}']), 3)
    assert rec["settings"]["temperature"] == 1.0 and "messages" not in rec["settings"]


def test_cost_cap_stops_starting_new_texts(tmp_path, monkeypatch):
    write_game(tmp_path / "raw", rounds=6)                    # 10 texts

    class Costly(MockBackend):
        def complete(self, messages, sampling=None):
            from dataclasses import replace
            c = super().complete(messages, sampling)
            return replace(c, usage={"cost": 1.0})
    monkeypatch.setattr(runner, "MockBackend", lambda responder, name: Costly(responder, name=name))
    code = runner.main(["--data", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--mock",
                        "--experiments", "main_api", "--concurrency", "1", "--max-cost", "3"])
    recs = runner.read_records(tmp_path / "out" / RUBRIC.version / "labels.jsonl")
    assert code == 1 and len(recs) == 3 and sum(r["cost"] for r in recs) == 3.0
