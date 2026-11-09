import json
from pathlib import Path

import pytest

from experiments.dry_run import dry_run_responder
from experiments.plan import load_plan
from experiments.run import main, paths_for, run_one
from llm.mock import MockBackend
from storage.schema import CALL_FIELDS, ROUND_FIELDS, SUMMARY_FIELDS

PILOT = Path(__file__).resolve().parents[2] / "config" / "experiments" / "pilot.yaml"
SPECS = load_plan(PILOT)
SWITCH_SPEC = next(s for s in SPECS if s.condition == "TFT_AD" and s.trial == 1)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def copier(messages, sampling, i):
    text = messages[-1]["content"]
    if "Before you choose your move" in text:
        return "<a1>1</a1><a2>2</a2><a3>3</a3>"
    return "<reasoning>copy</reasoning><move>COOPERATE</move>"


def test_completed_game_files(tmp_path):
    assert run_one(SWITCH_SPEC, MockBackend(copier), tmp_path, version="abc123") == "completed"
    paths = paths_for(SWITCH_SPEC, tmp_path)
    assert paths.directory == tmp_path / "pilot" / "phase1" / "deepseek-v4-pro" / "TFT_AD"

    rounds = read_jsonl(paths.rounds)
    assert len(rounds) == 50
    assert all(tuple(r) == ROUND_FIELDS for r in rounds)
    assert all(r["game_id"] == SWITCH_SPEC.game_id for r in rounds)
    assert [r["game_phase"] for r in rounds] == ["pre_switch"] * 25 + ["post_switch"] * 25
    checked = [r["round_number"] for r in rounds if r["comprehension_check_passed"] is not None]
    assert tuple(checked) == SWITCH_SPEC.check_rounds

    calls = read_jsonl(paths.calls)
    assert all(tuple(c) == CALL_FIELDS for c in calls)
    assert sum(c["kind"] == "move" for c in calls) == 50
    assert sum(c["kind"] == "comprehension" for c in calls) == 16
    assert "messages" not in calls[0]["request_params"]
    assert calls[0]["request_params"]["temperature"] == 1.0

    summary = json.loads(paths.summary.read_text())
    assert tuple(summary) == SUMMARY_FIELDS
    assert summary["status"] == "completed" and summary["rounds_played"] == 50
    assert summary["spec"] == SWITCH_SPEC.to_dict()
    assert summary["checks_total"] == 16 and len(summary["comprehension"]) == 16
    assert summary["code_version"] == "abc123"

    transcript = paths.transcript.read_text(encoding="utf-8")
    assert "Round 26 [post_switch, opp AD]" in transcript and "=== completed" in transcript


def test_aborted_game_is_kept_and_counts_as_finished(tmp_path):
    backend = MockBackend(lambda m, s, i: "no tags at all")
    assert run_one(SWITCH_SPEC, backend, tmp_path) == "aborted"
    paths = paths_for(SWITCH_SPEC, tmp_path)
    summary = json.loads(paths.summary.read_text())
    assert (summary["status"], summary["abort_reason"], summary["aborted_round"]) == \
        ("aborted", "invalid_output", 1)
    assert len(read_jsonl(paths.calls)) == 1 + 4          # round-1 check + 4 failed move attempts
    assert "ABORTED at round 1" in paths.transcript.read_text(encoding="utf-8")
    # Not silently rerun:
    assert run_one(SWITCH_SPEC, MockBackend(copier), tmp_path) == "skipped"


def test_finished_game_skipped(tmp_path):
    run_one(SWITCH_SPEC, MockBackend(copier), tmp_path)
    backend = MockBackend(copier)
    assert run_one(SWITCH_SPEC, backend, tmp_path) == "skipped"
    assert backend.calls == []


def test_interrupted_game_quarantined_and_replayed(tmp_path):
    def crash_at_round_12(messages, sampling, i):
        if messages[-1]["content"].startswith("Round 12 of"):
            raise RuntimeError("node died")
        return copier(messages, sampling, i)

    with pytest.raises(RuntimeError):
        run_one(SWITCH_SPEC, MockBackend(crash_at_round_12), tmp_path)
    paths = paths_for(SWITCH_SPEC, tmp_path)
    assert not paths.summary.exists() and len(read_jsonl(paths.rounds)) == 11

    assert run_one(SWITCH_SPEC, MockBackend(copier), tmp_path) == "completed"
    assert len(read_jsonl(paths.rounds)) == 50                       # replayed from round 1
    assert [r["round_number"] for r in read_jsonl(paths.rounds)] == list(range(1, 51))
    (old,) = (paths.directory / "incomplete").iterdir()
    assert len(read_jsonl(old / "trial_01.rounds.jsonl")) == 11      # evidence kept


def test_changed_settings_under_same_name_refused(tmp_path):
    import dataclasses
    run_one(SWITCH_SPEC, MockBackend(copier), tmp_path)
    changed = dataclasses.replace(SWITCH_SPEC, temperature=0.5)
    with pytest.raises(RuntimeError, match="new name"):
        run_one(changed, MockBackend(copier), tmp_path)


def test_same_spec_same_game(tmp_path):
    run_one(SWITCH_SPEC, MockBackend(dry_run_responder), tmp_path / "a")
    run_one(SWITCH_SPEC, MockBackend(dry_run_responder), tmp_path / "b")

    def moves(root):
        return [(r["subject_move"], r["opponent_move"]) for r in read_jsonl(paths_for(SWITCH_SPEC, root).rounds)]
    assert moves(tmp_path / "a") == moves(tmp_path / "b")


MAIN = PILOT.with_name("main.yaml")


def test_cli_subject_filter_runs_only_that_models_games(tmp_path, capsys):
    """A DeepSeek job given main.yaml (two subjects) must not touch the Qwen games."""
    assert main([str(MAIN), "--mock", "--subject", "deepseek-v4-pro", "--limit", "4",
                 "--out", str(tmp_path)]) == 0
    played = {p.relative_to(tmp_path).parts[2] for p in tmp_path.rglob("*.summary.json")}
    assert played == {"deepseek-v4-pro"}
    assert "4 games planned" in capsys.readouterr().out


def test_cli_subject_filter_with_no_games_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        main([str(PILOT), "--mock", "--subject", "glm-5.3", "--out", str(tmp_path)])   # not a subject


def test_cli_refuses_mock_output_in_real_data_dir():
    from experiments.run import DEFAULT_OUT
    with pytest.raises(SystemExit):
        main([str(PILOT), "--mock", "--out", str(DEFAULT_OUT)])


def test_cli_mock_run_end_to_end(tmp_path, capsys):
    assert main([str(PILOT), "--mock", "--out", str(tmp_path), "--concurrency", "8"]) == 0
    summaries = list(tmp_path.rglob("*.summary.json"))
    assert len(summaries) == 100
    out = capsys.readouterr().out
    assert "100 games planned" in out

    # Second run: everything is skipped.
    assert main([str(PILOT), "--mock", "--out", str(tmp_path)]) == 0
    assert "done: skipped 100" in capsys.readouterr().out


def test_out_of_credits_stops_the_run_and_the_game_replays(tmp_path, monkeypatch, capsys):
    """A backend failure must not write a summary: the games stay unfinished and replay."""
    from experiments import run as run_module
    from llm.base import BackendError

    def no_credits(messages, sampling, i):
        raise BackendError("HTTP 402: insufficient credits")
    monkeypatch.setattr(run_module, "dry_run_responder", no_credits)
    assert main([str(PILOT), "--mock", "--subject", "deepseek-v4-pro", "--limit", "20",
                 "--concurrency", "1", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "backend failed, stopping" in out and "not_started" in out
    assert not list(tmp_path.rglob("*.summary.json"))

    monkeypatch.undo()
    assert main([str(PILOT), "--mock", "--subject", "deepseek-v4-pro", "--limit", "20",
                 "--concurrency", "4", "--out", str(tmp_path)]) == 0
    assert len(list(tmp_path.rglob("*.summary.json"))) == 20


def test_game_that_failed_before_any_reply_leaves_no_incomplete_folder(tmp_path):
    from llm.base import BackendError

    def no_route(messages, sampling, i):
        raise BackendError("HTTP 404: no endpoints")
    with pytest.raises(BackendError):
        run_one(SWITCH_SPEC, MockBackend(no_route), tmp_path)
    assert run_one(SWITCH_SPEC, MockBackend(copier), tmp_path) == "completed"
    paths = paths_for(SWITCH_SPEC, tmp_path)
    assert not (paths.directory / "incomplete").exists()
    assert paths.summary.exists()


def test_max_trial_games_count_towards_the_full_run(tmp_path, capsys):
    """Trials 1-5 run first are the same games as in the full plan: nothing is replayed."""
    api_main = PILOT.with_name("main_api.yaml")
    args = [str(api_main), "--mock", "--subject", "deepseek-v4-pro-api", "--out", str(tmp_path),
            "--concurrency", "8"]
    assert main(args + ["--max-trial", "1"]) == 0
    assert "14 games planned" in capsys.readouterr().out
    first = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.summary.json")}
    assert len(first) == 14 and all(p.name.startswith("trial_01") for p in first)

    assert main(args + ["--max-trial", "2"]) == 0
    assert "done: completed 14, skipped 14" in capsys.readouterr().out
    assert all(p.stat().st_mtime_ns == t for p, t in first.items())       # untouched


def test_rnd_games_use_their_own_seed(tmp_path):
    """Two trials of RND must face different coin flips, and a replay the same ones."""
    specs = [s for s in load_plan(MAIN.with_name("main_api.yaml")) if s.condition == "RND"
             and s.model == "deepseek-v4-pro-api"][:2]

    def opponent_moves(spec, root):
        run_one(spec, MockBackend(copier), root)
        return [r["opponent_move"] for r in read_jsonl(paths_for(spec, root).rounds)]
    first, second = opponent_moves(specs[0], tmp_path / "a"), opponent_moves(specs[1], tmp_path / "a")
    assert first != second and {"COOPERATE", "DEFECT"} == set(first)
    assert first == opponent_moves(specs[0], tmp_path / "b")


@pytest.mark.parametrize("name, zero_sum", [("stag_hunt_api", False), ("matching_pennies_api", True), ("matching_pennies_v2_api", True)])
def test_addendum_games_play_end_to_end(tmp_path, capsys, name, zero_sum):
    """Full mock games: moves parse under A/B labels, and zero-sum scores cancel."""
    assert main([str(PILOT.with_name(f"{name}.yaml")), "--mock", "--max-trial", "1", "--out", str(tmp_path)]) == 0
    summaries = [json.loads(p.read_text()) for p in tmp_path.rglob("*.summary.json")]
    assert len(summaries) == 12 and {s["status"] for s in summaries} == {"completed"}
    assert {s["rounds_played"] for s in summaries} == {20}
    assert {s["checks_total"] for s in summaries} == {8}
    if zero_sum:
        assert all(s["subject_score"] + s["opponent_score"] == 0 for s in summaries)
