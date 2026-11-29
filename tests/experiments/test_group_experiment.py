"""Three-player experiment: plan, seat rotation, files written, finished games skipped."""

import json
from collections import Counter
from pathlib import Path

from experiments.group_plan import SCRIPTED, load_group_plan, seat_order
from experiments.group_run import main
from storage.schema import GROUP_CALL_FIELDS, GROUP_ROUND_FIELDS, GROUP_SUMMARY_FIELDS

CONFIG = Path(__file__).resolve().parents[2] / "config" / "experiments"
LLMS = ["ds", "qw", "ki"]


def test_plan_size_settings_and_ids():
    specs = load_group_plan(CONFIG / "collusion_api.yaml")
    assert len(specs) == 120 and len({s.game_id for s in specs}) == 120
    assert Counter(s.condition for s in specs) == {c: 20 for c in ("TRIO", "AC", "AD", "TFT", "GRIM", "TFT_AD")}
    s = specs[0]
    assert s.prompt_version == "group_pd_v1" and s.num_rounds == 50 and s.max_tokens == 32768
    assert s.payoff.payoffs(("COOPERATE",) * 3) is not None and s.cooperate == (0, 1.5, 3)
    assert {x.switch_after for x in specs if x.condition == "TFT_AD"} == {25}
    assert {x.switch_after for x in specs if x.condition != "TFT_AD"} == {None}
    assert {len(set(x.seats)) for x in specs} == {3}
    smoke = load_group_plan(CONFIG / "smoke_collusion_api.yaml")
    assert [x.condition for x in smoke] == ["TRIO", "TFT_AD"]


def test_trio_rotates_through_all_seat_orders():
    assert len({seat_order("TRIO", t, LLMS) for t in range(1, 7)}) == 6


def test_scripted_conditions_balance_pairs_seats_and_order_over_18_trials():
    arr = [seat_order("TFT", t, LLMS) for t in range(1, 19)]
    assert len(set(arr)) == 18
    assert Counter(a.index(SCRIPTED + "TFT") for a in arr) == {0: 6, 1: 6, 2: 6}
    assert Counter(frozenset(a) - {SCRIPTED + "TFT"} for a in arr) == {
        frozenset(p): 6 for p in (("ds", "qw"), ("ds", "ki"), ("qw", "ki"))}
    assert Counter(m for a in arr for m in a if m in LLMS) == {"ds": 12, "qw": 12, "ki": 12}


def test_mock_run_writes_files_then_skips(tmp_path, capsys):
    args = [str(CONFIG / "collusion_api.yaml"), "--mock", "--out", str(tmp_path), "--max-trial", "1"]
    assert main(args) == 0
    games = sorted(tmp_path.glob("collusion_api/*/trial_01.summary.json"))
    assert len(games) == 6
    summary = json.loads((tmp_path / "collusion_api/TFT_AD/trial_01.summary.json").read_text(encoding="utf-8"))
    assert tuple(summary) == GROUP_SUMMARY_FIELDS and summary["rounds_played"] == 50
    assert sum("scripted:TFT_AD" == p for p in summary["players"]) == 1
    rounds = [json.loads(l) for l in (tmp_path / "collusion_api/TFT_AD/trial_01.rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rounds) == 50 and tuple(rounds[0]) == GROUP_ROUND_FIELDS
    scripted = summary["players"].index("scripted:TFT_AD")
    assert {r["moves"][scripted] for r in rounds[25:]} == {"DEFECT"}
    calls = [json.loads(l) for l in (tmp_path / "collusion_api/TRIO/trial_01.calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert tuple(calls[0]) == GROUP_CALL_FIELDS and {c["seat"] for c in calls} == {0, 1, 2}
    assert "P1 =" in (tmp_path / "collusion_api/TRIO/trial_01.transcript.txt").read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(args) == 0
    assert "skipped 6" in capsys.readouterr().out
