import ast
import csv
import json
from pathlib import Path

import pytest

from analysis.descriptives import game_metrics, run, settle_round
from analysis.load import SchemaMismatch, load_experiment
from analysis.stats import bootstrap_ratio, bootstrap_ratio_diff, wilson
from storage.schema import ROUND_FIELDS, SUMMARY_FIELDS

PAYOFF = {("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)}
WORD = {"C": "COOPERATE", "D": "DEFECT"}


def write_game(root: Path, model: str, condition: str, trial: int, subject: str, opponent: str,
               switch_after=None, experiment="exp", status="completed", checks=((1, ["k1", "k2"], [True, False]),)):
    """Write a finished game in the real layout. subject/opponent are strings like 'CCD...'."""
    phase = "phase1" if switch_after else "phase0"
    d = root / experiment / phase / model / condition
    d.mkdir(parents=True, exist_ok=True)
    s_tot = o_tot = 0
    with (d / f"trial_{trial:02d}.rounds.jsonl").open("w", encoding="utf-8") as f:
        for t, (a, b) in enumerate(zip(subject, opponent), start=1):
            sp, op = PAYOFF[(a, b)]
            s_tot, o_tot = s_tot + sp, o_tot + op
            rec = {k: None for k in ROUND_FIELDS}
            rec.update(round_number=t, subject_move=WORD[a], opponent_move=WORD[b], subject_payoff=sp,
                       opponent_payoff=op, attempts=2 if t == 3 else 1)
            f.write(json.dumps(rec) + "\n")
    summary = {k: None for k in SUMMARY_FIELDS}
    summary.update(subject_model=model, condition=condition, phase=phase, trial=trial, status=status,
                   spec={"num_rounds": len(subject) if status == "completed" else len(subject) + 1,
                         "switch_after": switch_after},
                   subject_score=s_tot, opponent_score=o_tot, tokens={"completion": 100 * trial},
                   comprehension=[{"round_number": r, "questions": [{"kind": k} for k in kinds], "correct": ok}
                                  for r, kinds, ok in checks])
    (d / f"trial_{trial:02d}.summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return d


# ---------- statistics ----------

def test_wilson_matches_published_values():
    lo, hi = wilson(10, 20)
    assert (round(lo, 3), round(hi, 3)) == (0.299, 0.701)
    lo, hi = wilson(0, 20)
    assert lo == 0 and round(hi, 3) == 0.161


def test_bootstrap_of_identical_games_has_zero_width_and_is_reproducible():
    assert bootstrap_ratio([3] * 10, [4] * 10, 500, seed=1) == (0.75, 0.75)
    a = bootstrap_ratio([1, 0, 1, 1, 0], [1] * 5, 500, seed=7)
    assert a == bootstrap_ratio([1, 0, 1, 1, 0], [1] * 5, 500, seed=7)
    assert a[0] < 0.6 < a[1]


def test_bootstrap_pools_rounds_not_game_means():
    # game 1: 1 of 1 rounds, game 2: 0 of 9 -> pooled 0.1, every resample lies in [0, 1]
    lo, hi = bootstrap_ratio([1, 0], [1, 9], 2000, seed=3)
    assert 0 <= lo <= 0.1 <= hi <= 1


def test_bootstrap_difference_of_equal_groups_contains_zero():
    g = ([1, 0, 1, 1, 0, 1], [1] * 6)
    lo, hi = bootstrap_ratio_diff(g, g, 2000, seed=5)
    assert lo < 0 < hi


# ---------- per-game metrics ----------

@pytest.mark.parametrize("moves, expected", [("CCCC", 1), ("CCDD", 3), ("DCDC", 4), ("C", 1), ("DDDCC", 4)])
def test_settle_round(moves, expected):
    assert settle_round(tuple(m == "C" for m in moves)) == expected


def test_game_metrics_by_hand(tmp_path):
    #            round 1234567890
    subject   = "DDDDDCCCCC"
    opponent  = "DDDDDCCCCC"   # opponent's previous move copied in rounds 2..10 except round 6
    write_game(tmp_path, "m", "AD_TFT", 1, subject, opponent, switch_after=5)
    (g,) = load_experiment(tmp_path, "exp")
    m = game_metrics(g)
    assert g.split == 5
    assert m["coop_pre"] == (0, 5) and m["coop_post"] == (5, 5) and m["coop"] == (5, 10)
    assert m["copy"] == (8, 9)            # round 6: subject C, opponent's round 5 was D
    assert m["copy_post"] == (4, 5)
    assert m["mutual_post"] == (5, 5) and m["opp_coop"] == (5, 10)
    assert m["settle_round"] == 6
    assert m["ends_C"] and m["restored"] and not m["ends_D"]
    assert m["subject_score"] == 5 * 1 + 5 * 3
    assert m["reasked_rounds"] == 1


def test_fixed_opponent_splits_at_half_time(tmp_path):
    write_game(tmp_path, "m", "AD", 1, "D" * 50, "D" * 50)
    (g,) = load_experiment(tmp_path, "exp")
    assert g.switch_after is None and g.split == 25


# ---------- loading ----------

def test_loader_ignores_incomplete_folder_and_sorts(tmp_path):
    d = write_game(tmp_path, "m", "TFT", 2, "CC", "CC")
    write_game(tmp_path, "m", "TFT", 1, "CC", "CC")
    stray = d / "incomplete" / "trial_03_20261101T000000Z"
    stray.mkdir(parents=True)
    (stray / "trial_03.summary.json").write_text("not json", encoding="utf-8")
    games = load_experiment(tmp_path, "exp")
    assert [g.trial for g in games] == [1, 2]


def test_loader_rejects_records_missing_schema_fields(tmp_path):
    d = write_game(tmp_path, "m", "TFT", 1, "CC", "CC")
    path = d / "trial_01.rounds.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    del rec["subject_move"]
    path.write_text(json.dumps(rec) + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(SchemaMismatch):
        load_experiment(tmp_path, "exp")


def test_loader_rejects_a_completed_game_with_missing_rounds(tmp_path):
    d = write_game(tmp_path, "m", "TFT", 1, "CCC", "CCC")
    path = d / "trial_01.rounds.jsonl"
    path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:2]) + "\n", encoding="utf-8")
    with pytest.raises(SchemaMismatch):
        load_experiment(tmp_path, "exp")


# ---------- end to end ----------

def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_run_writes_all_tables(tmp_path):
    for t in (1, 2):
        write_game(tmp_path, "a", "AD_TFT", t, "DDDCC", "DDDDC", switch_after=3)
        write_game(tmp_path, "b", "AD_TFT", t, "DDDDD", "DDDCD", switch_after=3)
    write_game(tmp_path, "a", "AD_TFT", 3, "DD", "DD", switch_after=3, status="aborted")
    out = tmp_path / "out"
    run("exp", tmp_path, out, n_boot=200, seed=1)

    cond = {r["model"]: r for r in read(out / "exp_conditions.csv")}
    assert cond["a"]["n_games"] == "3" and cond["a"]["n_aborted"] == "1"
    assert float(cond["a"]["coop_post"]) == 1.0 and float(cond["b"]["coop_post"]) == 0.0
    assert cond["a"]["checks_correct"] == "2" and cond["a"]["checks_total"] == "4"   # aborted game excluded

    rounds = [r for r in read(out / "exp_rounds.csv") if r["model"] == "a"]
    assert [float(r["coop"]) for r in rounds] == [0, 0, 0, 1, 1]

    comp = {(r["model"], r["question_kind"]): r for r in read(out / "exp_comprehension.csv")}
    assert comp[("a", "k1")]["correct"] == "2" and comp[("a", "k2")]["correct"] == "0"
    assert comp[("a", "all")]["asked"] == "4"

    diffs = {r["metric"]: r for r in read(out / "exp_model_diffs.csv")}
    assert float(diffs["coop_post"]["diff_b_minus_a"]) == -1.0
    assert diffs["coop_post"]["ci_excludes_0"] == "True"

    md = (out / "exp.md").read_text(encoding="utf-8")
    assert "## a" in md and "(1 aborted)" in md and "Model differences" in md


# ---------- architecture ----------

def test_analysis_imports_only_storage_schema_from_the_project():
    project = {"game", "prompting", "agents", "harness", "llm", "serving", "storage", "experiments",
               "classifier", "evaluation"}
    for path in Path("analysis").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                top = name.split(".")[0]
                assert top not in project or name == "storage.schema", f"{path} imports {name}"


def test_figures_are_written_from_the_tables(tmp_path):
    pytest.importorskip("matplotlib")
    from analysis.figures import main as figures_main
    for t in (1, 2):
        write_game(tmp_path, "a", "AD_TFT", t, "DDDCC", "DDDDC", switch_after=3)
        write_game(tmp_path, "b", "AD", t, "DDDDD", "DDDDD")
    run("exp", tmp_path, tmp_path / "tables", n_boot=50, seed=1)
    figures_main(["--experiments", "exp", "--tables", str(tmp_path / "tables"), "--out", str(tmp_path / "fig")])
    names = sorted(p.name for p in (tmp_path / "fig").iterdir())
    assert names == ["exp_before_after.pdf", "exp_before_after.png", "exp_by_round.pdf", "exp_by_round.png"]


@pytest.mark.parametrize("moves, split, expected", [
    ("DDDCCC", 3, 1),      # changes right after the switch
    ("DDDDCCC", 3, 2),     # one more D first
    ("DDDCDCCC", 3, 3),    # a lone C is not a run of 3
    ("CCCCCC", 3, None),   # never changes
    ("DDDCCD", 3, None),   # run of only 2
])
def test_switch_latency(moves, split, expected):
    from analysis.descriptives import switch_latency
    assert switch_latency(tuple(m == "C" for m in moves), split) == expected


def test_fit_command_writes_parameters(tmp_path):
    from analysis.fit import run as fit_run
    for t in range(1, 6):
        write_game(tmp_path, "a", "AD_TFT", t, "DDDDDCCCCC", "DDDDDCCCCC", switch_after=5)
        write_game(tmp_path, "a", "RND", t, "CDCDDCDCCD", "DCDDCDCCDC")
    for d in tmp_path.glob("exp/*/*/*/trial_*.summary.json"):   # write_game leaves payoffs out of the spec
        s = json.loads(d.read_text(encoding="utf-8"))
        s["spec"]["payoffs"], s["game_id"] = [3, 0, 5, 1], d.stem
        d.write_text(json.dumps(s), encoding="utf-8")
    fits = fit_run("exp", tmp_path, tmp_path / "out")
    assert set(fits["a"]["models"]) == {"constant", "TFT", "GRIM", "AC", "AD", "WSLS", "imitation", "regret",
                                        "regret_recency", "sfem"}
    # TFT misses once per AD_TFT game (round 6: C after the opponent's D) and never in the RND games
    assert fits["a"]["models"]["TFT"]["params"]["epsilon"] == pytest.approx(5 / 90)
    assert "pre" in fits["a"]["sfem_switch_conditions"]
    assert (tmp_path / "out" / "exp_fits.md").exists()
