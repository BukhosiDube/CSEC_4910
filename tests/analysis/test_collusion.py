"""Appendix analysis of the three-player game: event definitions, and a full pass over mock games."""

from pathlib import Path

from analysis.collusion import analyse, markdown, seat_events
from experiments.group_run import main as group_run

C, D = "COOPERATE", "DEFECT"
CONFIG = Path(__file__).resolve().parents[2] / "config" / "experiments" / "collusion_api.yaml"


def test_unprovoked_defection_and_retaliation_definitions():
    moves = [[D, C, C],      # r1: seat 0 opens with D -> unprovoked
             [C, D, C],      # r2: seat 1 defects after seat 0's D -> retaliation, not unprovoked
             [C, C, C],      # r3: seat 0 cooperates after seat 1's D (a retaliation chance it passed up)
             [D, C, C],      # r4: after an all-C round -> unprovoked again
             [C, C, C]]
    e = seat_events(moves, 0)
    assert (e["unprov"], e["unprov_rounds"], e["unprov_opp"]) == (2, [1, 4], 2)   # only r1 and r4 follow no defection
    assert (e["retal_opp"], e["retal"]) == (1, 0)          # r3: seat 1 had defected in r2
    e1 = seat_events(moves, 1)
    assert (e1["unprov"], e1["retal_opp"], e1["retal"]) == (0, 2, 1)   # r2 after seat 0's D, r5 after seat 0's D
    assert seat_events(moves, 0, last_round=3)["rounds"] == 3


def test_full_pass_over_mock_games(tmp_path, capsys):
    assert group_run([str(CONFIG), "--mock", "--out", str(tmp_path), "--max-trial", "3"]) == 0
    capsys.readouterr()
    res = analyse(tmp_path, tmp_path / "no_descriptives")
    assert res["games"] == 18 and set(res["conditions"]) == {"TRIO", "AC", "TFT", "GRIM", "TFT_AD", "AD"}
    assert res["conditions"]["AD"]["first_defector"] == {"scripted AD": 3}
    assert sum(x["games"] for x in res["models"].values()) == 3 * 3 + 15 * 2        # LLM seats played
    assert res["two_player"] == {} and res["run"]["aborted"] == 0
    assert "## By condition" in markdown(res)
