"""Hand-label validation: kappa arithmetic and the join of hand labels with GLM labels."""

import json

import pytest

from classifier import validate as v


def test_kappa_perfect_and_chance():
    assert v.cohen_kappa([("A", "A"), ("B", "B")]) == 1.0
    # 50% agreement with 50/50 marginals on both sides = chance level
    assert v.cohen_kappa([("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]) == 0.0
    assert v.cohen_kappa([("A", "A"), ("A", "A")]) is None          # one label only: undefined


def test_kappa_textbook_value():
    # 2x2 table [[20, 5], [10, 15]]: p_o = 0.7, p_e = 0.5 -> kappa 0.4
    pairs = [("Y", "Y")] * 20 + [("Y", "N")] * 5 + [("N", "Y")] * 10 + [("N", "N")] * 15
    assert v.cohen_kappa(pairs) == pytest.approx(0.4)
    lo, hi = v.bootstrap_ci(pairs, n_boot=500)
    assert lo < 0.4 < hi


def write_jsonl(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_end_to_end_latest_answers_win_and_disagreements_listed(tmp_path):
    hand, labels = tmp_path / "hand", tmp_path / "labels"
    cells = ["main_api|m1|reasoning", "main_api|m2|thinking", "stag_hunt_api|m1|reasoning"]
    write_jsonl(hand / "sample.jsonl", [{"order": i + 1, "cell": cells[i % 3], "item_id": f"g:{i}", "text": "t"}
                                        for i in range(6)])
    gold = ["RECENT_MOVES", "SCORES", "OPPONENT_TYPE", "NEITHER", "RECENT_MOVES", "OPPONENT_TYPE"]
    write_jsonl(hand / "labels.jsonl", [{"order": 1, "label": "NEITHER"}] +            # corrected below
                [{"order": i + 1, "label": g} for i, g in enumerate(gold)])
    glm = list(gold)
    glm[3] = "OPPONENT_TYPE"                                                            # one disagreement
    write_jsonl(labels / "vX" / "labels.jsonl",
                [{"item_id": "g:0", "label": None, "parse_ok": False}] +               # failed, then retried
                [{"item_id": f"g:{i}", "label": g, "parse_ok": True, "evidence": "q"} for i, g in enumerate(glm)])
    assert v.main(["--version", "vX", "--hand", str(hand), "--labels", str(labels), "--out", str(tmp_path / "o"),
                   "--boot", "200"]) == 0
    s = json.loads((tmp_path / "o" / "hand_validation_vX.json").read_text())
    assert s["n_compared"] == 6 and s["agreement"] == pytest.approx(5 / 6)
    assert [d["order"] for d in s["disagreements"]] == [4]
    assert s["confusion"]["NEITHER"]["OPPONENT_TYPE"] == 1
    assert set(s["by_study"]) == {"main_api", "stag_hunt_api"}
    assert "Cohen's kappa" in (tmp_path / "o" / "hand_validation_vX.md").read_text()
