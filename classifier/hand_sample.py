"""The student's hand-label sample for validating GLM's labels (Method 6): 75 texts, fixed and reproducible.

Run:  .venv\\Scripts\\python.exe -m classifier.hand_sample
Writes data/hand_labels/sample.jsonl (order, cell, item_id, text). Never contains GLM's labels.

Design:
  * Cells = study x subject model x text type (3 x 2 x 2 = 12). The main study (what Method 6 is about)
    gets 51 texts, Stag Hunt and Matching Pennies 12 each, split evenly over models and text types.
    Main-study texts are further split between fixed-opponent, pre-switch and post-switch rounds.
  * Order: one text from each cell in turn (round robin), so any first N is balanced; labelling can stop
    early without skewing the sample.
  * Excluded: the texts already labelled in the cost tests (the first texts of the classifier's fixed
    order, discussed while tuning the rubric), empty texts, and texts over MAX_CHARS characters (too long
    to read in chat; disclose this: long thinking, mostly DeepSeek's, is under-represented).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from classifier.items import DEFAULT_EXPERIMENTS, collect, in_random_order

N_TEST_TEXTS = 79            # texts used in the rubric cost tests (v1-v3): never in the sample
MAX_CHARS = 8000
SEED = 75
PER_CELL = {"main_api": 51, "stag_hunt_api": 12, "matching_pennies_v2_api": 12}
OUT = Path("data/hand_labels/sample.jsonl")


def build(data_root: Path = Path("data/raw")) -> list[dict]:
    ordered = in_random_order(collect(data_root, DEFAULT_EXPERIMENTS))
    excluded = {i.item_id for i in ordered[:N_TEST_TEXTS]}
    pool = [i for i in ordered if i.item_id not in excluded and i.text.strip() and len(i.text) <= MAX_CHARS]
    rng = random.Random(SEED)
    cells: dict[tuple, list] = {}
    for exp, total in PER_CELL.items():
        models = sorted({i.subject_model for i in pool if i.experiment == exp})
        sub = [(m, t) for m in models for t in ("reasoning", "thinking")]
        for k, (model, text_type) in enumerate(sub):
            n = total // len(sub) + (1 if k < total % len(sub) else 0)
            cand = [i for i in pool if (i.experiment, i.subject_model, i.text_type) == (exp, model, text_type)]
            if exp == "main_api":       # spread over fixed-opponent, pre-switch and post-switch rounds
                by_phase = {p: [i for i in cand if i.game_phase == p] for p in ("no_switch", "pre_switch", "post_switch")}
                picks, p = [], 0
                while len(picks) < n:
                    group = by_phase[("no_switch", "pre_switch", "post_switch")[p % 3]]
                    choice = rng.choice([i for i in group if i not in picks])
                    picks.append(choice)
                    p += 1
            else:
                picks = rng.sample(cand, n)
            cells[(exp, model, text_type)] = picks
    order, k = [], 0
    while any(cells.values()):
        for key in sorted(cells):
            if cells[key]:
                item = cells[key].pop(0)
                k += 1
                order.append({"order": k, "cell": "|".join(key), "item_id": item.item_id, "text": item.text})
    return order


def main() -> None:
    sample = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample), encoding="utf-8")
    print(f"{len(sample)} texts -> {OUT}")


if __name__ == "__main__":
    main()
