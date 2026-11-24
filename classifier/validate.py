"""Validate GLM's reasoning labels against the student's blind hand labels (Method 6 check).

Run:  .venv\\Scripts\\python.exe -m classifier.validate
Reads  data/hand_labels/{sample,labels}.jsonl and data/labels/<version>/labels.jsonl
Writes results/classifier/hand_validation_<version>.{json,md}

Reports Cohen's kappa (unweighted, four nominal labels) with a 95% bootstrap CI (texts resampled,
10,000 draws), raw agreement, the confusion table, kappa by text type and by study, and every
disagreement with GLM's evidence quote. Threshold: kappa >= 0.6 (frozen plan). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from classifier.rubric import DEFAULT_VERSION
from classifier.run import latest_labels, read_records

LABELS = ("RECENT_MOVES", "SCORES", "OPPONENT_TYPE", "NEITHER")
SHORT = {"RECENT_MOVES": "R", "SCORES": "S", "OPPONENT_TYPE": "O", "NEITHER": "N"}
THRESHOLD = 0.6
HAND_DIR = Path("data/hand_labels")
LABEL_DIR = Path("data/labels")
OUT_DIR = Path("results/classifier")


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Unweighted kappa = (p_o - p_e) / (1 - p_e). None if undefined (both raters used one label only)."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_ci(pairs, n_boot=10_000, seed=4910) -> tuple[float, float] | None:
    rng = random.Random(seed)
    ks = []
    for _ in range(n_boot):
        k = cohen_kappa([pairs[rng.randrange(len(pairs))] for _ in pairs])
        if k is not None:
            ks.append(k)
    if not ks:
        return None
    ks.sort()
    return ks[int(0.025 * len(ks))], ks[min(int(0.975 * len(ks)), len(ks) - 1)]


def join(hand_dir: Path, label_path: Path) -> list[dict]:
    """One row per hand-labelled text: the student's latest label and GLM's latest label."""
    sample = read_records(hand_dir / "sample.jsonl")
    hand = {r["order"]: r for r in read_records(hand_dir / "labels.jsonl")}     # latest answer wins
    glm = latest_labels(label_path)
    rows = []
    for s in sample:
        if s["order"] not in hand:
            continue
        g = glm.get(s["item_id"], {})
        study, model, text_type = s["cell"].split("|")
        rows.append({"order": s["order"], "item_id": s["item_id"], "study": study, "model": model,
                     "text_type": text_type, "hand": hand[s["order"]]["label"],
                     "glm": g.get("label") if g.get("parse_ok") else None,
                     "evidence": g.get("evidence"), "text": s["text"]})
    return rows


def summarise(rows: list[dict], n_boot: int = 10_000) -> dict:
    usable = [r for r in rows if r["glm"] in LABELS]
    pairs = [(r["hand"], r["glm"]) for r in usable]
    k = cohen_kappa(pairs)
    ci = bootstrap_ci(pairs, n_boot) if pairs else None

    def sub(key):
        out = {}
        for v in sorted({r[key] for r in usable}):
            p = [(r["hand"], r["glm"]) for r in usable if r[key] == v]
            out[v] = {"n": len(p), "kappa": cohen_kappa(p), "agreement": sum(a == b for a, b in p) / len(p)}
        return out

    return {
        "n_hand": len(rows), "n_compared": len(pairs), "missing_glm": [r["item_id"] for r in rows if r not in usable],
        "kappa": k, "kappa_ci95": ci, "threshold": THRESHOLD,
        "passes": None if k is None or ci is None else k >= THRESHOLD,
        "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
        "confusion": {h: {g: sum(1 for a, b in pairs if (a, b) == (h, g)) for g in LABELS} for h in LABELS},
        "hand_counts": dict(Counter(a for a, _ in pairs)), "glm_counts": dict(Counter(b for _, b in pairs)),
        "by_text_type": sub("text_type"), "by_study": sub("study"), "by_model": sub("model"),
        "disagreements": [{k2: r[k2] for k2 in ("order", "item_id", "study", "model", "text_type", "hand", "glm",
                                                 "evidence")} for r in usable if r["hand"] != r["glm"]],
    }


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def markdown(s: dict, version: str, rows: list[dict]) -> str:
    ci = s["kappa_ci95"]
    lines = [f"# GLM labels vs hand labels ({version})", "",
             f"{s['n_compared']} of {s['n_hand']} hand-labelled texts compared (blind; student labelled first).", "",
             f"* **Cohen's kappa: {fmt(s['kappa'])}** (95% bootstrap CI {fmt(ci[0]) if ci else 'n/a'} to "
             f"{fmt(ci[1]) if ci else 'n/a'}); threshold {THRESHOLD}: "
             f"**{'met' if s['passes'] else 'not met'}**",
             f"* Raw agreement: {fmt(s['agreement'])}", ""]
    if s["missing_glm"]:
        lines += [f"Texts without a usable GLM label (left out): {', '.join(s['missing_glm'])}", ""]
    lines += ["## Confusion table (rows = hand, columns = GLM)", "",
              "| hand \\ GLM | " + " | ".join(LABELS) + " | total |", "|---" * (len(LABELS) + 2) + "|"]
    for h in LABELS:
        row = s["confusion"][h]
        lines.append(f"| {h} | " + " | ".join(str(row[g]) for g in LABELS) + f" | {sum(row.values())} |")
    lines.append("| total | " + " | ".join(str(sum(s["confusion"][h][g] for h in LABELS)) for g in LABELS)
                 + f" | {s['n_compared']} |")
    for title, key in (("text type", "by_text_type"), ("study", "by_study"), ("subject model", "by_model")):
        lines += ["", f"## By {title}", "", "| | n | kappa | agreement |", "|---|---|---|---|"]
        lines += [f"| {v} | {d['n']} | {fmt(d['kappa'])} | {fmt(d['agreement'])} |" for v, d in s[key].items()]
    lines += ["", "Subgroup kappas rest on few texts; read them as descriptive only.", "",
              "## Disagreements", "", "| # | study | model | text | hand | GLM | GLM's evidence |",
              "|---|---|---|---|---|---|---|"]
    for d in s["disagreements"]:
        ev = (d["evidence"] or "").replace("|", "/").replace("\n", " ")
        ev = ev if len(ev) <= 160 else ev[:157] + "..."
        lines.append(f"| {d['order']} | {d['study']} | {d['model']} | {d['text_type']} | {SHORT[d['hand']]} | "
                     f"{SHORT[d['glm']]} | {ev} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--hand", type=Path, default=HAND_DIR)
    ap.add_argument("--labels", type=Path, default=LABEL_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args(argv)
    rows = join(args.hand, args.labels / args.version / "labels.jsonl")
    s = summarise(rows, args.boot)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"hand_validation_{args.version}"
    stem.with_suffix(".json").write_text(json.dumps({"version": args.version, **s}, indent=2), encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(s, args.version, rows), encoding="utf-8")
    ci = s["kappa_ci95"]
    print(f"kappa {fmt(s['kappa'])} (95% CI {fmt(ci[0]) if ci else 'n/a'}-{fmt(ci[1]) if ci else 'n/a'}), "
          f"agreement {fmt(s['agreement'])}, n={s['n_compared']} -> {stem}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
