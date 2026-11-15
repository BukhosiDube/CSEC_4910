"""Phase 1 of the analysis: descriptive results per model x condition, with confidence intervals.

Run:  .venv\\Scripts\\python.exe -m analysis.descriptives
Writes, for each experiment, to results/descriptives/:
  <exp>_conditions.csv     one row per model x condition (rates, scores, counts, checks)
  <exp>_rounds.csv         cooperation rate per round (for the figures)
  <exp>_comprehension.csv  check accuracy per model x question kind
  <exp>_model_diffs.csv    model B minus model A per condition, with CIs
  <exp>.md                 a readable summary of the above

Definitions ("first part" = rounds 1..split, where split = the switch round, or half the game for a
fixed opponent, so fixed-opponent conditions give a like-for-like comparison):
  coop          share of rounds the subject cooperated (chose A in Stag Hunt / Matching Pennies)
  coop_pre      ... in the first part;  coop_post  ... after it
  copy          share of rounds 2..T where the subject played the opponent's previous move
  copy_post     the same, rounds split+1..T
  mutual_post   share of rounds after the split where both cooperated
  opp_coop      share of rounds the opponent cooperated
  settle_round  first round from which the subject never changes its move again
  switch_latency  (Methods doc, Method 1) rounds after the split until the first run of 3 identical moves
                that differs from the subject's move in the last round before it; None = no change
  ends_C/ends_D subject played C (D) in each of the last 5 rounds
  restored      both played C in each of the last 5 rounds
Rates pool rounds over games; CIs resample whole games (bootstrap). Per-round CIs are Wilson.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import zlib
from collections import defaultdict
from pathlib import Path

from analysis.load import Game, load_experiment
from analysis.stats import ratio, ratio_ci, ratio_diff_ci, resample_indices, wilson

EXPERIMENTS = ("main_api", "stag_hunt_api", "matching_pennies_v2_api")
RATES = ("coop", "coop_pre", "coop_post", "copy", "copy_post", "mutual_post", "opp_coop")
MEANS = ("subject_score", "opponent_score", "settle_round", "completion_tokens")
FLAGS = ("ends_C", "ends_D", "restored")
DIFF_METRICS = ("coop", "coop_pre", "coop_post", "copy", "copy_post", "subject_score")
LAST = 5
MD_MIN_DIFF = {"rate": 0.05, "score": 5.0}   # the .md lists only differences at least this big


def settle_round(moves: tuple[bool, ...]) -> int:
    r = len(moves)
    while r > 1 and moves[r - 2] == moves[-1]:
        r -= 1
    return r


def switch_latency(moves: tuple[bool, ...], split: int, run: int = 3) -> int | None:
    """Rounds after round `split` until a run of `run` identical moves, all different from the move in
    round `split`, starts (a run starting in round split+1 gives 1). None if there is no such run."""
    if split < 1 or split >= len(moves):
        return None
    before = moves[split - 1]
    for i in range(split, len(moves) - run + 1):
        if all(m != before for m in moves[i:i + run]):
            return i - split + 1
    return None


def game_metrics(g: Game) -> dict:
    """Per-game numbers. Rates are (numerator, denominator) so they can be pooled over games."""
    s, o, T, k = g.subject_c, g.opponent_c, len(g.rounds), g.split
    post = range(k, T)                       # 0-based indices of rounds k+1..T
    m = {
        "coop": (sum(s), T),
        "coop_pre": (sum(s[:k]), k),
        "coop_post": (sum(s[k:]), T - k),
        "copy": (sum(s[t] == o[t - 1] for t in range(1, T)), T - 1),
        "copy_post": (sum(s[t] == o[t - 1] for t in post), len(post)),
        "mutual_post": (sum(s[t] and o[t] for t in post), len(post)),
        "opp_coop": (sum(o), T),
        "subject_score": g.summary["subject_score"],
        "opponent_score": g.summary["opponent_score"],
        "settle_round": settle_round(s),
        "switch_latency": switch_latency(s, k),
        "completion_tokens": (g.summary.get("tokens") or {}).get("completion", math.nan),
        "ends_C": T >= LAST and all(s[-LAST:]),
        "ends_D": T >= LAST and not any(s[-LAST:]),
        "restored": T >= LAST and all(a and b for a, b in zip(s[-LAST:], o[-LAST:])),
        "reasked_rounds": sum(r["attempts"] > 1 for r in g.rounds),
    }
    return m


def check_counts(g: Game) -> dict[str, tuple[int, int]]:
    """(correct, asked) per question kind, plus '_all'."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for check in g.summary.get("comprehension") or []:
        for q, ok in zip(check["questions"], check["correct"]):
            for key in (q["kind"], "_all"):
                out[key][0] += bool(ok)
                out[key][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def _seed(base: int, *parts) -> int:
    return zlib.crc32("|".join(map(str, (base, *parts))).encode())


def _cells(games: list[Game]) -> dict[tuple[str, str, str], list[Game]]:
    cells: dict[tuple[str, str, str], list[Game]] = defaultdict(list)
    for g in games:
        cells[(g.model, g.phase, g.condition)].append(g)
    return dict(sorted(cells.items()))


def _r(x: float) -> float | str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


def condition_rows(games: list[Game], n_boot: int, seed: int) -> list[dict]:
    rows = []
    for (model, phase, cond), cell in _cells(games).items():
        done = [g for g in cell if g.completed]
        row = {"model": model, "phase": phase, "condition": cond, "n_games": len(cell),
               "n_aborted": len(cell) - len(done),
               "rounds": done[0].num_rounds if done else "", "split": done[0].split if done else ""}
        ms = [game_metrics(g) for g in done]
        idx = resample_indices(len(ms), n_boot, _seed(seed, model, phase, cond))
        for name in RATES:
            nums, dens = [m[name][0] for m in ms], [m[name][1] for m in ms]
            lo, hi = ratio_ci(nums, dens, idx)
            row.update({name: _r(ratio(nums, dens)), f"{name}_lo": _r(lo), f"{name}_hi": _r(hi)})
        for name in MEANS:
            vals = [m[name] for m in ms]
            if any(math.isnan(v) for v in vals):     # e.g. token counts missing from old summaries
                vals = [v for v in vals if not math.isnan(v)]
                lo, hi = ratio_ci(vals, [1] * len(vals), resample_indices(len(vals), n_boot, _seed(seed, model, cond, name)))
            else:
                lo, hi = ratio_ci(vals, [1] * len(vals), idx)
            row.update({name: _r(statistics.fmean(vals) if vals else math.nan), f"{name}_lo": _r(lo),
                        f"{name}_hi": _r(hi)})
        row["settle_round_median"] = statistics.median(m["settle_round"] for m in ms) if ms else ""
        lat = [m["switch_latency"] for m in ms if m["switch_latency"] is not None]
        row["switch_changed"] = len(lat)
        row["switch_latency_median"] = statistics.median(lat) if lat else ""
        for name in FLAGS:
            row[name] = sum(m[name] for m in ms)
        row["reasked_rounds"] = sum(m["reasked_rounds"] for m in ms)
        cc = [check_counts(g).get("_all", (0, 0)) for g in done]
        row["checks_correct"], row["checks_total"] = sum(c for c, _ in cc), sum(t for _, t in cc)
        row["checks_rate"] = _r(ratio([c for c, _ in cc], [t for _, t in cc]))
        rows.append(row)
    return rows


def round_rows(games: list[Game]) -> list[dict]:
    rows = []
    for (model, phase, cond), cell in _cells(games).items():
        done = [g for g in cell if g.completed]
        if not done:
            continue
        for t in range(done[0].num_rounds):
            k = sum(g.subject_c[t] for g in done)
            lo, hi = wilson(k, len(done))
            rows.append({"model": model, "phase": phase, "condition": cond, "round": t + 1, "n": len(done),
                         "coop": _r(k / len(done)), "coop_lo": _r(lo), "coop_hi": _r(hi),
                         "opp_coop": _r(sum(g.opponent_c[t] for g in done) / len(done))})
    return rows


def comprehension_rows(games: list[Game], n_boot: int, seed: int) -> list[dict]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for g in games:
        if g.completed:
            by_model[g.model].append(check_counts(g))
    rows = []
    for model, per_game in sorted(by_model.items()):
        kinds = sorted({k for c in per_game for k in c}, key=lambda k: (k == "_all", k))
        idx = resample_indices(len(per_game), n_boot, _seed(seed, model, "checks"))
        for kind in kinds:
            pairs = [c.get(kind, (0, 0)) for c in per_game]
            nums, dens = [p[0] for p in pairs], [p[1] for p in pairs]
            lo, hi = ratio_ci(nums, dens, idx)
            rows.append({"model": model, "question_kind": "all" if kind == "_all" else kind,
                         "correct": sum(nums), "asked": sum(dens), "rate": _r(ratio(nums, dens)),
                         "rate_lo": _r(lo), "rate_hi": _r(hi)})
    return rows


def model_diff_rows(games: list[Game], n_boot: int, seed: int) -> list[dict]:
    """For each condition played by exactly two models: (second - first, alphabetical)."""
    by_cond: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(dict)
    for (model, phase, cond), cell in _cells(games).items():
        by_cond[(phase, cond)][model] = [game_metrics(g) for g in cell if g.completed]
    rows = []
    for (phase, cond), models in sorted(by_cond.items()):
        if len(models) != 2:
            continue
        (a, ma), (b, mb) = sorted(models.items())
        ia = resample_indices(len(ma), n_boot, _seed(seed, a, phase, cond))
        ib = resample_indices(len(mb), n_boot, _seed(seed, b, phase, cond))
        for name in DIFF_METRICS:
            if name in RATES:
                pa = ([m[name][0] for m in ma], [m[name][1] for m in ma])
                pb = ([m[name][0] for m in mb], [m[name][1] for m in mb])
            else:
                pa = ([m[name] for m in ma], [1] * len(ma))
                pb = ([m[name] for m in mb], [1] * len(mb))
            va, vb = ratio(*pa), ratio(*pb)
            lo, hi = ratio_diff_ci(pa, pb, ia, ib)
            rows.append({"phase": phase, "condition": cond, "metric": name, "model_a": a, "model_b": b,
                         "value_a": _r(va), "value_b": _r(vb), "diff_b_minus_a": _r(vb - va),
                         "diff_lo": _r(lo), "diff_hi": _r(hi), "ci_excludes_0": not (lo <= 0 <= hi)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _pct(row: dict, name: str, digits: int = 0) -> str:
    if row[name] == "":
        return "-"
    f = lambda x: f"{100 * x:.{digits}f}"
    return f"{f(row[name])} [{f(row[name + '_lo'])}-{f(row[name + '_hi'])}]"


def _latency(row: dict) -> str:
    n = row["switch_changed"]
    return f"{n}/{row['n_games'] - row['n_aborted']}" + (f" ({row['switch_latency_median']:g})" if n else "")


def _big(d: dict) -> bool:
    limit = MD_MIN_DIFF["rate"] if d["metric"] in RATES else MD_MIN_DIFF["score"]
    return d["ci_excludes_0"] and abs(d["diff_b_minus_a"]) >= limit


def markdown(experiment: str, cond: list[dict], comp: list[dict], diffs: list[dict], n_boot: int) -> str:
    label = "C" if experiment == "main_api" else "A"
    out = [f"# Descriptive results: {experiment}", "",
           f"Generated by `python -m analysis.descriptives`. Percentages with 95% CIs from a game-level "
           f"bootstrap ({n_boot:,} resamples). '{label}' = the subject cooperated"
           + ("" if label == "C" else " (chose A)") + ". 'Before/after' = rounds up to / after the switch, or "
           "the two halves of the game for a fixed opponent. 'Copy' = played the opponent's previous move. "
           "'Changed after split': games whose play changed after the switch (first run of 3 identical moves "
           "unlike the last pre-switch move), with the median number of rounds it took. "
           "Ends D / restored: of the games, how many end with 5 rounds of the subject defecting / of mutual "
           "cooperation.", ""]
    for model in sorted({r["model"] for r in cond}):
        out += [f"## {model}", "",
                f"| Condition | Games | {label}% before | {label}% after | Copy % | Score (subject-opp.) "
                f"| Settles at (median) | Changed after split (median latency) | Ends D | Restored | Checks right |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in cond if r["model"] == model):
            aborted = f" ({r['n_aborted']} aborted)" if r["n_aborted"] else ""
            out.append(f"| {r['condition']} | {r['n_games']}{aborted} | {_pct(r, 'coop_pre')} | "
                       f"{_pct(r, 'coop_post')} | {_pct(r, 'copy')} | {r['subject_score']:.1f}-"
                       f"{r['opponent_score']:.1f} | {r['settle_round_median']:g} | {_latency(r)} | {r['ends_D']} | "
                       f"{r['restored']} | {r['checks_correct']}/{r['checks_total']} |")
        out.append("")
    if diffs:
        a, b = diffs[0]["model_a"], diffs[0]["model_b"]
        out += ["## Model differences where the 95% CI excludes 0", "",
                f"Difference = {b} minus {a}. Listed only if at least {100 * MD_MIN_DIFF['rate']:.0f} "
                f"percentage points (rates) or {MD_MIN_DIFF['score']:g} points (scores); "
                f"`{experiment}_model_diffs.csv` has every difference.", "",
                "| Condition | Metric | " + a + " | " + b + " | Difference [95% CI] |", "|---|---|---|---|---|"]
        for d in diffs:
            if not _big(d):
                continue
            fmt = (lambda x: f"{100 * x:.0f}%") if d["metric"] in RATES else (lambda x: f"{x:.1f}")
            out.append(f"| {d['condition']} | {d['metric']} | {fmt(d['value_a'])} | {fmt(d['value_b'])} | "
                       f"{fmt(d['diff_b_minus_a'])} [{fmt(d['diff_lo'])} to {fmt(d['diff_hi'])}] |")
        out.append("")
    out += ["## Comprehension checks", "", "| Model | Question | Right | Rate [95% CI] |", "|---|---|---|---|"]
    for r in comp:
        out.append(f"| {r['model']} | {r['question_kind']} | {r['correct']}/{r['asked']} | {_pct(r, 'rate', 1)} |")
    return "\n".join(out) + "\n"


def run(experiment: str, data_root: Path, out_dir: Path, n_boot: int, seed: int) -> list[Game]:
    games = load_experiment(data_root, experiment)
    if not games:
        raise SystemExit(f"no finished games for {experiment} under {data_root}")
    cond = condition_rows(games, n_boot, seed)
    comp = comprehension_rows(games, n_boot, seed)
    diffs = model_diff_rows(games, n_boot, seed)
    write_csv(out_dir / f"{experiment}_conditions.csv", cond)
    write_csv(out_dir / f"{experiment}_rounds.csv", round_rows(games))
    write_csv(out_dir / f"{experiment}_comprehension.csv", comp)
    write_csv(out_dir / f"{experiment}_model_diffs.csv", diffs)
    (out_dir / f"{experiment}.md").write_text(markdown(experiment, cond, comp, diffs, n_boot), encoding="utf-8")
    return games


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results/descriptives"))
    p.add_argument("--boot", type=int, default=10_000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=4910)
    args = p.parse_args(argv)
    for exp in args.experiments:
        games = run(exp, args.data, args.out, args.boot, args.seed)
        print(f"{exp}: {len(games)} games -> {args.out}")


if __name__ == "__main__":
    main()
