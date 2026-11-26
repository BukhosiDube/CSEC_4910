"""Method 7: do GLM's inferred strategies predict unseen games better than the three hypotheses?

Run:  .venv\\Scripts\\python.exe -m analysis.evaluator
Reads results/evaluator/main/ (written by `python -m evaluation.run main infer/score`) and the logged games.
Writes results/models/main_api_evaluator.json and .md.

For every fold GLM answered, every Phase 2 candidate model (analysis.models) is fitted on exactly the build
games GLM saw (inference.json: build_game_ids) and scored on the same held-out games, round by round, as
GLM's frozen strategy (predictions.jsonl, with its error rate fitted on the build games). So GLM and the
baselines are compared on identical games and rounds.

Pooled per subject model, version (moves only / moves + reasoning) and split scheme:
  leave_one_condition_out  the 14 loco_<C> folds: every game predicted once, its opponent unseen
  fixed_to_switch          built on the 8 fixed-opponent conditions, predicts the 6 switch conditions
  trials                   trials_A + trials_B: every game predicted once, its condition seen
Scored on the subsets of analysis.compare (all, informative, post-switch, informative without regret).
The informative rounds are decided by the baselines fitted in that fold, exactly as in Method 5, never by
GLM. Differences: log-likelihood per move, GLM minus the model, 95% CIs from resampling whole games
(paired). Folds where GLM gave no strategy leave their games out of that pool; coverage is reported.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.compare import SUBSETS, best_strict_rule, round_subsets
from analysis.load import load_experiment
from analysis.models import HYPOTHESES, LABELS, candidate_models, hits, log_lik, to_data
from analysis.stats import resample_indices

GLM = "glm"
SCHEMES = ("leave_one_condition_out", "fixed_to_switch", "trials")
VERSIONS = ("moves", "reasoning")
VERSION_LABELS = {"moves": "GLM, moves only", "reasoning": "GLM, moves + reasoning"}
N_LOCO = 14


def scheme_of(fold_name: str) -> str:
    if fold_name.startswith("loco_"):
        return "leave_one_condition_out"
    if fold_name.startswith("trials_"):
        return "trials"
    return fold_name


def expected_folds(scheme: str) -> int:
    return {"leave_one_condition_out": N_LOCO, "fixed_to_switch": 1, "trials": 2}[scheme]


# ---------------------------------------------------------------- reading the evaluator's files

def load_folds(eval_dir: Path) -> list[dict]:
    """One record per fold that has an inference.json (missing folds are simply absent)."""
    out = []
    for inf in sorted(eval_dir.rglob("inference.json")):
        model, version, name = inf.parent.relative_to(eval_dir).parts
        info = json.loads(inf.read_text(encoding="utf-8"))
        pred_path = inf.parent / "predictions.jsonl"
        preds, error_rate = None, None
        if info["ok"] and pred_path.exists():
            preds = {}
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                preds[(r["game_id"], r["round_number"])] = r["p_coop"]
            error_rate = json.loads((inf.parent / "score.json").read_text(encoding="utf-8"))["error_rate"]
        out.append({"model": model, "version": version, "name": name, "scheme": scheme_of(name),
                    "ok": info["ok"], "build": info["build_game_ids"], "description": info.get("description"),
                    "attempts": len(info["attempts"]), "cost": info.get("cost", 0.0),
                    "preds": preds, "error_rate": error_rate})
    return out


# ---------------------------------------------------------------- scoring one fold

def baselines(train, test) -> tuple[dict, str]:
    """Every candidate fitted on train; P(C) per test game. Plus the best strict rule (for the subsets)."""
    preds = {}
    for m in candidate_models():
        m.fit(train)
        preds[m.name] = m.predict(test)
    return preds, best_strict_rule(train)


def score_fold(fold: dict, games_by_id: dict, cache: dict) -> list[dict]:
    """Per held-out game: log-lik, hits and move counts per subset for GLM and every baseline."""
    test_ids = sorted({gid for gid, _ in fold["preds"]})
    missing = [i for i in fold["build"] + test_ids if i not in games_by_id]
    if missing:
        raise SystemExit(f"{fold['model']}/{fold['version']}/{fold['name']}: unknown game ids {missing[:3]}")
    key = (fold["model"], tuple(fold["build"]), tuple(test_ids))
    if key not in cache:          # the moves and reasoning folds share build and test games
        train = [games_by_id[i] for i in fold["build"]]
        test = [games_by_id[i] for i in test_ids]
        cache[key] = baselines(train, test)
    base, best_rule = cache[key]
    rows = []
    for j, gid in enumerate(test_ids):
        g = games_by_id[gid]
        p_glm = np.array([fold["preds"][(gid, int(t))] for t in g.rounds])
        pred = {n: p[j] for n, p in base.items()}
        masks = round_subsets(g, pred, best_rule)
        pred[GLM] = p_glm
        rows.append({"game_id": gid, "condition": g.condition,
                     "n": [int(m.sum()) for m in masks],
                     "ll": {n: [log_lik(p[m], g.y[m]) for m in masks] for n, p in pred.items()},
                     "hit": {n: [hits(p[m], g.y[m]) for m in masks] for n, p in pred.items()}})
    return rows


# ---------------------------------------------------------------- pooling

def _ci(values: np.ndarray, n: np.ndarray, idx) -> tuple[float, float]:
    boots = [float(values[i].sum() / n[i].sum()) for i in (np.array(ix) for ix in idx) if n[i].sum()]
    return tuple(float(x) for x in np.percentile(boots, [2.5, 97.5])) if boots else (math.nan, math.nan)


def summarise(rows: list[dict], n_boot: int, seed: int) -> dict:
    """Per subset: every model's log-lik per move and accuracy, and GLM minus that model with a 95% CI."""
    idx = resample_indices(len(rows), n_boot, seed)
    names = list(rows[0]["ll"])
    out = {}
    for s, subset in enumerate(SUBSETS):
        n = np.array([r["n"][s] for r in rows], dtype=float)
        if n.sum() == 0:
            continue
        ll = {k: np.array([r["ll"][k][s] for r in rows]) for k in names}
        hit = {k: np.array([r["hit"][k][s] for r in rows]) for k in names}
        per = {}
        for k in names:
            d = ll[GLM] - ll[k]
            lo, hi = _ci(d, n, idx) if k != GLM else (0.0, 0.0)
            per[k] = {"ll_per_move": float(ll[k].sum() / n.sum()), "accuracy": float(hit[k].sum() / n.sum()),
                      "glm_minus": float(d.sum() / n.sum()), "lo": lo, "hi": hi,
                      "verdict": "" if k == GLM else ("GLM better" if lo > 0 else "GLM worse" if hi < 0 else "tied")}
        best_base = max((k for k in names if k != GLM), key=lambda k: per[k]["ll_per_move"])
        out[subset] = {"moves": int(n.sum()), "games": int((n > 0).sum()), "best_baseline": best_base,
                       "models": per}
    return out


def version_difference(rows_m: list[dict], rows_r: list[dict], n_boot: int, seed: int) -> dict:
    """GLM with reasoning minus GLM moves only, on the games both versions predicted."""
    a = {r["game_id"]: r for r in rows_m}
    b = {r["game_id"]: r for r in rows_r}
    common = sorted(a.keys() & b.keys())
    if not common:
        return {}
    idx = resample_indices(len(common), n_boot, seed)
    out = {"games": len(common)}
    for s, subset in enumerate(SUBSETS):
        n = np.array([a[g]["n"][s] for g in common], dtype=float)
        if n.sum() == 0:
            continue
        d = np.array([b[g]["ll"][GLM][s] - a[g]["ll"][GLM][s] for g in common])
        lo, hi = _ci(d, n, idx)
        acc = np.array([b[g]["hit"][GLM][s] - a[g]["hit"][GLM][s] for g in common])
        out[subset] = {"moves": int(n.sum()), "reasoning_minus_moves": float(d.sum() / n.sum()), "lo": lo, "hi": hi,
                       "accuracy_diff": float(acc.sum() / n.sum()),
                       "verdict": "reasoning helps" if lo > 0 else "reasoning hurts" if hi < 0 else "no difference"}
    return out


def run(experiment: str, data_root: Path, eval_dir: Path, out_dir: Path, n_boot: int, seed: int) -> dict:
    games_by_id = {g.game_id: g for g in to_data(load_experiment(data_root, experiment))}
    folds = load_folds(eval_dir)
    report = compare(folds, games_by_id, n_boot, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{experiment}_evaluator.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out_dir / f"{experiment}_evaluator.md").write_text(markdown(experiment, report, n_boot), encoding="utf-8")
    return report


def compare(folds: list[dict], games_by_id: dict, n_boot: int, seed: int) -> dict:
    cache: dict = {}
    rows: dict = defaultdict(list)                 # (model, version, scheme) -> per-game rows
    per_fold = []
    for f in folds:
        rec = {k: f[k] for k in ("model", "version", "name", "ok", "attempts", "cost", "error_rate", "description")}
        if f["preds"] is not None:
            fr = score_fold(f, games_by_id, cache)
            rows[(f["model"], f["version"], f["scheme"])] += fr
            s = summarise(fr, 0, seed)
            for subset in ("all rounds", "informative rounds"):
                if subset in s:
                    rec[subset] = {"moves": s[subset]["moves"], "glm_accuracy": s[subset]["models"][GLM]["accuracy"],
                                   "best_baseline": s[subset]["best_baseline"],
                                   "best_baseline_accuracy": s[subset]["models"][s[subset]["best_baseline"]]["accuracy"],
                                   "glm_ll": s[subset]["models"][GLM]["ll_per_move"],
                                   "best_baseline_ll": s[subset]["models"][s[subset]["best_baseline"]]["ll_per_move"]}
        per_fold.append(rec)
    report: dict = {"folds": per_fold, "pools": {}}
    for model in sorted({f["model"] for f in folds}):
        report["pools"][model] = {}
        for scheme in SCHEMES:
            entry = {}
            for version in VERSIONS:
                fs = [f for f in folds if (f["model"], f["version"], f["scheme"]) == (model, version, scheme)]
                r = rows.get((model, version, scheme), [])
                entry[version] = {"folds_expected": expected_folds(scheme),
                                  "folds_with_strategy": sum(f["preds"] is not None for f in fs),
                                  "folds_failed": sorted(f["name"] for f in fs if not f["ok"]),
                                  "folds_missing": expected_folds(scheme) - len(fs),
                                  "summary": summarise(r, n_boot, seed) if r else {}}
            entry["reasoning_vs_moves"] = version_difference(rows.get((model, "moves", scheme), []),
                                                             rows.get((model, "reasoning", scheme), []), n_boot, seed)
            report["pools"][model][scheme] = entry
    return report


# ---------------------------------------------------------------- report

SCHEME_LABELS = {"leave_one_condition_out": "Leave one condition out (unseen opponents)",
                 "fixed_to_switch": "Fixed opponents -> switch conditions",
                 "trials": "Held-out trials (opponent seen)"}
SHOWN = ("glm", "imitation", "regret", "regret_recency", "TFT", "GRIM", "WSLS", "AD", "sfem", "constant")


def _label(name: str, version: str) -> str:
    return VERSION_LABELS[version] if name == GLM else LABELS[name]


def _hyp(name: str) -> str:
    if name == GLM:
        return "7. Evaluator"
    return next(h for h, ns in HYPOTHESES.items() if name in ns)


def markdown(experiment: str, report: dict, n_boot: int) -> str:
    out = [f"# Evaluator vs the hypotheses (Method 7): {experiment}", "",
           f"Generated by `python -m analysis.evaluator`. 95% CIs from {n_boot:,} resamples of whole games (paired).", "",
           "Each GLM strategy was frozen (committed) before scoring. Every baseline is fitted on exactly the games GLM "
           "built its strategy from and scored on the same held-out rounds. *Log-lik per move*: 0 = certain and right, "
           "-0.693 = coin flip. *GLM minus model*: above 0 = GLM predicts better; if the CI includes 0 they are tied. "
           "Informative rounds are chosen by the fitted baselines (as in Method 5), never by GLM.", ""]
    for model, schemes in report["pools"].items():
        out += [f"## {model}", ""]
        for scheme, entry in schemes.items():
            out += [f"### {SCHEME_LABELS[scheme]}", ""]
            for version in VERSIONS:
                e = entry[version]
                cov = (f"{e['folds_with_strategy']} of {e['folds_expected']} folds have a strategy"
                       + (f"; failed: {', '.join(e['folds_failed'])}" if e["folds_failed"] else "")
                       + (f"; not yet inferred: {e['folds_missing']}" if e["folds_missing"] else ""))
                out += [f"**{VERSION_LABELS[version]}**: {cov}.", ""]
                for subset, s in e["summary"].items():
                    out += [f"*{subset}* ({s['moves']:,} moves, {s['games']} games)", "",
                            "| Hypothesis | Model | Log-lik per move | Accuracy | GLM minus model [95% CI] |",
                            "|---|---|---|---|---|"]
                    for name in SHOWN:
                        m = s["models"][name]
                        diff = "" if name == GLM else f"{m['glm_minus']:+.3f} [{m['lo']:+.3f}, {m['hi']:+.3f}] {m['verdict']}"
                        bold = "**" if name == GLM else ""
                        out.append(f"| {_hyp(name)} | {bold}{_label(name, version)}{bold} | {m['ll_per_move']:.3f} | "
                                   f"{100 * m['accuracy']:.1f}% | {diff} |")
                    out.append("")
            v = entry["reasoning_vs_moves"]
            if v:
                out += [f"**Reasoning minus moves only** (GLM, on the {v['games']} games both versions predicted)", "",
                        "| Subset | Moves | Log-lik per move [95% CI] | Accuracy | Verdict |", "|---|---|---|---|---|"]
                for subset in SUBSETS:
                    if subset in v:
                        d = v[subset]
                        out.append(f"| {subset} | {d['moves']:,} | {d['reasoning_minus_moves']:+.3f} "
                                   f"[{d['lo']:+.3f}, {d['hi']:+.3f}] | {100 * d['accuracy_diff']:+.1f} pts | {d['verdict']} |")
                out.append("")
    out += ["## Per fold", "",
            "Informative rounds. *Best baseline* = the candidate with the highest log-likelihood on that fold's held-out "
            "informative rounds (chosen after the fact, so it flatters the baselines).", "",
            "| Subject | Version | Fold | Attempts | GLM error rate | Moves | GLM accuracy | Best baseline | Its accuracy | GLM log-lik | Its log-lik |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in report["folds"]:
        i = f.get("informative rounds")
        if not f["ok"]:
            out.append(f"| {f['model']} | {f['version']} | {f['name']} | {f['attempts']} | no strategy | | | | | | |")
        elif i:
            out.append(f"| {f['model']} | {f['version']} | {f['name']} | {f['attempts']} | {f['error_rate']:.3f} | "
                       f"{i['moves']} | {100 * i['glm_accuracy']:.1f}% | {LABELS[i['best_baseline']]} | "
                       f"{100 * i['best_baseline_accuracy']:.1f}% | {i['glm_ll']:.3f} | {i['best_baseline_ll']:.3f} |")
    out += ["", "## GLM's descriptions of its strategies", ""]
    for f in report["folds"]:
        if f["ok"]:
            out += [f"**{f['model']} / {f['version']} / {f['name']}**: {f['description']}", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment", default="main_api")
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--evaluator", type=Path, default=Path("results/evaluator/main"))
    p.add_argument("--out", type=Path, default=Path("results/models"))
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=4910)
    args = p.parse_args(argv)
    run(args.experiment, args.data, args.evaluator, args.out, args.boot, args.seed)
    print(f"-> {args.out / (args.experiment + '_evaluator.md')}")


if __name__ == "__main__":
    main()
