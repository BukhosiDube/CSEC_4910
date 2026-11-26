"""Phase 2b: does the rule change at the switch (Method 4), and which explanation predicts unseen games
best (Method 5). Details as frozen in docs/analysis_changes.md.

Run:  .venv\\Scripts\\python.exe -m analysis.compare
Writes results/models/<exp>_comparison.json and <exp>_comparison.md.

Method 4 (headline). Per subject model, on the 6 switch conditions pooled:
    P(C_t) = sigmoid(a + b*oppC[t-1] + c*post_t + d*post_t*oppC[t-1])
post_t = 1 after the switch. Fixed rule = c and d both near 0. L2 penalty = the one cross-validation chose
for the imitation model; 95% CIs by resampling whole games. Placebo: the same on the 8 fixed-opponent
conditions with a pretend switch after round 25, where c and d should be 0.

Method 5. Leave one trial out (fit on 19 trials, predict the 20th, for every trial) and leave one condition
out (fit on 13 conditions, predict the 14th). Scores: held-out log-likelihood per move and accuracy, on all
rounds, on informative rounds (where imitation, both regret versions and the best strict rule of that
fold do not all predict the same move), and on post-switch rounds. 95% CIs on differences between models
by resampling whole games (paired: both models scored on the same resampled games).

Supplementary, added after the freeze (docs/analysis_changes.md, "Added after the freeze"):
  * Method 4 with memory: the same model plus the opponent's moves 2-5 rounds back and "has the opponent
    ever defected before round t-1", so a fixed rule with memory (GRIM, imitation with K=5) is not
    mistaken for a rule change.
  * Informative rounds without regret: rounds where imitation and the best strict rule disagree.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.load import load_experiment
from analysis.models import (HYPOTHESES, LABELS, RULES, ImitationCV, StrictRule, _sigmoid, candidate_models,
                             fit_logistic, hits, lag_features, log_lik, score, to_data)
from analysis.stats import resample_indices

COEFS = ("a (baseline)", "b (follows opp.)", "c (shift after switch)", "d (change in following)")


# ---------------------------------------------------------------- Method 4

def m4_design(g) -> np.ndarray:
    """Rows = rounds 2..T: [1, oppC(t-1), post(t), post(t)*oppC(t-1)] with oppC as 0/1."""
    rounds = g.rounds
    opp_prev = g.o[:-1].astype(float)
    post = (rounds > g.split).astype(float)
    return np.column_stack([np.ones(len(rounds)), opp_prev, post, post * opp_prev])


MEMORY_LAGS = 5


def m4_memory_design(g) -> np.ndarray:
    """m4_design plus memory controls: opponent's moves 2..5 rounds back (+1 C, -1 D, 0 before round 1)
    and whether the opponent defected in any round before t-1 (0/1)."""
    lags = lag_features(g, MEMORY_LAGS)[:, 1:]
    defected = np.concatenate([[False], np.logical_or.accumulate(~g.o[:-1])])[:-1].astype(float)
    return np.column_stack([m4_design(g), lags, defected])


def method4(games, penalty: float, n_boot: int, seed: int, design=m4_design) -> dict:
    Xs = [design(g) for g in games]
    ys = [g.y.astype(float) for g in games]
    beta = fit_logistic(np.vstack(Xs), np.concatenate(ys), penalty)
    boots = []
    for idx in resample_indices(len(games), n_boot, seed):
        boots.append(fit_logistic(np.vstack([Xs[i] for i in idx]), np.concatenate([ys[i] for i in idx]), penalty))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    a, b, c, d = beta[:4]
    lo, hi = lo[:4], hi[:4]
    return {
        "games": len(games), "conditions": sorted({g.condition for g in games}), "penalty": penalty,
        "coef": {name: {"value": float(v), "lo": float(l), "hi": float(h), "excludes_0": bool(l > 0 or h < 0)}
                 for name, v, l, h in zip(COEFS, beta[:4], lo, hi)},
        # the same model in probabilities: chance of cooperating after the opponent cooperated / defected
        # (memory version: with the memory terms at 0, i.e. the opponent's earlier moves left out)
        "p_coop": {"before, opp C": float(_sigmoid(a + b)), "before, opp D": float(_sigmoid(a)),
                   "after, opp C": float(_sigmoid(a + b + c + d)), "after, opp D": float(_sigmoid(a + c))},
        "verdict": "rule changed at the switch" if (lo[2] > 0 or hi[2] < 0 or lo[3] > 0 or hi[3] < 0)
        else "consistent with a fixed rule (c and d CIs include 0)",
    }


# ---------------------------------------------------------------- Method 5

def _folds(games, scheme: str) -> list[list[int]]:
    key = (lambda g: g.trial) if scheme == "leave_one_trial_out" else (lambda g: g.condition)
    groups: dict = defaultdict(list)
    for i, g in enumerate(games):
        groups[key(g)].append(i)
    return [groups[k] for k in sorted(groups)]


def cross_validate(games, scheme: str) -> dict:
    """Held-out log-lik and hits per game for every model, on all / informative / post-switch rounds."""
    names = [m.name for m in candidate_models()]
    k = len(SUBSETS)
    res = {n: {"ll": np.zeros((len(games), k)), "n": np.zeros((len(games), k)), "hit": np.zeros((len(games), k))}
           for n in names}
    chosen = []
    for fold in _folds(games, scheme):
        held = set(fold)
        train = [g for i, g in enumerate(games) if i not in held]
        test = [games[i] for i in fold]
        preds = {}
        for m in candidate_models():
            m.fit(train)
            preds[m.name] = m.predict(test)
            if isinstance(m, ImitationCV):
                chosen.append({"fold": test[0].trial if scheme == "leave_one_trial_out" else test[0].condition,
                               "K": m.K, "penalty": m.penalty})
        best_rule = best_strict_rule(train)
        for j, (i, g) in enumerate(zip(fold, test)):
            subsets = round_subsets(g, {n: preds[n][j] for n in preds}, best_rule)
            for n in names:
                p = preds[n][j]
                for s, mask in enumerate(subsets):
                    res[n]["ll"][i, s] = log_lik(p[mask], g.y[mask])
                    res[n]["n"][i, s] = mask.sum()
                    res[n]["hit"][i, s] = hits(p[mask], g.y[mask])
    return {"per_game": res, "imitation_choices": chosen}


SUBSETS = ("all rounds", "informative rounds", "post-switch rounds",
           "informative rounds without regret (supplementary)")


def best_strict_rule(train) -> str:
    return max(RULES, key=lambda r: score(StrictRule(r).fit(train), train)["log_lik"])


def round_subsets(g, pred: dict, best_rule: str) -> tuple[np.ndarray, ...]:
    """Boolean masks over rounds 2..T of game g, one per SUBSETS entry. pred: model name -> P(C) for g."""
    votes = np.array([pred[n] >= 0.5 for n in ("imitation", "regret", "regret_recency", best_rule)])
    no_regret = np.array([pred[n] >= 0.5 for n in ("imitation", best_rule)])
    return (np.ones(len(g.y), bool), votes.min(axis=0) != votes.max(axis=0),
            (g.rounds > g.split) & (g.phase == "phase1"), no_regret[0] != no_regret[1])


def summarise(cv: dict, n_boot: int, seed: int) -> dict:
    res = cv["per_game"]
    n_games = next(iter(res.values()))["ll"].shape[0]
    idx = resample_indices(n_games, n_boot, seed)
    out = {}
    for s, subset in enumerate(SUBSETS):
        n = next(iter(res.values()))["n"][:, s]
        if n.sum() == 0:
            continue
        per = {name: {"ll_per_move": float(r["ll"][:, s].sum() / n.sum()),
                      "accuracy": float(r["hit"][:, s].sum() / n.sum())} for name, r in res.items()}
        best = max(per, key=lambda k: per[k]["ll_per_move"])
        for name, r in res.items():
            diff = r["ll"][:, s] - res[best]["ll"][:, s]
            boots = sorted(float(diff[i].sum() / n[i].sum()) for i in (np.array(ix) for ix in idx) if n[i].sum())
            lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (math.nan, math.nan)
            per[name].update(diff_vs_best=per[name]["ll_per_move"] - per[best]["ll_per_move"],
                             diff_lo=float(lo), diff_hi=float(hi),
                             tied_with_best=bool(name == best or (lo <= 0 <= hi)))
        out[subset] = {"moves": int(n.sum()), "best": best, "models": per}
    return out


# ---------------------------------------------------------------- report

def _pct(x):
    return f"{100 * x:.0f}%"


def markdown(experiment: str, report: dict, n_boot: int) -> str:
    out = [f"# Model comparison (Phase 2b): {experiment}", "",
           f"Generated by `python -m analysis.compare`. 95% CIs from {n_boot:,} resamples of whole games. "
           "Plan frozen in `docs/analysis_changes.md`.", "",
           "## 1. Does the rule change at the switch? (Method 4)", "",
           "If the model follows one fixed rule, its moves change after round 25 only because the opponent's moves "
           "changed: the rule itself stays the same, so **c** (a shift in its baseline) and **d** (a change in how "
           "strongly it follows the opponent's last move) are both 0. Coefficients are on the log-odds scale; the "
           "probability table shows the same fit as chances of cooperating. The placebo uses the fixed-opponent "
           "conditions with a pretend switch after round 25, where nothing changes, so its c and d should be 0.", ""]
    for subject, r in report.items():
        out += [f"### {subject}", "", "| Test | Games | " + " | ".join(COEFS) + " | Verdict |",
                "|---|---|" + "---|" * (len(COEFS) + 1)]
        for key, label in M4_ROWS:
            m = r["method4"].get(key)
            if not m:
                continue
            cells = [f"{m['coef'][c]['value']:.2f} [{m['coef'][c]['lo']:.2f}, {m['coef'][c]['hi']:.2f}]"
                     + (" *" if m["coef"][c]["excludes_0"] and c[0] in "cd" else "") for c in COEFS]
            out.append(f"| {label} | {m['games']} | " + " | ".join(cells) + f" | {m['verdict']} |")
        out += ["", "Chance of cooperating, from the same fits:", "",
                "| Test | Before, opp. cooperated | Before, opp. defected | After, opp. cooperated | After, opp. defected |",
                "|---|---|---|---|---|"]
        for key, label in M4_ROWS:
            m = r["method4"].get(key)
            if m and not key.endswith("_memory"):      # memory rows: probabilities depend on the history
                out.append(f"| {label} | " + " | ".join(_pct(v) for v in m["p_coop"].values()) + " |")
        out.append("")
    out += ["\\* = 95% CI excludes 0. Rows marked *supplementary* were added after the freeze (see "
            "`docs/analysis_changes.md`). *Visibly switching*: AD_GRIM, TFT_GRIM and GRIM_TFT turned out to have "
            "no visible switch. *With memory*: the same fit plus the opponent's moves 2-5 rounds back and whether "
            "it had defected before; a fixed rule with memory (like GRIM) shows a rule change in the frozen version "
            "but not in this one. Its chances of cooperating depend on the whole history, so only its "
            "coefficients are shown.", "",
            "## 2. Which explanation predicts unseen games best? (Method 5)", "",
            "Each model is fitted without the held-out games, then scored on them. *Log-lik per move*: 0 = certain "
            "and right, -0.693 = coin flip, higher is better. *Difference from best*: below 0 = worse than the best "
            "model; if its 95% CI includes 0 the two cannot be told apart. Informative rounds (the primary score) "
            "are those where the candidates disagree about the next move.", ""]
    for subject, r in report.items():
        out += [f"### {subject}", ""]
        for scheme, label in (("leave_one_trial_out", "Leave one trial out"),
                              ("leave_one_condition_out", "Leave one condition out (unseen opponents)")):
            summ = r["method5"][scheme]
            for subset, s in summ.items():
                out += [f"**{label}, {subset}** ({s['moves']:,} moves)", "",
                        "| Hypothesis | Model | Log-lik per move | Accuracy | Difference from best [95% CI] |",
                        "|---|---|---|---|---|"]
                for hyp, names in HYPOTHESES.items():
                    for name in names:
                        m = s["models"][name]
                        diff = "best" if name == s["best"] else \
                            f"{m['diff_vs_best']:.3f} [{m['diff_lo']:.3f}, {m['diff_hi']:.3f}]" + \
                            (" (tied)" if m["tied_with_best"] else "")
                        out.append(f"| {hyp} | {LABELS[name]} | {m['ll_per_move']:.3f} | "
                                   f"{100 * m['accuracy']:.1f}% | {diff} |")
                out.append("")
        ks = [c["K"] for c in r["method5"]["leave_one_trial_out_choices"]]
        out += [f"Imitation look-back chosen inside the folds (leave one trial out): K = "
                f"{', '.join(str(k) for k in sorted(set(ks)))} (most often {max(set(ks), key=ks.count)}).", ""]
    return "\n".join(out)


VISIBLE = ("TFT_AD", "GRIM_AD", "AD_TFT")
M4_ROWS = (("switch", "Switch conditions (all 6)"), ("placebo", "Placebo: fixed opponents (8)"),
           ("visible", "Supplementary: the 3 visibly switching conditions"),
           ("switch_memory", "Supplementary, with memory: switch conditions (all 6)"),
           ("placebo_memory", "Supplementary, with memory: placebo (8)"),
           ("visible_memory", "Supplementary, with memory: visibly switching (3)"))


def run(experiment: str, data_root: Path, out_dir: Path, n_boot: int, seed: int) -> dict:
    games = to_data(load_experiment(data_root, experiment))
    report = {}
    for subject in sorted({g.model for g in games}):
        gs = [g for g in games if g.model == subject]
        penalty = ImitationCV().fit(gs).penalty
        switch = [g for g in gs if g.phase == "phase1"]
        fixed = [g for g in gs if g.phase == "phase0"]
        m4 = {"switch": method4(switch, penalty, n_boot, seed), "placebo": method4(fixed, penalty, n_boot, seed)}
        visible = [g for g in switch if g.condition in VISIBLE]
        if visible:
            m4["visible"] = method4(visible, penalty, n_boot, seed)
        for key, sub in (("switch", switch), ("placebo", fixed), ("visible", visible)):
            if sub:
                m4[key + "_memory"] = method4(sub, penalty, n_boot, seed, design=m4_memory_design)
        m5 = {}
        for scheme in ("leave_one_trial_out", "leave_one_condition_out"):
            cv = cross_validate(gs, scheme)
            m5[scheme] = summarise(cv, n_boot, seed)
            m5[scheme + "_choices"] = cv["imitation_choices"]
        report[subject] = {"method4": m4, "method5": m5}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{experiment}_comparison.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out_dir / f"{experiment}_comparison.md").write_text(markdown(experiment, report, n_boot), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiments", nargs="+", default=["main_api"])
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results/models"))
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=4910)
    args = p.parse_args(argv)
    for exp in args.experiments:
        run(exp, args.data, args.out, args.boot, args.seed)
        print(f"{exp} -> {args.out / (exp + '_comparison.md')}")


if __name__ == "__main__":
    main()
