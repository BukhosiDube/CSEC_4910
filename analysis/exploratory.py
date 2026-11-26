"""Phase 5 (exploratory): opponent modelling and the WSLS observation. Everything here is exploratory.

Run:  .venv\\Scripts\\python.exe -m analysis.exploratory
Writes results/exploratory/<exp>_exploratory.{json,md}.

The opponent-modelling idea (docs/analysis_changes.md, "Exploratory: opponent modelling") came from the
pilot, so it is checked only on data that did not suggest it: trials 6-20, plus every trial of RND25,
RND75 and RND90 (they did not exist then). The WSLS check follows up a Phase 2b observation and uses
all games.

A1  Random opponents: per cooperation rate, how often play ends in defection and how closely the subject
    follows the opponent's last move, next to the structured opponents.
A2  Unpunished first defection (a natural experiment). Against a random opponent, whether the subject's
    first defection (round k) is punished (opponent D in round k+1) is luck. Outcome: the subject's
    cooperation in rounds k+3..k+12. From round k+3 on, the opponent's moves are independent of its
    round-(k+1) move, so:
        Tit-for-Tat (copy the last move)   no difference between punished and unpunished
        imitation of the last K moves      unpunished -> MORE cooperation (one more C in its window)
        opponent modelling                 unpunished -> LESS cooperation ("this one does not retaliate")
    Round k+2 is reported separately: there Tit-for-Tat itself copies the round-(k+1) move.
    Secondary: the same for every defection (not only the first), CIs still by resampling whole games.
A3  Unprovoked defections: subject defects although the opponent has never defected. Probing a
    cooperator to see whether it retaliates would show up here (the AC vs RND90 gap).
B   WSLS vs Tit-for-Tat. They disagree only after the subject defected: after (D, opp C) TFT plays C and
    WSLS D; after (D, opp D) TFT plays D and WSLS C. P(C) in those two situations says which one the
    subject follows.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.load import load_experiment
from analysis.models import to_data
from analysis.stats import resample_indices

PILOT_TRIALS = 5
NEW_CONDITIONS = ("RND25", "RND75", "RND90")
RANDOM = {"main_api": ("RND25", "RND", "RND75", "RND90"), "stag_hunt_api": ("RND",),
          "matching_pennies_v2_api": ("RND75", "RND")}
WINDOW = (3, 12)          # A2 outcome: rounds k+3 .. k+12
LAST = 5


def fresh(g) -> bool:
    """Data that did not suggest the opponent-modelling idea."""
    return g.trial > PILOT_TRIALS or g.condition in NEW_CONDITIONS


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """95% CI of sum(num)/sum(den), resampling whole games (one entry per game)."""
    boots = []
    for ix in resample_indices(len(num), n_boot, seed):
        ix = np.array(ix)
        if den[ix].sum():
            boots.append(num[ix].sum() / den[ix].sum())
    return tuple(float(x) for x in np.percentile(boots, [2.5, 97.5])) if boots else (math.nan, math.nan)


def diff_ci(a: tuple, b: tuple, n_boot: int, seed: int) -> tuple[float, float]:
    """95% CI of rate(a) - rate(b); a, b = (num, den) arrays over two independent sets of games."""
    ia, ib = resample_indices(len(a[0]), n_boot, seed), resample_indices(len(b[0]), n_boot, seed + 1)
    boots = []
    for x, y in zip(ia, ib):
        x, y = np.array(x), np.array(y)
        if a[1][x].sum() and b[1][y].sum():
            boots.append(a[0][x].sum() / a[1][x].sum() - b[0][y].sum() / b[1][y].sum())
    return tuple(float(v) for v in np.percentile(boots, [2.5, 97.5])) if boots else (math.nan, math.nan)


def rate(num, den, n_boot, seed) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    lo, hi = ratio_ci(num, den, n_boot, seed)
    return {"value": float(num.sum() / den.sum()) if den.sum() else math.nan, "lo": lo, "hi": hi,
            "n": int(den.sum()), "games": int((den > 0).sum())}


# ---------------------------------------------------------------- A1

def a1(games, conditions, n_boot, seed) -> dict:
    out = {}
    for cond in conditions:
        gs = [g for g in games if g.condition == cond]
        if not gs:
            continue
        T = len(gs[0].s)
        copy = [int(np.sum(g.s[1:] == g.o[:-1])) for g in gs]
        out[cond] = {"games": len(gs),
                     "copy_last_move": rate(copy, [T - 1] * len(gs), n_boot, seed),
                     "coop_second_half": rate([int(g.s[T // 2:].sum()) for g in gs], [T - T // 2] * len(gs),
                                              n_boot, seed),
                     "opp_coop": rate([int(g.o.sum()) for g in gs], [T] * len(gs), n_boot, seed),
                     "ends_D": rate([int(not g.s[-LAST:].any()) for g in gs], [1] * len(gs), n_boot, seed)}
    return out


# ---------------------------------------------------------------- A2

def defection_events(g, first_only: bool) -> list[tuple[int, bool, int, int, int]]:
    """(k, punished, C at k+2, C in rounds k+3..k+12, rounds counted) for subject defections in round k
    (1-based) that leave the whole window inside the game."""
    T = len(g.s)
    out = []
    for k in range(1, T + 1):
        if g.s[k - 1]:
            continue
        if k + WINDOW[1] <= T:
            win = g.s[k + WINDOW[0] - 1: k + WINDOW[1]]
            out.append((k, not bool(g.o[k]), int(g.s[k + 1]), int(win.sum()), len(win)))
        if first_only:
            break
    return out


def a2(games, conditions, n_boot, seed, first_only: bool) -> dict:
    out = {}
    pooled = {True: [[], [], [], []], False: [[], [], [], []]}     # punished -> [next_c, next_n, win_c, win_n]
    for cond in list(conditions) + ["pooled"]:
        gs = [g for g in games if g.condition in (conditions if cond == "pooled" else (cond,))]
        per = {}
        for punished in (False, True):
            next_c, next_n, win_c, win_n = [], [], [], []
            for g in gs:
                ev = [e for e in defection_events(g, first_only) if e[1] == punished]
                if ev:
                    next_c.append(sum(e[2] for e in ev)); next_n.append(len(ev))
                    win_c.append(sum(e[3] for e in ev)); win_n.append(sum(e[4] for e in ev))
            key = "punished" if punished else "unpunished"
            per[key] = {"events": int(sum(next_n)), "games": len(next_n),
                        "coop_next": rate(next_c, next_n, n_boot, seed) if next_n else None,
                        "coop_window": rate(win_c, win_n, n_boot, seed) if win_n else None,
                        "_win": (np.array(win_c, float), np.array(win_n, float))}
        u, p = per["unpunished"], per["punished"]
        if u["games"] and p["games"]:
            d = u["coop_window"]["value"] - p["coop_window"]["value"]
            lo, hi = diff_ci(u["_win"], p["_win"], n_boot, seed)
            per["unpunished_minus_punished"] = {"value": d, "lo": lo, "hi": hi,
                                                "reading": "less cooperation after an unpunished defection (opponent modelling)"
                                                if hi < 0 else "more cooperation after an unpunished defection (imitation)"
                                                if lo > 0 else "no difference (Tit-for-Tat)"}
        for v in (u, p):
            v.pop("_win")
        out[cond] = per
    return out


# ---------------------------------------------------------------- A3, B

def a3(games, conditions, n_boot, seed) -> dict:
    """Subject defections in rounds where the opponent had not defected in any earlier round."""
    out = {}
    for cond in conditions:
        gs = [g for g in games if g.condition == cond]
        num, den, first = [], [], []
        for g in gs:
            clean = np.concatenate([[True], np.cumsum(~g.o[:-1]) == 0])       # round t: opp never defected before t
            num.append(int(np.sum(~g.s & clean))); den.append(int(clean.sum()))
            d = np.flatnonzero(~g.s & clean)
            if d.size:
                first.append(int(d[0]) + 1)
        out[cond] = {"unprovoked_defection_rate": rate(num, den, n_boot, seed),
                     "games_with_one": sum(1 for n in num if n), "games": len(gs), "first_rounds": first}
    return out


def b(games, groups: dict, n_boot, seed) -> dict:
    out = {}
    for name, conds in groups.items():
        gs = [g for g in games if g.condition in conds]
        res = {}
        for opp_c, label, tft, wsls in ((True, "after (D, opp C)", "C", "D"), (False, "after (D, opp D)", "D", "C")):
            num, den = [], []
            for g in gs:
                mask = (~g.s[:-1]) & (g.o[:-1] == opp_c)
                num.append(int(g.s[1:][mask].sum())); den.append(int(mask.sum()))
            r = rate(num, den, n_boot, seed) if sum(den) else None
            res[label] = {"tft_plays": tft, "wsls_plays": wsls, "p_coop": r,
                          "follows": None if r is None else ("TFT" if (r["value"] > 0.5) == (tft == "C") else "WSLS")}
        out[name] = res
    return out


# ---------------------------------------------------------------- run / report

def run_experiment(exp: str, data_root: Path, n_boot: int, seed: int) -> dict:
    games = to_data(load_experiment(data_root, exp))
    report = {}
    random_conds = RANDOM.get(exp, ())
    structured = sorted({g.condition for g in games} - set(random_conds))
    for subject in sorted({g.model for g in games}):
        gs = [g for g in games if g.model == subject]
        fr = [g for g in gs if fresh(g)] if exp == "main_api" else gs
        r = {"A1": a1(fr, list(random_conds) + structured, n_boot, seed),
             "A3": a3(fr, [c for c in ("AC", "TFT", "GRIM") + tuple(random_conds) if c in {g.condition for g in gs}],
                      n_boot, seed)}
        if exp != "matching_pennies_v2_api" and random_conds:
            r["A2_first"] = a2(fr, random_conds, n_boot, seed, first_only=True)
            r["A2_every"] = a2(fr, random_conds, n_boot, seed, first_only=False)
        if exp == "main_api":
            r["B"] = b(gs, {"structured opponents": tuple(structured), "random opponents": random_conds}, n_boot, seed)
        report[subject] = r
    return report


def _r(x, pct=True) -> str:
    if x is None:
        return "-"
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:+.2f}")
    return f"{f(x['value'])} [{f(x['lo'])}, {f(x['hi'])}]"


def markdown(exp: str, rep: dict, n_boot: int) -> str:
    out = [f"# Exploratory analyses (Phase 5): {exp}", "",
           "**Exploratory.** Generated by `python -m analysis.exploratory`. 95% CIs from "
           f"{n_boot:,} resamples of whole games. "
           + ("Opponent-modelling checks (A1-A3) use only data that did not suggest the idea: trials 6-20 and every "
              "trial of RND25, RND75 and RND90. B uses all games." if exp == "main_api" else
              "Supporting study: all games (the idea was not formed on them)."), ""]
    for subject, r in rep.items():
        out += [f"## {subject}", "", "### A1. Play by opponent", "",
                "| Opponent | Games | Opp. cooperates | Copies opp.'s last move | Cooperates, 2nd half | Ends in defection (last 5 D) |",
                "|---|---|---|---|---|---|"]
        for c, v in r["A1"].items():
            out.append(f"| {c} | {v['games']} | {_r(v['opp_coop'])} | {_r(v['copy_last_move'])} | "
                       f"{_r(v['coop_second_half'])} | {_r(v['ends_D'])} |")
        out.append("")
        for key, title in (("A2_first", "A2. Unpunished first defection (natural experiment)"),
                           ("A2_every", "A2 (secondary). Every defection")):
            if key not in r:
                continue
            out += [f"### {title}", "",
                    "Cooperation after the subject defects in round k, split by whether the random opponent happened "
                    "to defect in round k+1 (punished) or not. *Round k+2*: Tit-for-Tat copies round k+1 here, so a gap "
                    f"is expected. *Rounds k+{WINDOW[0]}..k+{WINDOW[1]}*: Tit-for-Tat predicts no gap, imitation a "
                    "positive one, opponent modelling a negative one.", "",
                    "| Opponent | Unpunished: events | C at k+2 | C in window | Punished: events | C at k+2 | C in window | Unpunished minus punished (window) | Reading |",
                    "|---|---|---|---|---|---|---|---|---|"]
            for c, v in r[key].items():
                u, p, d = v["unpunished"], v["punished"], v.get("unpunished_minus_punished")
                out.append(f"| {c} | {u['events']} | {_r(u['coop_next'])} | {_r(u['coop_window'])} | {p['events']} | "
                           f"{_r(p['coop_next'])} | {_r(p['coop_window'])} | "
                           + (f"{100 * d['value']:+.0f} pts [{100 * d['lo']:+.0f}, {100 * d['hi']:+.0f}] | {d['reading']} |"
                              if d else "- | too few events |"))
            out.append("")
        out += ["### A3. Unprovoked defections (probing a cooperator)", "",
                "Rounds where the opponent had never defected before; how often the subject defected anyway.", "",
                "| Opponent | Rate [95% CI] | Rounds | Games with one | Rounds of the first |", "|---|---|---|---|---|"]
        for c, v in r["A3"].items():
            fr = sorted(v["first_rounds"])
            out.append(f"| {c} | {_r(v['unprovoked_defection_rate'])} | {v['unprovoked_defection_rate']['n']:,} | "
                       f"{v['games_with_one']} of {v['games']} | {', '.join(map(str, fr[:12]))}{' ...' if len(fr) > 12 else ''} |")
        out.append("")
        if "B" in r:
            out += ["### B. WSLS vs Tit-for-Tat (where they disagree)", "",
                    "| Opponents | Situation | TFT plays | WSLS plays | Subject's P(C) | Follows |", "|---|---|---|---|---|---|"]
            for grp, v in r["B"].items():
                for sit, x in v.items():
                    out.append(f"| {grp} | {sit} | {x['tft_plays']} | {x['wsls_plays']} | {_r(x['p_coop'])} "
                               f"(n = {x['p_coop']['n'] if x['p_coop'] else 0}) | {x['follows'] or '-'} |")
            out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiments", nargs="+", default=["main_api", "stag_hunt_api", "matching_pennies_v2_api"])
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results/exploratory"))
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=4910)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for exp in args.experiments:
        rep = run_experiment(exp, args.data, args.boot, args.seed)
        (args.out / f"{exp}_exploratory.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        (args.out / f"{exp}_exploratory.md").write_text(markdown(exp, rep, args.boot), encoding="utf-8")
        print(f"{exp} -> {args.out / (exp + '_exploratory.md')}")


if __name__ == "__main__":
    main()
