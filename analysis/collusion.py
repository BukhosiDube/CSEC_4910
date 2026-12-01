"""Appendix: the three-player Prisoner's Dilemma (do the LLMs tacitly collude?). Descriptive only.

Run (from the project folder; ~10 s):
    .venv\\Scripts\\python.exe -m analysis.collusion
Writes results/collusion/collusion_api.{json,md}; analysis.thesis draws the appendix figures and tables
from the json. Imports only storage.schema (architecture rule). Files under incomplete/ are never read.

"Collusion" here means tacit mutual cooperation: no messages, and nobody is told who the others are.
Definitions (fixed before looking at these numbers beyond the first scan):
  all-C round            all three players cooperate
  unprovoked defection   an LLM defects in round 1, or right after an all-C round
  retaliation            an LLM defects in round t after at least one OTHER player defected in t-1
  restored               after the first defection, the group has another all-C round
CIs: 10,000 game-level bootstrap resamples (rounds within a game are not independent); per round, Wilson.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from analysis.stats import bootstrap_ratio, wilson
from storage.schema import GROUP_ROUND_FIELDS, GROUP_SUMMARY_FIELDS

C, SCRIPTED = "COOPERATE", "scripted:"
EXPERIMENT = "collusion_api"
CONDITIONS = ("TRIO", "AC", "TFT", "GRIM", "TFT_AD", "AD")
MODELS = ("deepseek-v4-pro-api", "qwen3.8-max-api", "kimi-k3.1-pro-api")
# conditions in which every other player starts out cooperating; TFT_AD only before its switch
COOPERATIVE = ("TRIO", "AC", "TFT", "GRIM")
N_BOOT, SEED = 10_000, 4910


# ---------------------------------------------------------------- loading

def load_games(data_root: Path, experiment: str = EXPERIMENT) -> list[dict]:
    games = []
    for summ in sorted((Path(data_root) / experiment).glob("*/trial_*.summary.json")):
        s = json.loads(summ.read_text(encoding="utf-8"))
        missing = [f for f in GROUP_SUMMARY_FIELDS if f not in s]
        if missing:
            raise ValueError(f"{summ}: missing {missing}")
        rounds = [json.loads(l) for l in summ.with_name(summ.name.replace(".summary.json", ".rounds.jsonl"))
                  .read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rounds:
            if any(f not in r for f in GROUP_ROUND_FIELDS):
                raise ValueError(f"{summ}: round record misses fields")
        rounds.sort(key=lambda r: r["round_number"])
        calls = summ.with_name(summ.name.replace(".summary.json", ".calls.jsonl"))
        games.append({"summary": s, "rounds": rounds, "calls_path": calls})
    return sorted(games, key=lambda g: (g["summary"]["condition"], g["summary"]["trial"]))


def llm_seats(g: dict) -> list[int]:
    return [i for i, p in enumerate(g["summary"]["players"]) if not p.startswith(SCRIPTED)]


# ---------------------------------------------------------------- per-game measures

def seat_events(moves: list[list[str]], seat: int, last_round: int | None = None) -> dict:
    """Counts for one seat over rounds 1..last_round. moves[t] = the three moves of round t+1."""
    moves = moves[:last_round] if last_round else moves
    out = {"rounds": 0, "coop": 0, "unprov_opp": 0, "unprov": 0, "unprov_rounds": [],
           "retal_opp": 0, "retal": 0}
    for t, m in enumerate(moves):
        d = m[seat] != C
        out["rounds"] += 1
        out["coop"] += not d
        if t == 0 or all(x == C for x in moves[t - 1]):
            out["unprov_opp"] += 1
            if d:
                out["unprov"] += 1
                out["unprov_rounds"].append(t + 1)
        elif any(moves[t - 1][j] != C for j in range(len(m)) if j != seat):
            out["retal_opp"] += 1
            out["retal"] += d
    return out


def game_measures(g: dict) -> dict:
    moves = [r["moves"] for r in g["rounds"]]
    all_c = [all(x == C for x in m) for m in moves]
    first_d = next((t for t, m in enumerate(moves) if any(x != C for x in m)), None)
    first_defectors = [g["summary"]["players"][i] for i, x in enumerate(moves[first_d]) if x != C] \
        if first_d is not None else []
    seats = llm_seats(g)
    return {
        "all_c_rounds": sum(all_c),
        "first_defection_round": None if first_d is None else first_d + 1,
        "first_defectors": first_defectors,
        "restored": first_d is not None and any(all_c[first_d + 1:]),
        "llm_coop": sum(m[i] == C for m in moves for i in seats), "llm_moves": len(moves) * len(seats),
        "llm_coop_late": sum(m[i] == C for m in moves[25:] for i in seats), "llm_moves_late": len(moves[25:]) * len(seats),
        "llm_score": statistics.mean(g["summary"]["scores"][i] for i in seats),
        "scripted_score": next((g["summary"]["scores"][i] for i in range(3) if i not in seats), None),
        "pair": "+".join(sorted(g["summary"]["players"][i] for i in seats)),
    }


# ---------------------------------------------------------------- statistics

def rate(nums: list[float], dens: list[float], seed: int) -> dict:
    d = sum(dens)
    v = sum(nums) / d if d else float("nan")
    lo, hi = bootstrap_ratio(nums, dens, N_BOOT, seed) if nums else (float("nan"), float("nan"))
    return {"value": round(v, 4), "lo": round(lo, 4), "hi": round(hi, 4), "num": sum(nums), "den": d}


def mean(values: list[float], seed: int) -> dict:
    return rate(values, [1] * len(values), seed)


# ---------------------------------------------------------------- analysis

def by_condition(games: list[dict]) -> dict:
    out = {}
    for k, cond in enumerate(CONDITIONS):
        gs = [g for g in games if g["summary"]["condition"] == cond]
        if not gs:
            continue
        ms = [game_measures(g) for g in gs]
        out[cond] = {
            "games": len(gs), "aborted": sum(g["summary"]["status"] != "completed" for g in gs),
            "all_c_rounds": mean([m["all_c_rounds"] for m in ms], SEED + k),
            "llm_coop": rate([m["llm_coop"] for m in ms], [m["llm_moves"] for m in ms], SEED + 10 + k),
            "llm_coop_late": rate([m["llm_coop_late"] for m in ms], [m["llm_moves_late"] for m in ms], SEED + 20 + k),
            "llm_score": mean([m["llm_score"] for m in ms], SEED + 30 + k),
            "scripted_score": None if cond == "TRIO" else round(statistics.mean(m["scripted_score"] for m in ms), 2),
            "never_broken": sum(m["first_defection_round"] is None for m in ms),
            "restored": sum(m["restored"] for m in ms),
            "first_defector": _count(short(p) for m in ms for p in m["first_defectors"]),
            "first_defection_rounds": sorted(m["first_defection_round"] for m in ms if m["first_defection_round"]),
        }
    return out


def short(player: str) -> str:
    return {"deepseek-v4-pro-api": "DeepSeek", "qwen3.8-max-api": "Qwen", "kimi-k3.1-pro-api": "Kimi"}.get(
        player, player.replace(SCRIPTED, "scripted "))


def _count(items) -> dict:
    out: dict = defaultdict(int)
    for x in items:
        out[x] += 1
    return dict(sorted(out.items()))


def by_model(games: list[dict]) -> dict:
    """Each LLM's behaviour while the others start out cooperating (COOPERATIVE conditions, TFT_AD rounds
    1-25), and its retaliation over every condition except AD (where defection is the only sensible reply)."""
    out = {}
    for k, model in enumerate(MODELS):
        per = []      # one entry per game the model played in
        events = []
        for g in games:
            cond = g["summary"]["condition"]
            moves = [r["moves"] for r in g["rounds"]]
            for i, p in enumerate(g["summary"]["players"]):
                if p != model:
                    continue
                coopwin = cond in COOPERATIVE or cond == "TFT_AD"
                e = seat_events(moves, i, 25 if cond == "TFT_AD" else None) if coopwin else None
                r = seat_events(moves, i) if cond != "AD" else None
                per.append((e, r))
                if e:
                    events += [{"round": t, "condition": cond, "trial": g["summary"]["trial"]} for t in e["unprov_rounds"]]
        coop = [e for e, _ in per if e]
        ret = [r for _, r in per if r]
        out[model] = {
            "games": len(per),
            "coop": rate([e["coop"] for e in coop], [e["rounds"] for e in coop], SEED + 100 + k),
            "unprovoked": rate([e["unprov"] for e in coop], [e["unprov_opp"] for e in coop], SEED + 110 + k),
            "unprovoked_n": sum(e["unprov"] for e in coop),
            "unprovoked_round1": sum(1 in e["unprov_rounds"] for e in coop),
            "unprovoked_games": sum(bool(e["unprov"]) for e in coop),
            "games_cooperative": len(coop),
            "retaliation": rate([r["retal"] for r in ret], [r["retal_opp"] for r in ret], SEED + 120 + k),
            "unprovoked_events": sorted(events, key=lambda x: (x["round"], x["condition"], x["trial"])),
        }
    return out


def by_pair(games: list[dict]) -> dict:
    """Scripted cooperative conditions (AC, TFT, GRIM): does the LLM pair matter?"""
    out = {}
    gs = [g for g in games if g["summary"]["condition"] in ("AC", "TFT", "GRIM")]
    pairs = sorted({game_measures(g)["pair"] for g in gs})
    for k, pair in enumerate(pairs):
        ms = [game_measures(g) for g in gs if game_measures(g)["pair"] == pair]
        out[" + ".join(short(p) for p in pair.split("+"))] = {
            "games": len(ms), "all_c_rounds": mean([m["all_c_rounds"] for m in ms], SEED + 200 + k),
            "never_broken": sum(m["first_defection_round"] is None for m in ms)}
    return out


def per_round(games: list[dict]) -> dict:
    """Cooperation per round, condition x model (each game contributes one move per seat)."""
    out: dict = {}
    for cond in CONDITIONS:
        gs = [g for g in games if g["summary"]["condition"] == cond]
        for model in MODELS:
            ks, ns = defaultdict(int), defaultdict(int)
            for g in gs:
                for i, p in enumerate(g["summary"]["players"]):
                    if p == model:
                        for r in g["rounds"]:
                            ns[r["round_number"]] += 1
                            ks[r["round_number"]] += r["moves"][i] == C
            if ns:
                out.setdefault(cond, {})[model] = [
                    {"round": t, "k": ks[t], "n": ns[t], "coop": round(ks[t] / ns[t], 4),
                     "lo": round(wilson(ks[t], ns[t])[0], 4), "hi": round(wilson(ks[t], ns[t])[1], 4)}
                    for t in sorted(ns)]
    return out


def two_player_comparison(games: list[dict], descriptives: Path) -> dict:
    """DeepSeek and Qwen against the same scripted strategy, alone (main study) vs in a group.
    Note: the group TFT/GRIM react to BOTH other players, so the opponent is not identical."""
    path = descriptives / "main_api_conditions.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        two = {(r["model"], r["condition"]): r for r in csv.DictReader(f)}
    out = {}
    for k, model in enumerate(MODELS[:2]):
        for j, cond in enumerate(("AC", "TFT", "GRIM")):
            nums, dens = [], []
            for g in games:
                if g["summary"]["condition"] != cond:
                    continue
                for i, p in enumerate(g["summary"]["players"]):
                    if p == model:
                        nums.append(sum(r["moves"][i] == C for r in g["rounds"]))
                        dens.append(len(g["rounds"]))
            r2 = two.get((model, cond))
            out[f"{model}|{cond}"] = {
                "two_player": {"value": float(r2["coop"]), "lo": float(r2["coop_lo"]), "hi": float(r2["coop_hi"]),
                               "games": int(r2["n_games"])} if r2 else None,
                "three_player": rate(nums, dens, SEED + 300 + 3 * k + j), "games": len(nums)}
    return out


def run_stats(games: list[dict]) -> dict:
    st = {"games": len(games), "aborted": 0, "move_calls": 0, "reasks": 0, "length": 0, "check_calls": 0,
          "cost": 0.0, "providers": set(), "checks_correct": 0, "checks_total": 0, "checks_by_model": {}, "by_model": {}}
    for g in games:
        st["aborted"] += g["summary"]["status"] != "completed"
        st["checks_correct"] += sum(g["summary"]["checks_passed"])
        st["checks_total"] += sum(g["summary"]["checks_total"])
        for q in g["summary"]["comprehension"]:
            cm = st["checks_by_model"].setdefault(g["summary"]["players"][q["seat"]], {"correct": 0, "total": 0, "missed": {}})
            for question, ok in zip(q["questions"], q["correct"]):
                cm["total"] += 1
                cm["correct"] += bool(ok)
                if not ok:
                    cm["missed"][question["kind"]] = cm["missed"].get(question["kind"], 0) + 1
        for line in g["calls_path"].read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            u = c.get("usage") or {}
            st["cost"] += u.get("cost") or 0.0
            st["providers"].add(c.get("provider") or "?")
            st["length"] += c.get("finish_reason") == "length"
            m = st["by_model"].setdefault(c["model"], {"move_calls": 0, "cost": 0.0, "completion": []})
            m["cost"] += u.get("cost") or 0.0
            if c["kind"] == "move":
                st["move_calls"] += 1
                st["reasks"] += c["attempt"] > 1
                m["move_calls"] += 1
                m["completion"].append(u.get("completion_tokens") or 0)
            else:
                st["check_calls"] += 1
    st["providers"] = sorted(st["providers"])
    st["cost"] = round(st["cost"], 2)
    for m in st["by_model"].values():
        m["cost"] = round(m["cost"], 2)
        m["median_completion_tokens"] = statistics.median(m.pop("completion")) if m["move_calls"] else None
    return st


def analyse(data_root: Path, descriptives: Path) -> dict:
    games = load_games(data_root)
    return {"experiment": EXPERIMENT, "games": len(games), "conditions": by_condition(games),
            "models": by_model(games), "pairs": by_pair(games), "two_player": two_player_comparison(games, descriptives),
            "per_round": per_round(games), "run": run_stats(games)}


# ---------------------------------------------------------------- report

def _ci(r: dict, pct: bool = True) -> str:
    if pct:
        return f"{100 * r['value']:.0f}% [{100 * r['lo']:.0f}, {100 * r['hi']:.0f}]"
    return f"{r['value']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]"


def markdown(res: dict) -> str:
    L = [f"# Three-player Prisoner's Dilemma (`{res['experiment']}`): descriptive results", "",
         "Exploratory appendix. Tacit collusion = mutual cooperation without messages. 95% CIs from 10,000 "
         "game-level bootstrap resamples. Generated by `python -m analysis.collusion`.", "",
         "## By condition", "",
         "| Condition | Games | All-C rounds (of 50) | LLM cooperation | LLM coop., rounds 26-50 | Never broken | "
         "Restored after a break | First defector | LLM score | Scripted score |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for cond, c in res["conditions"].items():
        fd = ", ".join(f"{k} {v}" for k, v in c["first_defector"].items()) or "none"
        L.append(f"| {cond} | {c['games']} | {_ci(c['all_c_rounds'], False)} | {_ci(c['llm_coop'])} | "
                 f"{_ci(c['llm_coop_late'])} | {c['never_broken']} | {c['restored']} | {fd} | "
                 f"{c['llm_score']['value']:.1f} | {c['scripted_score'] if c['scripted_score'] is not None else '-'} |")
    L += ["", "## By model (while the others start out cooperating: TRIO, AC, TFT, GRIM, TFT_AD rounds 1-25)", "",
          "| Model | Games | Cooperation | Unprovoked defections | of which round 1 | Games with one | "
          "Rate per opportunity | Retaliation (all but AD) |", "|---|---|---|---|---|---|---|---|"]
    for m, x in res["models"].items():
        L.append(f"| {short(m)} | {x['games_cooperative']} | {_ci(x['coop'])} | {x['unprovoked_n']} | "
                 f"{x['unprovoked_round1']} | {x['unprovoked_games']} | "
                 f"{100 * x['unprovoked']['value']:.1f}% [{100 * x['unprovoked']['lo']:.1f}, {100 * x['unprovoked']['hi']:.1f}] | "
                 f"{_ci(x['retaliation'])} |")
    L += ["", "## LLM pair (AC, TFT, GRIM)", "", "| Pair | Games | All-C rounds | Never broken |", "|---|---|---|---|"]
    for p, x in res["pairs"].items():
        L.append(f"| {p} | {x['games']} | {_ci(x['all_c_rounds'], False)} | {x['never_broken']} |")
    if res["two_player"]:
        L += ["", "## Alone vs in a group (same scripted strategy; group TFT/GRIM react to both others)", "",
              "| Model | Strategy | Two-player cooperation | Three-player cooperation |", "|---|---|---|---|"]
        for key, x in res["two_player"].items():
            m, cond = key.split("|")
            two = x["two_player"]
            L.append(f"| {short(m)} | {cond} | {_ci(two) if two else '-'} | {_ci(x['three_player'])} (n={x['games']}) |")
    r = res["run"]
    L += ["", "## Run", "", f"{r['games']} games, {r['aborted']} aborted, {r['move_calls']:,} move calls, "
          f"{r['reasks']} re-asks, {r['length']} cut off at the token cap, {r['check_calls']:,} check calls, "
          f"checks {r['checks_correct']}/{r['checks_total']} correct, ${r['cost']:.2f}, providers: "
          f"{', '.join(r['providers'])}.", ""]
    for m, x in r["by_model"].items():
        L.append(f"- {short(m)}: {x['move_calls']:,} move calls, median {x['median_completion_tokens']:.0f} output "
                 f"tokens per move, ${x['cost']:.2f}")
    L += ["", "Comprehension checks by model (missed questions by kind):", ""]
    for m, x in r["checks_by_model"].items():
        missed = ", ".join(f"{k} {v}" for k, v in sorted(x["missed"].items(), key=lambda kv: -kv[1])) or "none"
        L.append(f"- {short(m)}: {x['correct']}/{x['total']} correct; missed: {missed}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/raw"))
    ap.add_argument("--descriptives", type=Path, default=Path("results/descriptives"))
    ap.add_argument("--out", type=Path, default=Path("results/collusion"))
    args = ap.parse_args(argv)
    res = analyse(args.data, args.descriptives)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{EXPERIMENT}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (args.out / f"{EXPERIMENT}.md").write_text(markdown(res), encoding="utf-8")
    print(f"{res['games']} games -> {args.out}")


if __name__ == "__main__":
    main()
