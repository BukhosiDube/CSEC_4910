"""Phase 6: the thesis figures (PDF for LaTeX, PNG to view) and tables (.tex, booktabs).

Run after every analysis step (descriptives, compare, evaluator, exploratory, classifier.validate):
    .venv\\Scripts\\python.exe -m analysis.thesis
Writes results/thesis/figures/, results/thesis/tables/ and results/thesis/README.md (captions + how to
include them). Reads only results/ and, for the run statistics, the logged calls in data/raw/.
LaTeX needs \\usepackage{booktabs} and \\usepackage{graphicx}.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis import figures as phase1  # noqa: E402  (also applies the shared rcParams)
from analysis.compare import M4_ROWS  # noqa: E402
from analysis.models import HYPOTHESES, LABELS  # noqa: E402

RESULTS = Path("results")
SUBJECTS = ("deepseek-v4-pro-api", "qwen3.8-max-api")
NAME = {s: phase1.STYLE[s]["label"] for s in SUBJECTS}
EXPERIMENTS = {"main_api": "Prisoner's Dilemma (main study)", "stag_hunt_api": "Stag Hunt",
               "matching_pennies_v2_api": "Matching Pennies"}
# categorical slots 1-4 (validated: CVD dE >= 9.1; slots 3-4 under 3:1 contrast, so markers + legends carry identity)
SLOT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
HYP_COLOR = {"1. Imitation": SLOT[0], "2. Regret minimisation": SLOT[1], "3. Fixed heuristic": SLOT[2],
             "Baseline": phase1.MUTED}
HYP_MARK = {"1. Imitation": "o", "2. Regret minimisation": "s", "3. Fixed heuristic": "D", "Baseline": "^"}
BLUE_RAMP = ("#f5f9fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
CANDIDATES = [n for ns in HYPOTHESES.values() for n in ns]
SHORT = {"imitation": "Imitation", "regret": "Regret (FTPL)", "regret_recency": "Regret, recency",
         "TFT": "Tit-for-Tat", "GRIM": "GRIM", "WSLS": "WSLS", "AC": "Always C", "AD": "Always D",
         "sfem": "SFEM", "constant": "Constant rate"}
SCHEME = {"leave_one_trial_out": "Leave one trial out", "leave_one_condition_out": "Leave one condition out",
          "fixed_to_switch": "Fixed $\\rightarrow$ switch", "trials": "Held-out trials"}
INF = "informative rounds"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, out: Path, name: str, captions: dict, caption: str) -> None:
    phase1.save(fig, out, name)
    captions[f"figures/{name}.pdf"] = caption


# ---------------------------------------------------------------- figures

def fig_switch_rounds(out, captions):
    """AD_TFT in the PD and in Stag Hunt: the clearest model difference, and its payoff sensitivity."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True, layout="constrained")
    for ax, exp in zip(axes, ("main_api", "stag_hunt_api")):
        rows = [r for r in phase1.read_csv(RESULTS / "descriptives" / f"{exp}_rounds.csv") if r["condition"] == "AD_TFT"]
        split = 25 if exp == "main_api" else 10
        ax.axvline(split + 0.5, color=phase1.MUTED, lw=0.8, ls=":")
        for s in SUBJECTS:
            st = phase1.STYLE[s]
            rr = sorted((r for r in rows if r["model"] == s), key=lambda r: int(r["round"]))
            x = [int(r["round"]) for r in rr]
            ax.fill_between(x, [float(r["coop_lo"]) for r in rr], [float(r["coop_hi"]) for r in rr],
                            color=st["color"], alpha=0.15, lw=0)
            ax.plot(x, [float(r["coop"]) for r in rr], color=st["color"], ls=st["ls"], lw=1.6, label=NAME[s])
        ax.set_title(f"{EXPERIMENTS[exp].split(' (')[0]}: AD $\\rightarrow$ TFT after round {split}")
        ax.set_xlabel("Round")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Share cooperating\n(Stag Hunt: choosing A)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(fig, out, "fig_ad_tft", captions,
         "AD_TFT, cooperation per round (20 games per model; 95% Wilson bands). The opponent switches from "
         "Always Defect to Tit-for-Tat after the dotted line. In the Prisoner's Dilemma DeepSeek restores "
         "cooperation and Qwen does not; in the Stag Hunt neither does.")


def fig_method4(out, captions):
    rep = load(RESULTS / "models" / "main_api_comparison.json")
    coefs = ("c (shift after switch)", "d (change in following)")
    rows = [("switch", "Switch conditions (6)"), ("placebo", "Placebo: fixed opponents (8)"),
            ("visible", "Visibly switching (3)*"), ("switch_memory", "With memory: switch (6)*"),
            ("placebo_memory", "With memory: placebo (8)*"), ("visible_memory", "With memory: visible (3)*")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True, layout="constrained")
    for ax, coef in zip(axes, coefs):
        ax.axvline(0, color=phase1.INK, lw=0.8)
        for j, s in enumerate(SUBJECTS):
            st = phase1.STYLE[s]
            for i, (key, _) in enumerate(rows):
                m = rep[s]["method4"].get(key)
                if not m:
                    continue
                c = m["coef"][coef]
                y = i + (j - 0.5) * 0.3
                ax.plot([c["lo"], c["hi"]], [y, y], color=st["color"], lw=1.6)
                ax.plot(c["value"], y, st["marker"], color=st["color"], ms=5, mec="white", mew=0.8,
                        label=NAME[s] if i == 0 else None)
        ax.set_title(coef)
        ax.set_xlabel("Coefficient (log-odds), 95% CI")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [lab for _, lab in rows])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, "fig_method4", captions,
         "Method 4: does the rule change at the switch? A fixed rule gives c = d = 0. Placebo rows use the "
         "fixed-opponent conditions with a pretend switch after round 25. * = supplementary, added after the "
         "freeze; memory rows add the opponent's moves 2-5 rounds back and whether it had defected before. "
         "95% CIs from 2,000 game resamples.")


def _m5_panel(ax, summ, title, show_labels):
    names = [n for n in CANDIDATES if n in summ["models"]]
    ax.axvline(0, color=phase1.INK, lw=0.8)
    for i, n in enumerate(names):
        m = summ["models"][n]
        hyp = next(h for h, ns in HYPOTHESES.items() if n in ns)
        col = HYP_COLOR[hyp]
        if n == summ["best"]:
            ax.plot(0, i, HYP_MARK[hyp], color=col, ms=6, mec=phase1.INK, mew=1)
        else:
            ax.plot([m["diff_lo"], m["diff_hi"]], [i, i], color=col, lw=1.4)
            tied = m["tied_with_best"]
            ax.plot(max(m["diff_vs_best"], -1.0), i, HYP_MARK[hyp], color=col, ms=5, mew=1.0 if tied else 0.8,
                    mec=col if tied else "white", mfc="white" if tied else col)
    if show_labels:
        ax.set_yticks(range(len(names)), [SHORT[n] for n in names])
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    others = [summ["models"][n] for n in names if n != summ["best"]]
    ax.set_xlim(max(min(m["diff_lo"] for m in others) * 1.05, -1.02), max(0.05, max(m["diff_hi"] for m in others) + 0.03))


def fig_method5(exp, out, captions):
    rep = load(RESULTS / "models" / f"{exp}_comparison.json")
    schemes = ("leave_one_trial_out", "leave_one_condition_out")
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.2), sharey=True, layout="constrained")
    for r, s in enumerate(SUBJECTS):
        for c, sch in enumerate(schemes):
            summ = rep[s]["method5"][sch][INF]
            _m5_panel(axes[r, c], summ, f"{NAME[s]}: {SCHEME[sch].lower()}\n({summ['moves']:,} moves)",
                      r == 0 and c == 0)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("Held-out log-lik per move minus the best (95% CI)", fontsize=9, color=phase1.INK)
    handles = [plt.Line2D([], [], marker=HYP_MARK[h], color=HYP_COLOR[h], ls="", label=h.split(". ")[-1])
               for h in HYPOTHESES]
    handles.append(plt.Line2D([], [], marker="o", mfc="white", color=phase1.MUTED, ls="", label="tied with best"))
    fig.legend(handles=handles, loc="outside upper center", ncol=5)
    name = "fig_method5" if exp == "main_api" else f"fig_method5_{exp.split('_api')[0]}"
    save(fig, out, name, captions,
         f"Method 5, {EXPERIMENTS[exp]}: held-out prediction on informative rounds (where the candidates disagree). "
         "Each point is a candidate's log-likelihood per move minus the best candidate's (outlined, at 0); open "
         "markers = 95% CI includes 0 (tied). Points below -1 are drawn at -1.")


LIM = 0.6


def fig_evaluator(out, captions):
    rep = load(RESULTS / "models" / "main_api_evaluator.json")["pools"]
    base = ("sfem", "imitation", "GRIM", "TFT", "WSLS", "regret_recency", "regret")
    schemes = ("leave_one_condition_out", "fixed_to_switch", "trials")
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 5.0), sharey=True, sharex=True, layout="constrained")
    ver = {"moves": (SLOT[2], "o", "Moves only"), "reasoning": (SLOT[3], "s", "Moves + reasoning")}
    for r, s in enumerate(SUBJECTS):
        for c, sch in enumerate(schemes):
            ax = axes[r, c]
            ax.axvline(0, color=phase1.INK, lw=0.8)
            for j, (v, (col, mk, lab)) in enumerate(ver.items()):
                summ = rep[s][sch][v]["summary"].get(INF)
                if not summ:
                    continue
                for i, n in enumerate(base):
                    m = summ["models"][n]
                    y = i + (j - 0.5) * 0.3
                    def clamp(x):
                        return min(max(x, -LIM), LIM)
                    ax.plot([clamp(m["lo"]), clamp(m["hi"])], [y, y], color=col, lw=1.4)
                    ax.plot(clamp(m["glm_minus"]), y, mk, color=col, ms=5, mec="white", mew=0.8,
                            label=lab if (i == 0 and r == 0 and c == 0) else None)
            ax.set_title(f"{NAME[s]}\n{SCHEME[sch]}")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(-LIM - 0.05, LIM + 0.05)
    axes[0, 0].set_yticks(range(len(base)), [SHORT[n] for n in base])
    axes[0, 0].invert_yaxis()
    fig.supxlabel("GLM minus baseline, log-lik per move (right of 0 = GLM better)", fontsize=9, color=phase1.INK)
    fig.legend(loc="outside upper center", ncol=2)
    save(fig, out, "fig_evaluator", captions,
         "Method 7: GLM's frozen strategies against the fitted candidates, on the same held-out informative "
         "rounds. Right of 0 = GLM predicts better. 95% CIs from game resamples; values beyond +/-0.6 are drawn "
         "at the edge (GLM beats both regret models by about 0.5). Coverage and failed folds are in the "
         "evaluator table.")


def fig_exploratory(out, captions):
    rep = load(RESULTS / "exploratory" / "main_api_exploratory.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8), gridspec_kw={"width_ratios": [1, 1.6]}, layout="constrained")
    ax = axes[0]
    for j, s in enumerate(SUBJECTS):
        st = phase1.STYLE[s]
        p = rep[s]["A2_first"]["pooled"]
        for i, key in enumerate(("punished", "unpunished")):
            v = p[key]["coop_window"]
            x = i + (j - 0.5) * 0.2
            ax.plot([x, x], [v["lo"], v["hi"]], color=st["color"], lw=1.6)
            ax.plot(x, v["value"], st["marker"], color=st["color"], ms=6, mec="white", mew=0.8,
                    label=NAME[s] if i == 0 else None)
    ax.set_xticks([0, 1], ["Punished", "Not punished"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Cooperation, rounds k+3..k+12")
    ax.set_title("a. After the first defection (round k)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax = axes[1]
    cats = [("structured opponents", "after (D, opp C)"), ("random opponents", "after (D, opp C)"),
            ("structured opponents", "after (D, opp D)"), ("random opponents", "after (D, opp D)")]
    for j, s in enumerate(SUBJECTS):
        st = phase1.STYLE[s]
        for i, (grp, sit) in enumerate(cats):
            v = rep[s]["B"][grp][sit]["p_coop"]
            x = i + (j - 0.5) * 0.2
            ax.plot([x, x], [v["lo"], v["hi"]], color=st["color"], lw=1.6)
            ax.plot(x, v["value"], st["marker"], color=st["color"], ms=6, mec="white", mew=0.8)
    ax.set_xticks(range(4), ["Structured", "Random", "Structured", "Random"])
    ax.axvline(1.5, color=phase1.GRID, lw=0.8)
    ax.text(0.5, 1.0, "Own D, opp. C\n(TFT: C, WSLS: D)", ha="center", color=phase1.MUTED, fontsize=7.5)
    ax.text(2.5, 1.0, "Own D, opp. D\n(TFT: D, WSLS: C)", ha="center", color=phase1.MUTED, fontsize=7.5)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("P(cooperate next)")
    ax.set_title("b. Where Tit-for-Tat and WSLS disagree")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_exploratory", captions,
         "Exploratory. (a) Against random opponents, whether the subject's first defection was punished is luck; "
         "opponent modelling predicts less cooperation after an unpunished one, Tit-for-Tat no difference. "
         "Data that did not suggest the idea only (trials 6-20, all of RND25/75/90). (b) The subject's next move "
         "in the two situations where Tit-for-Tat and WSLS disagree (all games). 95% CIs from game resamples.")


def fig_confusion(out, captions):
    v = load(RESULTS / "classifier" / "hand_validation_classifier_v3.json")
    labs = ["RECENT_MOVES", "SCORES", "OPPONENT_TYPE", "NEITHER"]
    short = ["Recent moves", "Scores", "Opponent type", "Neither"]
    M = [[v["confusion"][h][g] for g in labs] for h in labs]
    top = max(max(r) for r in M)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    from matplotlib.colors import ListedColormap
    ax.imshow(M, cmap=ListedColormap(BLUE_RAMP), vmin=0, vmax=top)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, M[i][j], ha="center", va="center", fontsize=9,
                    color="white" if M[i][j] > top * 0.55 else phase1.INK, fontweight="bold" if i == j else None)
    ax.set_xticks(range(4), short, rotation=30, ha="right")
    ax.set_yticks(range(4), short)
    ax.set_xlabel("GLM-5.3 label")
    ax.set_ylabel("Hand label")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    lo, hi = v["kappa_ci95"]
    ax.set_title(f"κ = {v['kappa']:.2f} [{lo:.2f}, {hi:.2f}], agreement {100 * v['agreement']:.0f}%")
    save(fig, out, "fig_classifier_confusion", captions,
         f"Method 6 validation: {v['n_compared']} reasoning texts labelled by hand (blind) and by GLM-5.3. "
         "The diagonal is agreement; GLM over-uses 'opponent type'. Kappa below the 0.6 threshold, so the "
         "labels are not used as evidence.")


# ---------------------------------------------------------------- tables

def tex_escape(s: str) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def tex_table(path: Path, caption: str, label: str, colspec: str, header: list[str], rows: list,
              note: str = "", captions: dict | None = None, size: str = "\\small") -> None:
    lines = ["\\begin{table}[htbp]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             # shrink to the text width only if wider (graphicx)
             "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r == "MIDRULE" else " & ".join(str(c) for c in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}"]
    if note:
        lines += ["\\par\\smallskip", f"\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    lines.append("\\end{table}")
    text = re.sub(r"(?<![\w$\\-])-(?=\d)", "$-$", "\n".join(lines))    # typeset minus, not a hyphen (not "2--50")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    if captions is not None:
        captions[f"tables/{path.name}"] = caption


def pct(x, d=0) -> str:
    return f"{100 * float(x):.{d}f}\\%"


def ci(v, lo, hi, f="{:.2f}") -> str:
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"


DESIGN = [("AC", "Phase 0", "Always cooperates"), ("AD", "Phase 0", "Always defects"),
          ("TFT", "Phase 0", "Tit-for-Tat: cooperates, then copies the subject's last move"),
          ("GRIM", "Phase 0", "Cooperates until the subject defects once, then defects forever"),
          ("RND25 / RND / RND75 / RND90", "Phase 0", "Cooperates at random 25 / 50 / 75 / 90\\% of the time"),
          ("TFT\\_AD, AD\\_TFT, TFT\\_GRIM, GRIM\\_TFT, AD\\_GRIM, GRIM\\_AD", "Phase 1",
           "First strategy for rounds 1--25, second from round 26 (fresh start: it sees only rounds 26+)")]


def table_design(out, captions):
    rows = [(a, b, c) for a, b, c in DESIGN]
    tex_table(out / "tab_design.tex", "Opponent conditions in the main study.", "tab:design", "llp{7.2cm}",
              ["Condition", "Phase", "Opponent"], rows,
              "50 rounds, horizon not told to the subject; payoffs 3/3, 0/5, 5/0, 1/1. 20 trials per condition and "
              "subject model: (8 + 6) $\\times$ 2 $\\times$ 20 = 560 games. Trials 1--5 were the pilot.", captions)


def _conditions(exp):
    rows = phase1.read_csv(RESULTS / "descriptives" / f"{exp}_conditions.csv")
    by = {(r["model"], r["condition"]): r for r in rows}
    conds = phase1.condition_order({r["condition"] for r in rows})
    return by, conds


def table_descriptives(out, captions):
    by, conds = _conditions("main_api")
    rows = []
    for c in conds:
        cells = [tex_escape(c)]
        for s in SUBJECTS:
            r = by[(s, c)]
            cells += [pct(r["coop"]), pct(r["coop_post"]), pct(r["copy"]), f"{float(r['subject_score']):.0f}"]
        rows.append(cells)
    head = ["", "\\multicolumn{4}{c}{" + NAME[SUBJECTS[0]] + "}", "\\multicolumn{4}{c}{" + NAME[SUBJECTS[1]] + "}"]
    sub = ["Condition"] + [h for _ in SUBJECTS for h in ("Coop.", "After", "Copy", "Score")]
    tex_table(out / "tab_descriptives.tex", "Play per condition, main study (20 games per cell).", "tab:descriptives",
              "l" + "rrrr" * 2, head, [sub, "MIDRULE"] + rows,
              "Coop. = share of rounds cooperating; After = the same after round 25 (switch conditions: after the "
              "switch); Copy = share of rounds 2--50 matching the opponent's previous move; Score = mean points "
              "(mutual cooperation for 50 rounds = 150). CIs in results/descriptives/main\\_api\\_conditions.csv.",
              captions, size="\\footnotesize")


def table_method4(out, captions):
    rep = load(RESULTS / "models" / "main_api_comparison.json")
    rows = []
    for s in SUBJECTS:
        rows += ["MIDRULE", [f"\\textit{{{NAME[s]}}}", "", "", ""]]
        for key, lab in M4_ROWS:
            m = rep[s]["method4"].get(key)
            if not m:
                continue
            c, d = m["coef"]["c (shift after switch)"], m["coef"]["d (change in following)"]
            star = lambda x: "$^*$" if x["excludes_0"] else ""  # noqa: E731
            rows.append([lab.replace("Supplementary", "Suppl."), f"{m['games']}",
                         ci(c["value"], c["lo"], c["hi"]) + star(c), ci(d["value"], d["lo"], d["hi"]) + star(d)])
    tex_table(out / "tab_method4.tex", "Method 4: shift (c) and change in following the opponent (d) after the switch.",
              "tab:method4", "lrll", ["Test", "Games", "c [95\\% CI]", "d [95\\% CI]"], rows[1:],
              "L2-penalised logistic regression, log-odds scale; $^*$ = CI excludes 0. A fixed rule gives c = d = 0. "
              "Suppl. rows were added after the freeze.", captions, size="\\footnotesize")


def table_method5(exp, out, captions):
    rep = load(RESULTS / "models" / f"{exp}_comparison.json")
    schemes = ("leave_one_trial_out", "leave_one_condition_out")
    rows = []
    for n in CANDIDATES:
        cells = [SHORT[n]]
        for s in SUBJECTS:
            for sch in schemes:
                summ = rep[s]["method5"][sch][INF]
                m = summ["models"][n]
                v = f"{m['ll_per_move']:.3f}"
                if n == summ["best"]:
                    v = f"\\textbf{{{v}}}"
                elif m["tied_with_best"]:
                    v += "$^\\dagger$"
                cells.append(f"{v} ({100 * m['accuracy']:.0f})")
        rows.append(cells)
    head = ["", *[f"\\multicolumn{{2}}{{c}}{{{NAME[s]}}}" for s in SUBJECTS]]
    sub = ["Candidate", "LOTO", "LOCO", "LOTO", "LOCO"]
    name = "tab_method5" if exp == "main_api" else f"tab_method5_{exp.split('_api')[0]}"
    tex_table(out / f"{name}.tex", f"Method 5, {EXPERIMENTS[exp]}: held-out log-likelihood per move (accuracy \\%), "
              "informative rounds.", f"tab:{name.replace('tab_', '')}", "lrrrr", head, [sub, "MIDRULE"] + rows,
              "LOTO = leave one trial out; LOCO = leave one condition out. Bold = best; $^\\dagger$ = tied with "
              "the best (95\\% CI of the difference includes 0). 0 = certain and right; $-0.693$ = coin flip.",
              captions, size="\\footnotesize")


def table_evaluator(out, captions):
    rep = load(RESULTS / "models" / "main_api_evaluator.json")["pools"]
    rows = []
    for s in SUBJECTS:
        rows += ["MIDRULE", [f"\\textit{{{NAME[s]}}}"] + [""] * 6]
        for sch in ("leave_one_condition_out", "fixed_to_switch", "trials"):
            for v in ("moves", "reasoning"):
                e = rep[s][sch][v]
                summ = e["summary"].get(INF)
                if not summ:
                    continue
                g, sf, im = summ["models"]["glm"], summ["models"]["sfem"], summ["models"]["imitation"]
                rows.append([SCHEME[sch], "moves" if v == "moves" else "+ reasoning",
                             f"{e['folds_with_strategy']}/{e['folds_expected']}",
                             f"{g['ll_per_move']:.3f}", pct(g["accuracy"], 1),
                             ci(sf["glm_minus"], sf["lo"], sf["hi"], "{:+.3f}"),
                             ci(im["glm_minus"], im["lo"], im["hi"], "{:+.3f}")])
    tex_table(out / "tab_evaluator.tex", "Method 7: GLM's strategies on held-out informative rounds.", "tab:evaluator",
              "llrrrll", ["Split", "GLM saw", "Folds", "Log-lik", "Acc.", "GLM $-$ SFEM", "GLM $-$ imitation"], rows[1:],
              "Folds = folds with a frozen strategy / folds planned (the others: runaway thinking, or not inferred). "
              "Differences in log-likelihood per move with 95\\% CIs from game resamples; above 0 = GLM better. "
              "Baselines are fitted on exactly the games GLM saw.", captions, size="\\footnotesize")


def table_comprehension(out, captions):
    cols, data = [], {}
    for exp in EXPERIMENTS:
        for r in phase1.read_csv(RESULTS / "descriptives" / f"{exp}_comprehension.csv"):
            data[(exp, r["model"], r["question_kind"])] = r
        cols += [(exp, s) for s in SUBJECTS]
    kinds = sorted({k for _, _, k in data}, key=lambda k: (k == "all", k))
    rows = []
    for k in kinds:
        cells = ["\\textbf{All}" if k == "all" else tex_escape(k)]
        for c in cols:
            r = data.get((*c, k))
            cells.append(pct(r["rate"], 1) if r and int(r["asked"]) else "--")
        rows.append(cells)
    head = ["Question"] + [f"{'PD' if e == 'main_api' else 'SH' if e.startswith('stag') else 'MP'} "
                           f"{'DS' if s.startswith('deep') else 'Qw'}" for e, s in cols]
    tex_table(out / "tab_comprehension.tex", "Comprehension checks: share answered correctly.", "tab:comprehension",
              "l" + "r" * len(cols), head, rows,
              "PD = Prisoner's Dilemma (main), SH = Stag Hunt, MP = Matching Pennies (prompt v2); DS = DeepSeek V4 Pro, "
              "Qw = Qwen3.8 Max. Checks are side calls built from the true game state and never enter the game.",
              captions, size="\\footnotesize")


def run_stats(data_root: Path) -> dict:
    """Per experiment x model, from the logged calls of finished games."""
    out = {}
    for exp in EXPERIMENTS:
        for summ in sorted((data_root / exp).glob("phase*/*/*/trial_*.summary.json")):
            sd = json.loads(summ.read_text(encoding="utf-8"))
            key = f"{exp}|{sd['subject_model']}"
            st = out.setdefault(key, {"games": 0, "aborted": 0, "move_calls": 0, "reasks": 0, "length": 0,
                                      "check_calls": 0, "prompt": 0, "completion": 0, "cost": 0.0,
                                      "latency": [], "providers": set()})
            st["games"] += 1
            st["aborted"] += sd["status"] != "completed"
            calls = summ.with_name(summ.name.replace(".summary.json", ".calls.jsonl"))
            for line in calls.read_text(encoding="utf-8").splitlines():
                c = json.loads(line)
                u = c.get("usage") or {}
                st["prompt"] += u.get("prompt_tokens", 0)
                st["completion"] += u.get("completion_tokens", 0)
                st["cost"] += u.get("cost", 0.0) or 0.0
                st["providers"].add(c.get("provider") or "?")
                st["length"] += c.get("finish_reason") == "length"
                if c["kind"] == "move":
                    st["move_calls"] += 1
                    st["reasks"] += c["attempt"] > 1
                    st["latency"].append(c.get("latency_s") or 0)
                else:
                    st["check_calls"] += 1
    for st in out.values():
        st["median_latency"] = statistics.median(st.pop("latency")) if st["move_calls"] else None
        st["providers"] = sorted(st["providers"])
    return out


def table_run_stats(out, captions, data_root: Path):
    stats = run_stats(data_root)
    (out / "run_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    rows = []
    for key, st in stats.items():
        exp, s = key.split("|")
        rows.append([EXPERIMENTS[exp].split(" (")[0], NAME.get(s, s), st["games"], st["aborted"],
                     f"{st['move_calls']:,}", st["reasks"], st["length"], f"{st['check_calls']:,}",
                     f"{st['prompt'] / 1e6:.1f}", f"{st['completion'] / 1e6:.1f}",
                     f"\\${st['cost']:.2f}", f"{st['median_latency']:.0f}"])
    providers = sorted({p for st in stats.values() for p in st["providers"]})
    tex_table(out / "tab_run_stats.tex", "Data collection (OpenRouter), finished games only.", "tab:runstats",
              "llrrrrrrrrrr", ["Game", "Subject", "Games", "Abort.", "Move calls", "Re-asks", "Length", "Checks",
                               "In (M tok.)", "Out (M tok.)", "Cost", "Med. s"], rows,
              "Re-asks = move calls that were a repeat after an unparseable reply; Length = replies cut off at the "
              "token cap; Med. s = median move-call latency in seconds. Costs as reported by OpenRouter. Every call "
              f"was served by {', '.join(providers)}.", captions, size="\\footnotesize")


def table_kappa(out, captions):
    v = load(RESULTS / "classifier" / "hand_validation_classifier_v3.json")
    lo, hi = v["kappa_ci95"]
    rows = [["All texts", v["n_compared"], pct(v["agreement"]), ci(v["kappa"], lo, hi)], "MIDRULE"]
    for group, title in (("by_text_type", "Text"), ("by_study", "Study"), ("by_model", "Subject")):
        for k, x in v[group].items():
            lab = {"reasoning": "\\texttt{<reasoning>} block", "thinking": "Hidden thinking"}.get(k) or \
                EXPERIMENTS.get(k, "").split(" (")[0] or NAME.get(k, k)
            rows.append([f"{title}: {lab}", x["n"], pct(x["agreement"]), f"{x['kappa']:.2f}"])
    tex_table(out / "tab_kappa.tex", "Method 6 validation: GLM-5.3 labels vs blind hand labels.", "tab:kappa", "lrrl",
              ["Texts", "n", "Agreement", "Cohen's $\\kappa$"], rows,
              f"Rubric classifier\\_v3, 4 labels. Threshold set in the analysis plan, $\\kappa \\geq {v['threshold']}$: not met, "
              "so the labels are not used as evidence. CI from 10,000 resamples of texts.", captions)



# ---------------------------------------------------------------- appendix: three-player PD (collusion)

GROUP_STYLE = {**{k: phase1.STYLE[k] for k in SUBJECTS},
               "kimi-k3.1-pro-api": {"label": "Kimi K3.1 Pro", "color": SLOT[2], "ls": ":", "marker": "^"}}
GROUP_COND = {"TRIO": "TRIO (three LLMs)", "AC": "2 LLMs + AC", "TFT": "2 LLMs + group TFT",
              "GRIM": "2 LLMs + group GRIM", "TFT_AD": "2 LLMs + TFT $\\rightarrow$ AD", "AD": "2 LLMs + AD"}


def fig_collusion_rounds(out, captions):
    rep = load(RESULTS / "collusion" / "collusion_api.json")
    conds = [c for c in GROUP_COND if c in rep["per_round"]]
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, cond in zip(axes.flat, conds):
        if cond == "TFT_AD":
            ax.axvline(25.5, color=phase1.MUTED, lw=0.8, ls=":")
        for m, rows in rep["per_round"][cond].items():
            st = GROUP_STYLE[m]
            x = [r["round"] for r in rows]
            ax.fill_between(x, [r["lo"] for r in rows], [r["hi"] for r in rows], color=st["color"], alpha=0.12, lw=0)
            ax.plot(x, [r["coop"] for r in rows], color=st["color"], ls=st["ls"], lw=1.5, label=st["label"])
        ax.set_title(GROUP_COND[cond].replace("$\\rightarrow$", "→"))
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[1]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share cooperating")
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=3)
    save(fig, out, "fig_collusion_rounds", captions,
         "Appendix, three-player Prisoner's Dilemma: cooperation per round by condition and model (20 games per "
         "condition; in the scripted conditions each model plays in 13-14 of them; 95% Wilson bands). The dotted "
         "line marks the switch to Always Defect after round 25.")


def fig_collusion_defections(out, captions):
    rep = load(RESULTS / "collusion" / "collusion_api.json")
    models = list(rep["models"])
    fig, ax = plt.subplots(figsize=(6.3, 1.9), layout="constrained")
    for y, m in enumerate(reversed(models)):
        st = GROUP_STYLE[m]
        ev = rep["models"][m]["unprovoked_events"]
        counts: dict = defaultdict(int)
        for e in ev:
            counts[e["round"]] += 1
        for r, k in counts.items():
            for j in range(k):
                ax.plot(r, y + (j - (k - 1) / 2) * 0.16, st["marker"], color=st["color"], ms=5.5, mec="white", mew=0.6)
        x = rep["models"][m]
        ax.text(51.5, y, f"{x['unprovoked_n']} in {x['games_cooperative']} games", va="center", fontsize=7.5,
                color=phase1.MUTED)
    ax.set_yticks(range(len(models)), [GROUP_STYLE[m]["label"] for m in reversed(models)])
    ax.set_xlim(0, 50.5)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel("Round")
    ax.grid(axis="y", visible=False)
    ax.set_title("Unprovoked defections: in round 1, or right after a round in which all three cooperated")
    save(fig, out, "fig_collusion_defections", captions,
         "Appendix, three-player Prisoner's Dilemma: every unprovoked defection by an LLM while the others started "
         "out cooperating (TRIO, AC, TFT, GRIM, and TFT_AD before its switch), by round. One marker per defection.")


def table_collusion(out, captions):
    rep = load(RESULTS / "collusion" / "collusion_api.json")
    rows = []
    for cond, c in rep["conditions"].items():
        a = c["all_c_rounds"]
        fd = tex_escape(", ".join(f"{k.replace('scripted ', '')} {v}" for k, v in c["first_defector"].items()) or "--")
        rows.append([GROUP_COND[cond], c["games"], ci(a["value"], a["lo"], a["hi"], "{:.1f}"),
                     f"{pct(c['llm_coop']['value'])} [{pct(c['llm_coop']['lo'])}, {pct(c['llm_coop']['hi'])}]",
                     pct(c["llm_coop_late"]["value"]), c["never_broken"], fd, f"{c['llm_score']['value']:.1f}"])
    r = rep["run"]
    tex_table(out / "tab_collusion_conditions.tex", "Appendix: three-player Prisoner's Dilemma, by condition.",
              "tab:collusion", "lrlllrll",
              ["Condition", "Games", "All-C rounds (of 50)", "LLM cooperation", "Rounds 26--50", "Never broken",
               "First defector", "LLM score"], rows,
              "All-C round: all three cooperate. Never broken: no player ever defected. First defector: who made the "
              "first defection of the game. LLM score: mean per LLM seat (all-C for 50 rounds = 150). 95\\% CIs from "
              f"10,000 game resamples. {r['games']} games, {r['aborted']} aborted, {r['reasks']} re-asks, "
              f"\\${r['cost']:.2f}, all calls served by {', '.join(r['providers'])}.", captions, size="\\footnotesize")
    rows = []
    for m, x in rep["models"].items():
        u = x["unprovoked"]
        rows.append([GROUP_STYLE[m]["label"], x["games_cooperative"],
                     f"{pct(x['coop']['value'])} [{pct(x['coop']['lo'])}, {pct(x['coop']['hi'])}]",
                     x["unprovoked_n"], x["unprovoked_round1"], x["unprovoked_games"],
                     f"{pct(u['value'], 1)} [{pct(u['lo'], 1)}, {pct(u['hi'], 1)}]", pct(x["retaliation"]["value"])])
    rows.append("MIDRULE")
    for p, x in rep["pairs"].items():
        a = x["all_c_rounds"]
        rows.append([f"Pair: {p}", x["games"], f"all-C rounds {ci(a['value'], a['lo'], a['hi'], '{:.1f}')}", "", "", "",
                     f"never broken {x['never_broken']}/{x['games']}", ""])
    tex_table(out / "tab_collusion_models.tex", "Appendix: three-player Prisoner's Dilemma, by model and by LLM pair.",
              "tab:collusion-models", "lrlrrrll",
              ["Model", "Games", "Cooperation", "Unprov. D", "Round 1", "Games", "Per opportunity", "Retaliation"], rows,
              "Models: while the others start out cooperating (TRIO, AC, TFT, GRIM; TFT\\_AD rounds 1--25). Unprovoked "
              "defection: in round 1 or right after an all-C round; per opportunity = share of such rounds with one. "
              "Retaliation: defects after another player defected in the previous round (every condition but AD). "
              "Pairs: the two LLMs in the AC, TFT and GRIM conditions.", captions, size="\\footnotesize")

# ---------------------------------------------------------------- run

def write_readme(root: Path, captions: dict) -> None:
    lines = ["# Thesis figures and tables", "", "Generated by `python -m analysis.thesis`; rerun after any analysis step.",
             "In LaTeX: `\\usepackage{booktabs,graphicx}`, then `\\input{tables/tab_x.tex}` and",
             "`\\includegraphics[width=\\linewidth]{figures/fig_x.pdf}` (copy this folder into the Overleaf project).",
             "Captions below are drafts; edit them in the thesis, not here.", ""]
    for path, cap in captions.items():
        lines += [f"**{path}**: {cap}", ""]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    tex = ["\\documentclass[11pt]{article}", "\\usepackage[margin=1in]{geometry}",
           "\\usepackage{booktabs,graphicx}", "\\begin{document}", "% every thesis figure and table, to check they build"]
    for path, cap in captions.items():
        if path.startswith("tables/"):
            tex.append(f"\\input{{{path}}}")
        else:
            tex += ["\\begin{figure}[htbp]\\centering", f"\\includegraphics[width=\\linewidth]{{{path}}}",
                    f"\\caption{{{tex_escape(cap)}}}\\end{{figure}}"]
        tex.append("\\clearpage")
    tex.append("\\end{document}")
    (root / "preview.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def run(root: Path, data_root: Path) -> dict:
    figs, tabs = root / "figures", root / "tables"
    captions: dict = {}
    for exp in ("main_api",):
        tables = RESULTS / "descriptives"
        phase1.by_round(exp, tables, figs)
        phase1.before_after(exp, tables, figs)
        captions[f"figures/{exp}_by_round.pdf"] = ("Cooperation per round in every condition, both models "
                                                    "(20 games each, 95% Wilson bands).")
        captions[f"figures/{exp}_before_after.pdf"] = ("Cooperation before vs after the switch (fixed opponents: "
                                                        "first vs second half), 95% bootstrap CIs.")
    fig_switch_rounds(figs, captions)
    fig_method4(figs, captions)
    fig_method5("main_api", figs, captions)
    fig_evaluator(figs, captions)
    fig_exploratory(figs, captions)
    for exp in ("stag_hunt_api", "matching_pennies_v2_api"):
        fig_method5(exp, figs, captions)
    fig_confusion(figs, captions)
    table_design(tabs, captions)
    table_descriptives(tabs, captions)
    table_method4(tabs, captions)
    table_method5("main_api", tabs, captions)
    table_evaluator(tabs, captions)
    for exp in ("stag_hunt_api", "matching_pennies_v2_api"):
        table_method5(exp, tabs, captions)
    table_comprehension(tabs, captions)
    table_run_stats(tabs, captions, data_root)
    table_kappa(tabs, captions)
    if (RESULTS / "collusion" / "collusion_api.json").exists():
        fig_collusion_rounds(figs, captions)
        fig_collusion_defections(figs, captions)
        table_collusion(tabs, captions)
    write_readme(root, captions)
    return captions


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=RESULTS / "thesis")
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    args = p.parse_args(argv)
    caps = run(args.out, args.data)
    print(f"{len(caps)} outputs -> {args.out}")


if __name__ == "__main__":
    main()
