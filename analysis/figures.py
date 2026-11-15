"""Phase 1 figures, drawn from the tables that analysis.descriptives writes (run that first).

Run:  .venv\\Scripts\\python.exe -m analysis.figures
Writes to results/figures/, as PNG (for viewing) and PDF (for LaTeX):
  <exp>_by_round     cooperation rate per round, one panel per condition, both models (95% Wilson bands)
  <exp>_before_after cooperation before vs after the switch (or first vs second half), 95% bootstrap CIs

Needs matplotlib (requirements-analysis.txt); the game code itself does not.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")      # files only, no window
import matplotlib.pyplot as plt  # noqa: E402

from analysis.descriptives import EXPERIMENTS  # noqa: E402

# Categorical slots 1-2 of the reference palette; validated on white (CVD dE 24.7, contrast >= 3:1).
# Line style is a second cue, so the models never differ by colour alone.
STYLE = {
    "deepseek-v4-pro-api": {"label": "DeepSeek V4 Pro", "color": "#2a78d6", "ls": "-", "marker": "o"},
    "qwen3.8-max-api": {"label": "Qwen3.8 Max", "color": "#eb6834", "ls": "--", "marker": "s"},
}
FALLBACK_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
INK, MUTED, GRID = "#33332f", "#6b6a64", "#e1e0d9"
ORDER = ["AC", "AD", "TFT", "GRIM", "ALT", "RND25", "RND", "RND75", "RND90",
         "TFT_AD", "GRIM_AD", "AD_TFT", "AD_GRIM", "TFT_GRIM", "GRIM_TFT", "AC_AD", "RND75_RND25"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 9,
    "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(model: str, i: int) -> dict:
    return STYLE.get(model, {"label": model, "color": FALLBACK_COLORS[i % 4], "ls": "-", "marker": "o"})


def condition_order(conditions) -> list[str]:
    known = [c for c in ORDER if c in conditions]
    return known + sorted(set(conditions) - set(known))


def ylabel(experiment: str) -> str:
    return "Cooperation rate" if experiment == "main_api" else "Share choosing A"


def save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    for p in paths:   # no creation date in the PDF, so a rerun on the same data gives identical files
        fig.savefig(p, metadata={"CreationDate": None} if p.suffix == ".pdf" else None)
    plt.close(fig)
    return paths


def by_round(experiment: str, tables: Path, out: Path) -> list[Path]:
    rows = read_csv(tables / f"{experiment}_rounds.csv")
    cond_rows = read_csv(tables / f"{experiment}_conditions.csv")
    split = {(r["phase"], r["condition"]): int(r["split"]) for r in cond_rows}
    series = defaultdict(list)
    for r in rows:
        series[(r["condition"], r["model"])].append(r)
    phase_of = {r["condition"]: r["phase"] for r in rows}
    conds = condition_order({r["condition"] for r in rows})
    models = sorted({r["model"] for r in rows})

    cols = 4
    nrows = -(-len(conds) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(7.2, 1.55 * nrows + 0.5), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(conds):]:
        ax.remove()
    for ax, cond in zip(axes.flat, conds):
        if phase_of[cond] == "phase1":
            ax.axvline(split[("phase1", cond)] + 0.5, color=MUTED, lw=0.8, ls=":", zorder=1)
        for i, model in enumerate(models):
            pts = series.get((cond, model))
            if not pts:
                continue
            s = style(model, i)
            x = [int(p["round"]) for p in pts]
            ax.fill_between(x, [float(p["coop_lo"]) for p in pts], [float(p["coop_hi"]) for p in pts],
                            color=s["color"], alpha=0.15, lw=0, zorder=2)
            ax.plot(x, [float(p["coop"]) for p in pts], color=s["color"], ls=s["ls"], lw=1.4, zorder=3,
                    label=s["label"])
        ax.set_title(cond.replace("_", " → "), pad=3)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "50%", "100%"])
        ax.set_xlim(1, int(rows[-1]["round"]) if rows else 50)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel(experiment))
    for ax in axes.flat[max(0, len(conds) - cols):len(conds)]:
        ax.set_xlabel("Round")
        ax.xaxis.set_tick_params(labelbottom=True)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 1.0, "dotted line: opponent switches; bands: 95% CI", ha="right", va="top",
             color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))   # 0.3 in. kept for the legend
    return save(fig, out, f"{experiment}_by_round")


def before_after(experiment: str, tables: Path, out: Path) -> list[Path]:
    rows = read_csv(tables / f"{experiment}_conditions.csv")
    conds = condition_order({r["condition"] for r in rows})
    models = sorted({r["model"] for r in rows})
    lookup = {(r["condition"], r["model"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(6.0, 0.36 * len(conds) * len(models) / 2 + 1.1))
    offsets = [(-0.18 + 0.36 * i / max(1, len(models) - 1)) if len(models) > 1 else 0 for i in range(len(models))]
    for i, model in enumerate(models):
        s = style(model, i)
        for j, cond in enumerate(conds):
            r = lookup.get((cond, model))
            if not r:
                continue
            y = j + offsets[i]
            pre, post = float(r["coop_pre"]), float(r["coop_post"])
            ax.plot([pre, post], [y, y], color=s["color"], lw=1.0, alpha=0.6, zorder=2)
            for key, filled in (("coop_pre", False), ("coop_post", True)):
                v, lo, hi = float(r[key]), float(r[key + "_lo"]), float(r[key + "_hi"])
                ax.plot([lo, hi], [y, y], color=s["color"], lw=2.2, alpha=0.35, solid_capstyle="round", zorder=2)
                ax.plot(v, y, marker=s["marker"], ms=6, color=s["color"], mec="white" if filled else s["color"],
                        mfc=s["color"] if filled else "white", mew=1.0, ls="none", zorder=3)
        ax.plot([], [], marker=s["marker"], color=s["color"], ls="none", ms=6, label=s["label"])
    ax.plot([], [], marker="o", color=MUTED, mfc="white", ls="none", ms=6, label="before / first half")
    ax.plot([], [], marker="o", color=MUTED, ls="none", ms=6, label="after / second half")
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c.replace("_", " → ") for c in conds])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(ylabel(experiment) + " (95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0 + 0.9 / (len(conds) + 2)), ncol=4, fontsize=8,
              handletextpad=0.3, columnspacing=1.0)
    return save(fig, out, f"{experiment}_before_after")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    p.add_argument("--tables", type=Path, default=Path("results/descriptives"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    args = p.parse_args(argv)
    for exp in args.experiments:
        paths = by_round(exp, args.tables, args.out) + before_after(exp, args.tables, args.out)
        print(f"{exp}: " + ", ".join(p.name for p in paths if p.suffix == ".png"))


if __name__ == "__main__":
    main()
