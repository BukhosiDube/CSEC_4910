# Analysis plan changes after the DeepSeek pilot

Decided 2026-11-04, after the first 50 DeepSeek games and before any main results were analysed.
The full methods are in the "Data Analysis Methods" doc; this file records what changed and why.
**Disclose these changes in Methods:** they came from the pilot, and that is what a pilot is for.

## What the pilot showed

- DeepSeek copied the opponent's previous move in 2,430 of 2,450 decisions (99.2%).
- 25 of the 50 games were cooperation from start to finish.
- `TFT_GRIM` and `GRIM_TFT` show no visible switch: a cooperating model never provokes either
  strategy, so the opponent cooperates throughout.

The original plan assumed noisier play. Play this predictable breaks some of the planned statistics
and hides the difference between two of the hypotheses.

## The changes

| # | Before | Now | Why |
|---|---|---|---|
| 1 | 10 conditions, 400 games | **14 conditions, 560 games**: adds random opponents that cooperate 50% (RND), 25%, 75% and 90% of the time | Other opponents settle into long runs of one move, so copying the last move and copying the recent majority look identical. Random moves vary, which separates them. The different rates show how play depends on how cooperative the opponent is. |
| 2 | Models fitted within each condition | **Fitted once per subject model, across all conditions** | Against Always Cooperate every move is C, so a single condition has nothing to fit. |
| 3 | Plain logistic regression | **Regularised (L2) logistic regression**, strength chosen by cross-validation | Near-perfect prediction makes plain regression's coefficients run toward infinity. |
| 4 | Strict rules compared as they are | **Every strict rule has a small fitted error rate** | One off-rule move would otherwise count as impossible and rule out Tit-for-Tat outright. |
| 5 | Accuracy over all rounds | **Primary score uses informative rounds**: those where the candidate rules predict different moves | In all-cooperate games every cooperative rule scores 100%, which says nothing. |
| 6 | Leave one trial out only | **Also leave one condition out** | Predicting an opponent the model never saw is the harder and more convincing test. |
| 7 | Wilcoxon test across 20 folds, with a Holm correction | **Game-level bootstrap**: resample whole games, 95% confidence interval on the difference in held-out log-likelihood | Rounds in a game are not independent, and near-identical folds make the rank test unreliable. |
| 8 | One regret model | **Also a recency-weighted version** with a fitted decay | Standard regret predicts defection almost everywhere, so a reviewer could call it a strawman. If both versions lose, the result is stronger. |

Not changed: the game, the prompts, the 20 trials per condition, the reasoning labels (Method 6),
the evaluator (Method 7), and all existing games (their game IDs are the same).

## How the hypotheses are now told apart

| Result | Points to |
|---|---|
| In RND games, moves follow the opponent's last move only | Fixed Tit-for-Tat-like rule |
| In RND games, moves depend on the last several moves | Imitation of recent behaviour |
| Cooperation fades regardless of the opponent, or tracks cumulative payoffs | Regret minimization |
| The same fitted rule works before and after the switch | Supports a fixed rule, not a change of strategy |

## Accepted limits

- `TFT_GRIM` and `GRIM_TFT` stay in the data and are stated as a challenge in the thesis, so in
  practice there are 4 switch conditions with a visible switch.
- The random opponents do not switch, so they show how the model reads history, not how it reacts to a switch.
- A random opponent may be treated differently from a structured one. The random-opponent results complement
  the other conditions; they do not replace them.

## Exploratory: opponent modelling

The three hypotheses (imitation, regret minimization, fixed heuristic) stay the study's hypotheses.
Opponent modelling is **not** a fourth one: the idea came from the pilot, so it cannot be presented as
if it had been predicted. It is an exploratory analysis, labelled as such in the thesis.

**Where it came from (pilot, trials 1 to 5).** Both models copied the opponent's last move about 99%
of the time against structured opponents (Qwen 2,429 of 2,450; DeepSeek 2,430 of 2,450) but about 50%
of the time against RND (Qwen 125 of 245; DeepSeek 130 of 245), settling into permanent defection.
Neither copying nor a fixed rule explains that, and regret alone does not either, since neither model
ever exploited Always Cooperate.

**The idea, written down before the remaining trials are played.** The model judges what kind of
player it faces, and in particular whether the opponent responds to what it does. It then cooperates
with players who reciprocate and defects against players who do not.

**How it is checked, on data that did not suggest it.** Only trials 6 to 20, plus all trials of RND25,
RND75 and RND90, which did not exist when the idea was formed.

| Evidence | Supports the idea | Counts against it |
|---|---|---|
| Moves against random opponents | Defection settles at all cooperation rates, because none of them respond | Moves follow the opponent's last move about as often as with structured opponents |
| Reasoning labels (Method 6) | "Infers the opponent's type" is more common against random opponents and after a switch | That label is rare, or no more common there |
| Evaluator (Method 7) | Without being told the idea, GLM writes a strategy that depends on whether the opponent reciprocates, and it beats the three hypotheses on unseen opponents | GLM's strategies predict no better than the three hypotheses |

**Known gap.** Always Cooperate does not respond to the model either, yet neither model defected
against it to find out. RND90 is the closest test of this, and any explanation must account for it.

**Reporting.** Hypothesis tests first, then a separate section labelled exploratory. The conclusion
says the results suggest this, not that it is proven, with a follow-up study in Future Work.

## Reasoning labels (Method 6)

A fourth label is added: **infers the opponent's type or strategy**, for reasoning about what kind of
player the opponent is or whether it responds to the model's moves. Pilot reasoning showed this often
enough that it would otherwise be lost in "neither". Refining a labelling scheme after reading pilot
data is normal; report that it was done.

## Rule from here on

Freeze this plan before analysing the main results. Any later change must be reported as exploratory.
