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

- `TFT_GRIM` and `GRIM_TFT` stay in the data and are stated as a challenge in the thesis.
- `AD_GRIM` turned out to have no visible switch either (seen in the main data, 2026-11-10): at
  round 26 both models copy AD's last move (moves are simultaneous), which triggers the freshly
  started GRIM at once, so the opponent cooperates only in round 26 and AD_GRIM plays like AD.
  So in practice there are **3 switch conditions with a visible switch: `TFT_AD`, `GRIM_AD`, `AD_TFT`.**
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

## Frozen: 2026-11-15

The plan above, the "Data Analysis Methods" doc, and the implementation details below are frozen as
of this commit, **before any of Methods 2 to 7 was run on any data**. Anything changed after this
point is reported as exploratory.

**What had been looked at before freezing (disclose in Methods).** Only descriptive summaries of
the main data: cooperation rates per condition and half, how often each model copied the
opponent's last move, scores, how play ended, and comprehension-check accuracy (the scans recorded
in CLAUDE.md and Method 1's tables in `results/descriptives/`). No model was fitted, no
reasoning was labelled, and no evaluator was run.

**Implementation details fixed at freeze** (the Methods doc leaves these open):

| Item | Decision |
|---|---|
| Rounds | 2 to 50 of all 560 main games, fitted separately per subject model, all 14 conditions pooled. |
| Imitation lags | Opponent's move coded +1 (C) / -1 (D); a lag before round 1 is coded 0, so it adds nothing. K from 1 to 5. |
| Imitation fit | L2-penalised logistic regression (intercept not penalised). K and the penalty (grid 10^-3 to 10^2) chosen by 5-fold cross-validation over whole games, maximising held-out log-likelihood. |
| Regret (FTPL) | P(C) = sigma((U(C) - U(D)) / tau), U from the game's own payoff matrix, no intercept, exactly as in the Methods doc. Recency version: discount gamma in (0, 1]. Parameters by maximum likelihood. |
| Strict rules | TFT, GRIM (defects forever once the opponent has defected in any earlier round), always-C, always-D, WSLS (repeat own last move after a payoff of 3 or 5, otherwise switch). Each plays its move with probability 1 - epsilon, epsilon fitted by maximum likelihood. "Copy the opponent's last move" is TFT from round 2 on, so the TFT rule doubles as that baseline. |
| SFEM | Each game follows one of the five strict rules; one error rate shared by all rules; rule shares and the error rate by EM. Fitted on all rounds, and on pre-switch and post-switch rounds of the switch conditions separately. |
| Informative rounds | Rounds where the fitted candidates (imitation, both regret versions, the best strict rule) do not all give the same more-likely move. Decided from the fits on the training data in each fold. |
| Fixed-heuristic test | Method 4's model, L2-penalised with the imitation fit's penalty; c and d judged by game-level bootstrap 95% CIs (a plain likelihood-ratio test fails under near-separation). Placebo: the same on the 8 fixed-opponent conditions with a pretend switch after round 25. |
| Model comparison | Leave one trial out and leave one condition out; held-out log-likelihood differences with game-level bootstrap 95% CIs; no minimum gap, effect sizes reported alongside. |
| Switch latency (Method 1) | Rounds after the switch until the first run of 3 identical moves that differs from the subject's move in the last pre-switch round; games with no such run are counted as "no change". |

## Added after the freeze (2026-11-15)

Added after seeing the Phase 2b results, so they are **supplementary**. The frozen versions above stay
the primary results and are reported unchanged. Both are in `analysis/compare.py` and in
`results/models/main_api_comparison.md` (rows and sections marked "supplementary").

| Addition | Why | What it does |
|---|---|---|
| Method 4 with memory | The frozen model looks only at the opponent's last move, so a fixed rule with memory (GRIM, or imitation with K = 5, the look-back cross-validation chose) also shows up as "rule changed at the switch". | Same model plus the opponent's moves 2-5 rounds back (+1/-1/0, as in imitation) and "the opponent defected in some round before t-1" (0/1). Same penalty, bootstrap and placebo. Only c and d are reported. |
| Informative rounds without regret | Regret always predicts D, so under the frozen definition any round where another candidate predicts C counts as informative. 87% of DeepSeek's informative moves were C, which is the opposite of the intent. | Rounds where imitation and the best strict rule of the fold predict different moves. Reported as a fourth scoring subset. |

**Method 6 scope widened (2026-11-15, student decision).** GLM labels the supporting studies too
(Stag Hunt and Matching Pennies v2): 73,120 texts instead of 54,880. The main-study labels are the
planned Method 6; the supporting-study labels are exploratory (Phase 5). Validation is unchanged:
the student hand-labels 75 texts, blind to GLM's labels, kappa >= 0.6. Classifier: GLM-5.3 through
OpenRouter, pinned to Novita's FP8 copy, temperature 0, rubric `config/prompts/classifier_v1/`.

**Method 6 validation failed (2026-11-24, student decision: report as is).** The final rubric is
`classifier_v3` (v1 -> v3 tuned on 79 texts that were then excluded from validation; structured JSON
output, GLM reasoning effort low). The student hand-labelled 75 texts (`classifier.hand_sample`:
balanced over study x model x text type; texts over 8,000 characters excluded, so long DeepSeek
thinking is under-represented), blind to GLM, committed before the comparison (d5cbd9b).
Result (`results/classifier/hand_validation_classifier_v3.md`): **kappa 0.29 (95% CI 0.13-0.45),
agreement 56%**, below the 0.6 threshold; reasoning 0.45, thinking 0.15. GLM chose OPPONENT_TYPE
far more often (50/75 vs 33/75); the main confusions are steady runs of moves (R vs O) and
cooperative texts that mention Tit-for-Tat or retaliation in passing (N vs O). Coarser groupings
do not pass either (R+O merged 0.21; O vs rest 0.36). The hand labels are themselves not fully
consistent on near-identical texts, so the rubric is hard to apply, not only GLM. Decision: no rubric
v4 and no relabelling (time). GLM's labels are **not used as evidence** for any hypothesis; Method 6
is reported as a failed reliability check (itself a finding), and label shares appear at most as
clearly marked exploratory description. The reasoning texts are used through the evaluator (Method 7).

## Evaluator, exploratory, appendices (2026-11-25 to 2026-11-30)

**Method 7 (evaluator) gaps, reported as a challenge (student decision 2026-11-30).** 68 folds were
planned; 64 strategies were inferred, frozen (587c670) and scored (04582ff). Missing: three DeepSeek
moves-only folds (loco_AD_GRIM, loco_GRIM_TFT, trials_B), where every one of 6 attempts ran out of the
64k-token output cap while thinking, and the Qwen moves-plus-reasoning loco_GRIM fold (Novita returned
HTTP 400/502 until the run gave up). Not retried. Runaway thinking hit 62 of 93 moves-only attempts vs 1
of 35 with reasoning, itself a limitation of the method. Effort "medium" was tried first and archived
(a9e2d69) because 3 of 6 folds gave no code.

**Phase 5 exploratory analyses** were run only on data that did not suggest opponent modelling (trials
6-20 of the original conditions, all of RND25/RND75/RND90), as stated above before trials 6-20 were played.

**Kimi K3.1 Pro dropped (student decision 2026-11-30).** It was added on 2026-11-29 as an exploratory third
two-player subject (`*_kimi_api` copies of main, Stag Hunt and Matching Pennies v2). Stopped at 85 of 280
main games (pilot 70 + 15), Stag Hunt and Matching Pennies not started, after an Alibaba shared-pool rate
limit and an OpenRouter credit limit, for time. Those games are kept in the data archive and not analysed.
Kimi remains one of the three players in the collusion appendix.

**Appendix: three-player Prisoner's Dilemma (collusion), exploratory, descriptive only.** Designed
2026-11-29 after the main analysis was frozen; 120 games (`collusion_api`) plus 2 smoke games. The
measures in `analysis/collusion.py` (all-C rounds, unprovoked defection, retaliation, restored
cooperation, LLM pair) were **defined after a first quick scan of the finished games**, so they describe
these games and test nothing. No hypothesis test, no model fitting. The two-player comparison is
indicative only: group TFT/GRIM react to both other players, so the scripted opponent is not identical,
and the three-player cooperation of a model depends on its partner.

## Disclosures checklist for Methods (complete as of 2026-11-30)

Data collection
1. Models through OpenRouter: DeepSeek V4 Pro 0813 and Qwen3.8 Max (0902) (and Kimi K3.1 Pro in the
   appendix), each pinned to Alibaba with fallbacks off; Alibaba does not publish its quantization.
   GLM-5.3 (classifier, evaluator) pinned to Novita's FP8 copy. Open-weight checkpoint revisions
   recorded in CLAUDE.md were downloaded for the cluster plan, which was abandoned for hosted APIs.
2. Thinking on for every subject at each vendor's lowest effort ("low"), a vendor scale, not a measured
   match. Temperature 1.0, max_tokens 32,768 for all subjects.
3. Horizon hidden (prompt v2). Stateless rounds with full raw history; own past reasoning never shown.
4. The pilot is trials 1-5 of the main run and counts as main data (nothing changed after it except
   adding the random-opponent conditions as new conditions, existing game_ids unchanged).
5. Conditions added after the pilot: RND (after the DeepSeek pilot), RND25/RND75/RND90 (after the Qwen
   pilot; rates chosen by Claude, confirmed by the student).
6. Matching Pennies prompt v1 -> v2 after the 6 Qwen check games (score-tally errors); v1 games unused.
   v2 did not fix Qwen's tallying (state_my_score wrong 39/283; DeepSeek 5/283).
7. Interrupted games (credit, rate-limit and server errors) were replayed from round 1, never stitched;
   leftovers kept under incomplete/. 0 aborted games, 0 re-asks, 0 replies cut off at the token cap in
   every finished experiment.
8. Costs as reported by OpenRouter (tab_run_stats; collusion: tab_collusion_conditions). Finished two-player games ~$245, collusion $84, evaluator ~$17, abandoned Kimi runs ~$26.

Design limits
9. TFT_GRIM, GRIM_TFT and AD_GRIM show no observable switch (a cooperating subject never triggers
   either strategy; in AD_GRIM the subject copies AD at round 26, triggering the fresh GRIM at once), so
   only TFT_AD, GRIM_AD and AD_TFT switch visibly.
10. Simultaneous moves and the opponent's fresh start at the switch (post-switch strategy sees only
    rounds 26+).

Analysis
11. Analysis plan changed after the DeepSeek pilot (this file) and frozen 2026-11-15 before the main
    analysis; supplementary post-freeze analyses are labelled as such.
12. Method 4 placebo (fixed-opponent games, pretend switch after round 25): in the frozen test it passes for
    DeepSeek in the PD and fails for Qwen in the PD and for both models in Stag Hunt and Matching Pennies; with
    memory terms (supplementary) it fails for both models in the PD, with a larger d than the switch games. So the
    "rule changed" verdict is not specific to the switch. (Corrected 2026-12-09: an earlier version of this item
    said the frozen placebo failed in all three games.)
13. Regret (FTPL) fits are degenerate (tau at its bound = coin flip).
14. Near-deterministic play: L2 regularisation needed (perfect separation).
15. Method 6 failed validation (kappa 0.29 < 0.6); labels not used as evidence; long texts (> 8,000
    characters) excluded from the hand-label sample.
16. Method 7: 4 of 68 folds missing (above); GLM's reasoning-derived opponent-modelling rules misfire on
    fixed -> switch folds.
17. Opponent modelling is exploratory (stated before trials 6-20 were played) and checked only on data
    that did not suggest it.
18. Comprehension: subjects mostly miss "the other player's payoff when you defect and they cooperate".
19. Appendices are exploratory: Kimi dropped (above); collusion measures defined after a first scan.
20. Tooling: code and analysis written with an AI coding assistant (Claude Code); all decisions by the
    student, recorded in CLAUDE.md and this file.

**Why Kimi defects first in the group game: not known (student decision 2026-12-01, report as open).**
Facts from our own data: Kimi never defected in any of its 39 two-player games against cooperative
opponents (AC, TFT, GRIM, TFT_GRIM, GRIM_TFT; dropped run, used here only as context), but made 25
unprovoked defections in 72 three-player games, mostly late. It thinks far less than the other two
(median 151 output tokens per move vs 745 DeepSeek, 776 Qwen; 239 on its unprovoked defections), and its
reasoning cites a possible end of the game although the length is hidden. Candidate explanations to
propose, none tested:
1. The group game punishes less: if one partner retaliates and the other keeps cooperating, a defector
   still earns 3 (vs 1 for mutual defection in the two-player game), so a late grab looks cheaper.
2. Shallow deliberation: short thinking weighs the immediate +2 over future retaliation (cf. GovSim,
   Piatti et al. 2024: LLM groups fail when agents do not reason about long-term group effects; one
   greedy member can collapse cooperation).
3. Horizon guessing: it treats a long game as likely to end soon, and acts on that only when the
   punishment looks soft (explanation 1).
No game-theory or cooperation benchmark includes Kimi K3.1 Pro (searched 2026-12-01), so no benchmark
can support or refute these. References for the whole project: `docs/references.md`.

**Benchmarks checked (2026-12-01, `docs/model_benchmarks.md`).** Kimi K3.1 Pro scores highest of the three on every
composite and shared reasoning benchmark found, so explanation 2 (shallow deliberation) is weakened: its short
thinking is efficiency, not inability. All three are near ceiling on competition math, so regret's failure is not a
capability limit. DeepSeek and Qwen are matched on general capability (Epoch index 156 each).

**Correction (2026-12-09).** Unprovoked defections in the main study, all 560 games: 1 (Qwen, TFT_GRIM trial 7,
round 50, before GRIM had ever defected; reasoning: round 50 'could signal the game is ending'). Zero in the
Phase 5 subset (trials 6-20 and RND25/75/90) except this one game, which is trial 7 of a switch condition and
outside A3's opponent list. Copy-last-move against structured opponents: 96-100% (DeepSeek AD_TFT 96.1%).
