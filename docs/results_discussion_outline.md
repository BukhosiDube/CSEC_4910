# Results and Discussion: outline with checked numbers

Every number below was checked on 2026-12-09 against the files named in brackets. Use it to write from;
the wording is yours. Figures and tables are in `results/thesis/` (captions in its README).
"DS" = DeepSeek V4 Pro 0813, "Qwen" = Qwen3.8 Max (0902). PD = Prisoner's Dilemma.

---

## 4 Results: main study (PD, 560 games)

### 4.1 Data quality (one short paragraph) [tab_run_stats, tab_comprehension]
- 560 games, 0 aborted, 0 re-asks, 0 replies cut off at the token limit; every call served by Alibaba.
- Comprehension checks: 99%+ correct for both. The one weak spot: "the other player's payoff when you
  defect and they cooperate" (DS 2,553/2,573 right).
- Point: the models understood the game, so their behaviour is not confusion.

### 4.2 What the models did (Method 1) [main_api_by_round, main_api_before_after, tab_descriptives]
- Against structured opponents (AC, AD, TFT, GRIM and all 6 switch conditions) both models played the
  opponent's previous move in **96-100%** of rounds (lowest: DS AD_TFT 96.1%).
- AC, TFT, GRIM, TFT_GRIM, GRIM_TFT: full cooperation (cooperation rate 100%; Qwen TFT_GRIM 99.9%).
- They almost never defect first: **1 of 560 games** (Qwen, TFT_GRIM trial 7, round 50, reasoning that
  round 50 "could signal the game is ending").
- TFT_AD and GRIM_AD: cooperate until 25, defect from about round 27 (cooperation 54-55% overall = about
  100% before, about 8% after).
- **Clearest model difference, AD_TFT** [fig_ad_tft]: both offer C at round 27 (copying TFT's opening C),
  then fall out of phase. DS restores mutual cooperation in **18 of 20** games (cooperation 42% overall);
  Qwen in **0 of 20** (3%).
- Random opponents: copying drops to 46-80% (RND75 46-48%, RND 53-55%, RND90 63-65%, RND25 78-80%);
  both settle into defection, except RND90 where cooperation ends in 2 (DS) and 7 (Qwen) of 20 games.
- Visible switches: only TFT_AD, GRIM_AD, AD_TFT. In TFT_GRIM/GRIM_TFT a cooperating model never
  provokes either rule; in AD_GRIM the model's copied D at round 26 triggers the new GRIM at once.

### 4.3 Fitted models (Methods 2-3) [results/models/main_api_fits.md]
- Imitation: looks back K = 5 rounds (top of the tested range); last move weighs most (beta_1 1.7), rounds
  2-5 back still matter (beta 0.47-0.71).
- Regret (FTPL), both versions: fits as a coin flip (log-likelihood -0.693 per move). In this game,
  defecting always earned more in hindsight, so the model can never favour cooperation.
- Strict rules: GRIM fits better than TFT for both (error rate DS 8.6% vs 11.7%; Qwen 5.3% vs 11.8%).
- SFEM (each game follows one of 5 rules): shares DS TFT 37%, GRIM 54%, WSLS 9%; Qwen TFT 24%,
  GRIM 71%, WSLS 6%; AC and AD about 0.

### 4.4 Does the rule change at the switch? (Method 4) [fig_method4, tab_method4]
Plain version: the test asks whether, after round 25, the model reacts to the opponent's last move
differently from before. The placebo runs the same test on games with no switch.
- Switch games: a small change for both. Chance of cooperating after an opponent defection: 1% before,
  5% (DS) / 3% (Qwen) after; after an opponent cooperation 99% before and after (in the 3 visible
  conditions, Qwen 77% after).
- Placebo, frozen test: DS passes (no change without a switch); Qwen fails (a change appears with no
  switch).
- Supplementary, with memory of earlier rounds added: the baseline shift disappears for both, and the
  placebo fails for both, with a larger change than in the switch games.
- Reading: the "change" is not specific to the switch; it looks like drift over a long game or the
  memory a GRIM-like rule has, not a new rule.

### 4.5 Which explanation predicts unseen games? (Method 5) [fig_method5, tab_method5]
- SFEM is best in every split (held-out trials and held-out opponents; all, informative and post-switch
  rounds). Accuracy about 95-99%.
- Next: DS imitation > GRIM > TFT; Qwen GRIM > imitation > TFT (leave-one-trial-out, all rounds).
- Regret: coin flip everywhere.
- Supplementary, rounds where imitation and the best rule disagree: WSLS is second best (91-95%), and
  GRIM beats imitation.

### 4.6 Reasoning labels (Method 6) [tab_kappa, fig_classifier_confusion]
- GLM labelled 73,120 texts. Agreement with 75 blind hand labels: kappa 0.29 (CI 0.13-0.45), 56%
  agreement; threshold 0.6 not met. GLM chose "opponent type" far more often (50 vs 33 of 75).
- Labels not used as evidence; the failed check is itself a finding.

### 4.7 Evaluator (Method 7) [fig_evaluator, tab_evaluator]
- 64 of 68 folds produced a strategy (4 missing: say why, as in Methods).
- Unseen opponents (leave one condition out): GLM's strategies beat imitation, TFT, GRIM, WSLS and
  regret (DS: every subset; check Qwen's rows in tab_evaluator before saying the same), and are mostly tied with SFEM (DS moves-only: 2 tied, 1 better, 1 worse;
  Qwen: mostly tied, 2 worse).
- Fixed opponents -> switch games: moves-only GLM is as good as or better than SFEM; with reasoning it is
  clearly worse for both models (its reasoning-derived "opponent type" rules misfire after the switch).
- Held-out trials: reasoning helps Qwen (GLM better than SFEM on 2 of 4 subsets), not DS.

### 4.8 Exploratory: opponent modelling [fig_exploratory, results/exploratory/main_api_exploratory.md]
State first that this is exploratory and tested only on data that did not suggest it.
- Natural experiment (random opponents, first defection): when it happened to go unpunished, the model
  cooperated MORE afterwards, not less: +27 points (DS, CI +12 to +41), +29 (Qwen, +15 to +43). Opponent
  modelling predicts the opposite.
- After its own D and an opponent C: against random opponents it cooperates only 11% (DS) / 7% (Qwen)
  (sticky defection, WSLS-like); against structured opponents 77% (DS, TFT-like) / 49% (Qwen).

## 5 Results: supporting studies [fig_method5_stag_hunt, fig_method5_matching_pennies_v2, tables]
- Stag Hunt (240 games): same copying (92-100% vs structured). AD_TFT: stag-stag restored in **1 of 20**
  (DS) and **0 of 20** (Qwen), vs 18 of 20 for DS in the PD. Against RND both score below always playing
  the safe move (60): DS 53.4, Qwen 55.8. Best model: imitation or SFEM on all rounds; WSLS or
  recency regret on informative rounds (only about 220 moves).
- Matching Pennies (240 games): exploit ALT (+16 to +18) and AC (+17 to +18), but under-exploit RND75
  (+3.5 DS, +4.2 Qwen vs +10 for always matching). Imitation regression best in almost every split.
- Method 4 placebo: fails for both models in both games (drift again).

## Appendix: three-player PD (collusion) [fig_collusion_rounds, fig_collusion_defections, tab_collusion_*]
- 120 games, 0 aborted. All-cooperate rounds (of 50): AC/TFT/GRIM about 40-42, TRIO 36, TFT_AD 23, AD 0.
- DS + Qwen pairs never broke cooperation (21 of 21 games, all 50 rounds). Pairs with Kimi: 35-38.
- Unprovoked defections: Kimi 25 (mostly late), DS 6 (all round 1, "defect dominates"), Qwen 0.
- Retaliation 95-98% for all; once broken, cooperation rarely came back (2 of 9 broken TRIO games).
- Why Kimi defects first: open (`docs/analysis_changes.md` lists three candidate explanations).

---

## 6 Discussion: points to make (in this order)

1. **Answer.** The switch is best explained by a fixed reactive rule meeting a changed opponent: moves
   change because the opponent's moves change. Evidence: 96-100% copying, SFEM best on unseen games and
   opponents, the rule-change test's shift is not specific to the switch.
2. **Imitation vs fixed heuristic.** Against these opponents, copying the last move and Tit-for-Tat are
   nearly the same thing. The rule has memory (K = 5, GRIM fits better than TFT), so "a GRIM/TFT-like rule
   with memory" is the precise claim. Random opponents show where they part: copying drops to about 50%
   and the models fall into sticky defection.
3. **Why regret fails.** Not capability: both models are near-perfect on competition math and on our
   comprehension checks (`docs/model_benchmarks.md`). In the PD, regret always says defect; the models
   cooperate with cooperators. Note the limit: regret without an intercept is a strong version (a
   reader may call it a strawman); the recency version does no better.
4. **Model differences.** Forgiveness (AD_TFT 18 vs 0). Same general capability (Epoch index 156 each), so
   not a capability gap. Payoff-sensitive: DS rarely retries in Stag Hunt, where the safe move already
   pays 3.
5. **Stated vs used reasoning.** The classifier failed and the reasoning-based evaluator misfired after
   switches: the models' written reasoning (opponent types) is a worse guide to their next move than
   their past moves. Careful: this is what the evaluator found, not a proven gap between stated and
   real reasoning.
6. **Opponent modelling (exploratory).** The natural experiment points the other way (more cooperation
   after an unpunished defection), and the models never probe a cooperator.
7. **Collusion (appendix, brief).** The reactive pattern carries over to groups; cooperation breaks only
   when one player defects first; Kimi's reason is open.
8. **Limitations** (one paragraph each or a list; see the disclosure checklist at the end of
   `docs/analysis_changes.md`): two models, one provider, one prompt; only 3 of 6 switches visible;
   near-deterministic play; placebo results; classifier failure; 4 missing evaluator folds; analysis
   choices made after the pilot (disclosed, frozen before main analysis).
9. **Future work.** Opponents whose moves vary more (to separate imitation from TFT), LLM vs LLM in two
   players, a thinking on/off comparison on the same weights, more models for the group game.
