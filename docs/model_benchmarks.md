# Published benchmark scores for the three subject models

Collected 2026-12-01 from public leaderboards, to support or refute explanations in the Discussion. No
benchmark measures cooperation in repeated games for these models, so these are **capability** scores:
they say what a model *can* do (compute payoffs, reason in steps), not what it *chooses* to do in a game.
Use them as context, never as evidence of a mechanism. Only benchmarks with a score for at least two of
the three models are tabulated; the full extraction (every benchmark, every page) is in the session notes.

Snapshots: DeepSeek V4 Pro **0813**, Qwen3.8 Max **0902**, Kimi K3.1 Pro (no finer snapshot label exists).
Source codes: **E** = Epoch AI model page, **V** = Vals AI model page, **AA** = Artificial Analysis,
**BL** = BenchList, **BLM** = BenchLM. **SR** = self-reported by the vendor. Scores from different
harnesses are not directly comparable even when the benchmark name matches.

## Comparable scores

| Area | Benchmark | DeepSeek V4 Pro 0813 | Qwen3.8 Max 0902 | Kimi K3.1 Pro |
|---|---|---|---|---|
| Composite | Epoch Capabilities Index | 156 (E) | 156 (E) | not found |
| Composite | Artificial Analysis Intelligence Index | not found | not found on fetched pages | 55 at launch (AA article); 46 later (BL, AA API) |
| Composite | AIIQ composite IQ | not found | 125 (BL) | 131 (BL) |
| Composite | BenchLM overall | no page | 65.4 (BLM; snapshot not labelled 0902) | 69.8 (BLM) |
| Math | FrontierMath Tiers 1-3 | 65% (E) | 66% (E) | not found |
| Math | FrontierMath Tier 4 | 27% (E) | 34% (E) | not found |
| Math | OTIS Mock AIME 2024-25 | 99% (E) | 100% (E) | not found |
| Science reasoning | GPQA Diamond | 92% (E); 92.4% (V) | 92% (E) | 94.2% (SR) |
| Science reasoning | Humanity's Last Exam, no tools | not found | 43.9% (SR) | 51.1% (SR); 52.5% (AA) |
| Science coding | SciCode | not found | 52% (E) | 60.8% (AA) |
| Strategy puzzles | Chess Puzzles | 46% (E) | 37% (E) | not found |
| Coding | MirrorCode | 33% (E) | 48% (E) | not found |
| Coding | DeepSWE 1.1 | not found | 69.3% (SR) | 75.5% (SR) |
| Coding | Terminal-Bench 4.0 | 14.1% (V) | 38.9% (SR) | 65.7% (SR); 67.2% (AA) |
| Agentic work | AA-Briefcase (Elo) | not found | 1,608 (BL, AA) | 1,678 (BL) |
| Domain | HealthBench Professional | not found | 39.6% (SR) | 57.2% (BL; source link unclear) |

Economics and finance: only single-model scores exist, so no comparison is possible. DeepSeek has
independent Vals scores (Vals Finance Index 52.9%, rank 38 of 46; TaxEval v2 73.1%; Finance Agent
57.1%); Kimi has Moonshot's own (Financial Modeling 57.6%, Financial Research 70.4%). Economic-rationality
benchmarks exist (STEER, Raman et al. 2024; STEER-ME, 2025) but none reports these three models.

## What the scores support or refute

1. **All three can do the arithmetic the hypotheses need.** Near-ceiling AIME-level math (99-100%) and
   GPQA (92-94%) match our comprehension checks (above 99% correct). So when the regret model fails
   (Method 3 fits as a coin flip), it is not because the models cannot add up past payoffs: they choose not
   to play the regret-minimising move. This supports reading regret's failure as a fact about play, not
   capability.
2. **Kimi's group defections are not explained by weaker reasoning.** Kimi scores highest of the three
   wherever all are listed (composites, HLE, SciCode, GPQA). Its short thinking in our games (about 150
   tokens vs 750) is therefore efficiency, not inability. This weakens candidate explanation 2 ("shallow
   deliberation") in `docs/analysis_changes.md` and leaves explanations 1 (the group game punishes less)
   and 3 (horizon guessing) open.
3. **One weak, speculative link:** Kimi's strongest results are on agentic, outcome-driven tasks
   (Terminal-Bench, BrowseComp 92.1% SR, GDPval-AA). Training aimed at completing goals may favour taking a
   sure gain; nothing here tests that.
4. **DeepSeek vs Qwen are matched on general capability** (Epoch index 156 each; FrontierMath within 1-7
   points), so the AD_TFT difference (DeepSeek restores cooperation in 18 of 20 games, Qwen in 0) is not a
   general-capability gap. DeepSeek is ahead on Chess Puzzles (46% vs 37%), the closest thing here to
   strategic look-ahead, but one puzzle benchmark is too thin to carry an argument.

Caveats for the thesis: many scores are vendor-reported; sites disagree (Kimi's AA index 55 vs 46;
different Terminal-Bench harnesses); three models cannot establish a relation between capability and
cooperation.

## Pages read (2026-12-01)

- Epoch AI: https://epoch.ai/models/deepseek-v4-pro-0813 and https://epoch.ai/models/qwen3-8-max-0902
- Vals AI: https://www.vals.ai/models/deepseek_deepseek-v4-pro-0813
- Artificial Analysis: https://artificialanalysis.ai/articles/kimi-k3-1-pro-launch-benchmarks
- BenchList: https://benchmarklist.com/models/moonshotai-kimi-k3.1-pro/ and https://benchmarklist.com/models/qwen-qwen3.8-max-0902/
- BenchLM: https://benchlm.ai/md/models/kimi-k3-1-pro.md and https://benchlm.ai/md/models/qwen3-8-max.md
- STEER: https://arxiv.org/abs/2402.09552 ; STEER-ME: https://arxiv.org/abs/2502.13119
