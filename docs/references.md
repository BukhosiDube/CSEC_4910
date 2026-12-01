# References used in the project

Every paper (and the one website) the project cites, uses or takes an idea from, grouped by role.
"Proposal" = cited in `docs/research_proposal.pdf`; "Design" = named in `docs/experimental_design.pdf`;
"Used" = a method or idea the code or the analysis plan relies on without the PDFs naming the source;
"Suggested" = not yet cited, proposed for the Discussion (Kimi, collusion appendix). BibTeX: `docs/references.bib`.

## Core LLM papers (the five the proposal cites)

| Ref | Paper | Role |
|---|---|---|
| Singh et al. 2025 | M. Singh, A. Radhakrishna, S. Gulwani. *Collaboration and Conflict between Humans and Language Models through the Lens of Game Theory.* arXiv:2509.04847. | Proposal [1]: showed LLMs change strategy when the opponent switches; the question this thesis asks "why" about. Also the 20-trial count (Design). |
| Park et al. 2025 | C. Park, X. Liu, A. Ozdaglar, K. Zhang. *Do LLM Agents Have Regret? A Case Study in Online Learning and Games.* ICLR 2025. arXiv:2403.16843. | Proposal [2]: hypothesis 2 (regret, FTPL); full raw history rather than summaries. |
| Jia et al. 2025 | J. Jia, Z. Yuan, J. Pan, P. E. McNamara, D. Chen. *LLM Strategic Reasoning: Agentic Study through Behavioral Game Theory.* NeurIPS 2025. arXiv:2502.20432. | Proposal [3]: hypothesis 3 (fixed heuristic); hand-coded reasoning rubric; model choice (DeepSeek-R1 reasoning depth, Design §0). |
| Fontana et al. 2025 | N. Fontana, F. Pierri, L. M. Aiello. *Nicer than Humans: How Do Large Language Models Behave in the Prisoner's Dilemma?* ICWSM 2025. arXiv:2406.13605. | Proposal [4]: harness, comprehension (meta-prompting) checks, SFEM on LLM play, keeping AC/AD rows. |
| Akata et al. 2025 | E. Akata, L. Schulz, J. Coda-Forno, S. J. Oh, M. Bethge, E. Schulz. *Playing Repeated Games with Large Language Models.* Nature Human Behaviour 9, 1380-1390. arXiv:2305.16867. | Proposal [5]: payoff values; stateless rounds with full history. |

## Game theory: the games and the scripted strategies

| Ref | Paper | Role |
|---|---|---|
| Rapoport & Chammah 1965 | A. Rapoport, A. M. Chammah. *Prisoner's Dilemma: A Study in Conflict and Cooperation.* University of Michigan Press. | Used: the iterated Prisoner's Dilemma. |
| Axelrod & Hamilton 1981; Axelrod 1984 | R. Axelrod, W. D. Hamilton. *The Evolution of Cooperation.* Science 211(4489), 1390-1396. R. Axelrod. *The Evolution of Cooperation.* Basic Books. | Design: payoffs 3/0/5/1 ("Axelrod values"); Tit-for-Tat. |
| Friedman 1971 | J. W. Friedman. *A Non-cooperative Equilibrium for Supergames.* Review of Economic Studies 38(1), 1-12. | Used: GRIM trigger. |
| Nowak & Sigmund 1993 | M. Nowak, K. Sigmund. *A strategy of win-stay, lose-shift that outperforms tit-for-tat in the Prisoner's Dilemma game.* Nature 364, 56-58. | Design (extension list) and used: WSLS as a strict rule in SFEM and Method 5. |
| Romero & Rosokha 2018 | J. Romero, Y. Rosokha. *Constructing strategies in the indefinitely repeated prisoner's dilemma game.* European Economic Review 104, 185-219. | Design: focal strategies (TFT, GRIM, AD) for the switch conditions; SFEM cross-check. |
| Dal Bó & Fréchette 2011 | P. Dal Bó, G. R. Fréchette. *The Evolution of Cooperation in Infinitely Repeated Games: Experimental Evidence.* American Economic Review 101(1), 411-429. | Used: the strategy frequency estimation method (SFEM) as used by Fontana et al. |
| Skyrms 2004 | B. Skyrms. *The Stag Hunt and the Evolution of Social Structure.* Cambridge University Press. | Used: Stag Hunt (supporting study). |
| von Neumann & Morgenstern 1944 | J. von Neumann, O. Morgenstern. *Theory of Games and Economic Behavior.* Princeton University Press. | Used: Matching Pennies as the zero-sum game (supporting study). |
| Hamburger 1973 | H. Hamburger. *N-person Prisoner's Dilemma.* Journal of Mathematical Sociology 3(1), 27-48. | Used: the three-player (N-person) Prisoner's Dilemma. |
| Schelling 1973 | T. C. Schelling. *Hockey Helmets, Concealed Weapons, and Daylight Saving: A Study of Binary Choices with Externalities.* Journal of Conflict Resolution 17(3), 381-428. | Used: payoffs that depend on how many others cooperate. |
| Dawes 1980 | R. M. Dawes. *Social Dilemmas.* Annual Review of Psychology 31, 169-193. | Used: the definition of a social dilemma that the group payoffs satisfy (test-enforced). |

## Learning and statistics

| Ref | Paper | Role |
|---|---|---|
| Hannan 1957 | J. Hannan. *Approximation to Bayes Risk in Repeated Play.* Contributions to the Theory of Games III, 97-139. | Used: origin of Follow the Perturbed Leader. |
| Kalai & Vempala 2005 | A. Kalai, S. Vempala. *Efficient algorithms for online decision problems.* Journal of Computer and System Sciences 71(3), 291-307. | Used: FTPL, the regret model (Method 3). |
| Cohen 1960 | J. Cohen. *A Coefficient of Agreement for Nominal Scales.* Educational and Psychological Measurement 20(1), 37-46. | Design and used: Cohen's kappa (Method 6 validation). |
| Landis & Koch 1977 | J. R. Landis, G. G. Koch. *The Measurement of Observer Agreement for Categorical Data.* Biometrics 33(1), 159-174. | Used: conventional kappa bands behind the 0.6 threshold. |
| Efron 1979 | B. Efron. *Bootstrap Methods: Another Look at the Jackknife.* Annals of Statistics 7(1), 1-26. | Used: game-level bootstrap confidence intervals. |
| Wilson 1927 | E. B. Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* JASA 22(158), 209-212. | Used: per-round Wilson intervals. |
| Dempster, Laird & Rubin 1977 | A. P. Dempster, N. M. Laird, D. B. Rubin. *Maximum Likelihood from Incomplete Data via the EM Algorithm.* JRSS B 39(1), 1-38. | Used: SFEM is fitted by EM. |

## Collusion (three-player appendix)

| Ref | Paper | Role |
|---|---|---|
| Calvano et al. 2020 | E. Calvano, G. Calzolari, V. Denicolò, S. Pastorello. *Artificial Intelligence, Algorithmic Pricing, and Collusion.* American Economic Review 110(10), 3267-3297. | Used: tacit collusion by learning algorithms (motivation). |
| Fish et al. 2024 | S. Fish, Y. A. Gonczarowski, R. I. Shorrer. *Algorithmic Collusion by Large Language Models.* arXiv:2404.00806. | Used: LLM pricing agents reach supracompetitive prices without being told to; prompt wording matters. |

## Benchmarks and model choice

| Ref | Source | Role |
|---|---|---|
| BenchLM | benchlm.ai composite scores (website, not a paper). | Design §0 and CLAUDE.md: model choice. **The two records disagree:** the design PDF gives Qwen3.8 Max 71.4 and GLM-5.3 65.1 (September 2026); CLAUDE.md records Qwen 69.7, GLM 67.9 and DeepSeek V4 Pro 0813 63.2 (estimated) on 2026-10-23. Cite one, with its access date. |
| Piatti et al. 2024 (GovSim) | G. Piatti, Z. Jin, M. Kleiman-Weiner, B. Schölkopf, M. Sachan, R. Mihalcea. *Cooperate or Collapse: Emergence of Sustainable Cooperation in a Society of LLM Agents.* NeurIPS 2024. arXiv:2404.16698. | Suggested: most LLM groups fail to sustain cooperation in a commons (best survival rate below 54%); failures traced to not reasoning about long-term group effects; one greedy newcomer can collapse cooperation. |
| Duan et al. 2024 (GTBench) | J. Duan et al. *GTBench: Uncovering the Strategic Reasoning Limitations of LLMs via Game-Theoretic Evaluations.* NeurIPS 2024. arXiv:2402.12348. | Suggested: strategic-reasoning benchmark (10 games, LLM vs LLM); Chain-of-Thought does not always help. |
| Huang et al. 2025 (GAMA-Bench) | J. Huang et al. *How Far Are We on the Decision-Making of LLMs? Evaluating LLMs' Gaming Ability in Multi-Agent Environments.* ICLR 2025 (proceedings title: *Competing Large Language Models in Multi-Agent Gaming Environments*). arXiv:2403.11807. | Suggested: multi-player game benchmark (most prior work is two-player). |
| Raman et al. 2024 (STEER) | N. Raman et al. *STEER: Assessing the Economic Rationality of Large Language Models.* ICML 2024. arXiv:2402.09552. | Suggested: economic-rationality benchmark (decision elements from economics); no scores for our models. |
| Raman et al. 2025 (STEER-ME) | N. Raman et al. *STEER-ME: Assessing the Microeconomic Reasoning of Large Language Models.* NeurIPS 2025. arXiv:2502.13119. | Suggested: 58 microeconomic reasoning elements; LLMs generalise poorly across formats; no scores for our models. |
| Leaderboards | Epoch AI, Vals AI, Artificial Analysis, BenchList, BenchLM model pages (websites). | Capability scores for the three subjects, collected in `docs/model_benchmarks.md`. |

No published game-theory or cooperation benchmark includes Kimi K3.1 Pro (searched 2026-12-01: only Moonshot's own coding and agent benchmarks), so the appendix cannot lean on one.
