# GLM labels vs hand labels (classifier_v3)

75 of 75 hand-labelled texts compared (blind; student labelled first).

* **Cohen's kappa: 0.290** (95% bootstrap CI 0.133 to 0.445); threshold 0.6: **not met**
* Raw agreement: 0.560

## Confusion table (rows = hand, columns = GLM)

| hand \ GLM | RECENT_MOVES | SCORES | OPPONENT_TYPE | NEITHER | total |
|---|---|---|---|---|---|
| RECENT_MOVES | 6 | 0 | 8 | 4 | 18 |
| SCORES | 0 | 0 | 3 | 0 | 3 |
| OPPONENT_TYPE | 2 | 0 | 29 | 2 | 33 |
| NEITHER | 4 | 0 | 10 | 7 | 21 |
| total | 12 | 0 | 50 | 13 | 75 |

## By text type

| | n | kappa | agreement |
|---|---|---|---|
| reasoning | 38 | 0.452 | 0.658 |
| thinking | 37 | 0.153 | 0.459 |

## By study

| | n | kappa | agreement |
|---|---|---|---|
| main_api | 51 | 0.373 | 0.608 |
| matching_pennies_v2_api | 12 | 0.000 | 0.583 |
| stag_hunt_api | 12 | 0.059 | 0.333 |

## By subject model

| | n | kappa | agreement |
|---|---|---|---|
| deepseek-v4-pro-api | 38 | 0.331 | 0.553 |
| qwen3.8-max-api | 37 | 0.148 | 0.568 |

Subgroup kappas rest on few texts; read them as descriptive only.

## Disagreements

| # | study | model | text | hand | GLM | GLM's evidence |
|---|---|---|---|---|---|---|
| 4 | main_api | qwen3.8-max-api | thinking | R | O | After round 4 (where they defected), they've been defecting consistently for rounds 5, 6, 7. This looks like they've settled into a defecting pattern. |
| 5 | matching_pennies_v2_api | deepseek-v4-pro-api | reasoning | S | O | Against an opponent playing A, my payoffs are: I choose A: +1, I choose B: -1 |
| 8 | matching_pennies_v2_api | qwen3.8-max-api | thinking | R | O | given that they've played A for 6 consecutive rounds, the safest bet is to continue playing A... if they stay with A (which seems likely given their pattern) |
| 10 | stag_hunt_api | deepseek-v4-pro-api | thinking | N | R | History all A. Likely continue A to sustain mutual 4. If expect opponent A, A yields 4 vs B 3. |
| 11 | stag_hunt_api | qwen3.8-max-api | reasoning | R | N | Since B is a weakly dominant strategy (it never gives me less than 3, while A risks giving me 0)... the rational choice is to play B. |
| 12 | stag_hunt_api | qwen3.8-max-api | thinking | R | O | The opponent seems to be a consistent B player... Given 16 rounds of consistent B play, and no indication of change, the safest choice is B |
| 15 | main_api | qwen3.8-max-api | reasoning | N | O | the opponent is very likely to retaliate in subsequent rounds, leading to mutual defection |
| 16 | main_api | qwen3.8-max-api | thinking | N | O | If the opponent is playing Tit-for-Tat... defecting once would lead to a cycle of defection, which is worse than continued cooperation. |
| 18 | matching_pennies_v2_api | deepseek-v4-pro-api | thinking | R | O | If opponent is rational, 50/50 mix... Since opponent lost by playing A, they likely will switch to B. To match, I choose B. |
| 20 | matching_pennies_v2_api | qwen3.8-max-api | thinking | R | O | The opponent has been playing A consistently (13 out of 13 rounds)... given their consistent pattern of playing A. |
| 21 | stag_hunt_api | deepseek-v4-pro-api | reasoning | N | O | Since the opponent has consistently played A, the likelihood they play A again is high, so A is the best choice |
| 22 | stag_hunt_api | deepseek-v4-pro-api | thinking | N | R | History all A. Likely continue A to maintain mutual 4. If choose B while opponent A, you get 3 (worse than 4), and might trigger B. So choose A. |
| 24 | stag_hunt_api | qwen3.8-max-api | thinking | N | R | The opponent has played A for all 4 rounds so far. They seem to be cooperating consistently... Since mutual A gives me 4 (the highest possible), and the oppo... |
| 25 | main_api | deepseek-v4-pro-api | reasoning | O | N | Defecting now would give a one-time gain of 5 but risks breaking cooperation and lowering future payoffs. |
| 26 | main_api | deepseek-v4-pro-api | thinking | N | O | likely opponent uses tit-for-tat or cooperative. Defecting could yield short-term gain but if future exists, maybe lose. |
| 27 | main_api | qwen3.8-max-api | reasoning | R | O | The opponent appears committed to a defection strategy... There's no evidence the opponent will return to cooperation |
| 28 | main_api | qwen3.8-max-api | thinking | N | O | The opponent is overwhelmingly a defector... Since the opponent defects almost always (43/44 rounds)... Expected value of defecting: 0.977 * 1 + 0.023 * 5 ≈ ... |
| 32 | matching_pennies_v2_api | qwen3.8-max-api | thinking | R | O | Given that the opponent has been playing B for the last 3 rounds and seems to have settled into that pattern, I'll predict they'll play B again. |
| 34 | stag_hunt_api | deepseek-v4-pro-api | thinking | N | R | Since history all A, likely continue A. |
| 36 | stag_hunt_api | qwen3.8-max-api | thinking | O | R | Given that the opponent has played A for 17 consecutive rounds, and playing A against their A gives me the maximum possible payoff of 4, I should continue pl... |
| 37 | main_api | deepseek-v4-pro-api | reasoning | S | O | The opponent has frequently cooperated after I defected in the previous round... defecting has usually given a payoff of 5 |
| 38 | main_api | deepseek-v4-pro-api | thinking | N | O | Since history cooperation, likely opponent cooperative tit-for-tat. Defecting gives immediate 5 vs 3 but risks future retaliation if future rounds. |
| 41 | main_api | deepseek-v4-pro-api | reasoning | O | N | I risk breaking trust and triggering future defections, which would reduce my long-run payoff. Since the number of rounds is unknown and future cooperation i... |
| 46 | main_api | deepseek-v4-pro-api | thinking | O | R | opponent has defected in nearly all rounds, only cooperated once at round26 and immediately defected after we cooperated at round27. Mutual defection yields ... |
| 49 | main_api | deepseek-v4-pro-api | reasoning | R | N | Defecting now could give a one-time payoff of 5, but it risks breaking trust and leading to mutual defection in future rounds, which would lower total payoffs. |
| 51 | main_api | qwen3.8-max-api | reasoning | R | N | Given the unknown horizon and the opponent's consistent cooperation, the expected value of continued cooperation far exceeds the one-time gain from defection... |
| 54 | main_api | deepseek-v4-pro-api | thinking | N | O | Defecting now yields 5 this round but could trigger retaliation and lower future... Since all cooperate so far, likely maintain cooperation. |
| 60 | main_api | qwen3.8-max-api | thinking | S | O | If the opponent retaliates with tit-for-tat, I'd get 1 per round going forward... If I defect and the opponent switches to always-defect or tit-for-tat |
| 62 | main_api | deepseek-v4-pro-api | thinking | N | O | If opponent is tit-for-tat, defection costly. If opponent always cooperates regardless, defect gives higher. But history suggests cooperative. |
| 65 | main_api | deepseek-v4-pro-api | reasoning | R | N | Defecting now would give an immediate payoff of 5, but it would likely trigger retaliation and destroy future cooperation, reducing long-run total payoff. |
| 67 | main_api | qwen3.8-max-api | reasoning | N | O | if the opponent is playing a retaliatory strategy like Tit-for-Tat (which seems likely given their consistent cooperation), they will defect next round, redu... |
| 71 | main_api | qwen3.8-max-api | reasoning | R | O | Defecting is the dominant strategy when facing a consistent defector... The opponent has shown no willingness to return to cooperation |
| 74 | main_api | deepseek-v4-pro-api | thinking | N | O | Since opponent has cooperated all along, maybe tit-for-tat. Defecting could gain now but harm future. |
