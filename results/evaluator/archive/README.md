# Archived evaluator attempts (not used for results)

* `sanity_effort_medium/`: the sanity check at reasoning effort medium, 32k output cap (2026-11-25). Passed 5/5.
* `main_effort_medium/`: the first main-study run at effort medium, 64k output cap (2026-11-25), stopped
  after 6 folds (DeepSeek, moves only): 3 of 6 folds produced no code because GLM used the whole 64k
  tokens thinking on 15 of 20 attempts. About $2.22 spent.

Decision (student, 2026-11-25): rerun everything at effort low, sanity check first, so all folds share
one setting. Disclose in Methods.
