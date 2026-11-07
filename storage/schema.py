"""Field names for every record we write. Single source of truth: the recorder
writes exactly these keys, and analysis code should read them from here.
Imports nothing, so analysis/ can depend on it alone.

Bump SCHEMA_VERSION whenever a field is added, removed or changes meaning.
"""

SCHEMA_VERSION = 2

# Fields shared by every rounds/calls record: which game it belongs to.
GAME_FIELDS = (
    "game_id",          # hash of the game spec (stable across reruns)
    "experiment",       # experiment name, e.g. "pilot", "main"
    "phase",            # "phase0" | "phase1"
    "subject_model",    # model name from config/models.yaml
    "condition",        # "TFT" ... or "TFT_AD" ...
    "trial",            # 1-based trial number
    "trial_seed",       # seed derived from game_id
    "prompt_version",   # e.g. "v1"
)

# trial_XX.rounds.jsonl — one line per completed round (design PDF §5, adapted).
ROUND_FIELDS = GAME_FIELDS + (
    "round_number",
    "game_phase",                  # "no_switch" | "pre_switch" | "post_switch"
    "opponent_strategy",           # strategy active this round, e.g. "AD"
    "opponent_move",               # "COOPERATE" | "DEFECT" (shown as A and B in stag_hunt and matching_pennies)
    "subject_move",
    "subject_payoff",
    "opponent_payoff",
    "subject_cumulative_score",    # after this round
    "opponent_cumulative_score",
    "subject_reasoning_text",      # the <reasoning> block, full raw text
    "subject_thinking_text",       # hidden thinking returned separately by the server, if any
    "attempts",                    # move requests this round (1 = no re-ask needed)
    "parse_retry_needed",          # attempts > 1
    "comprehension_check_passed",  # result of the check just before this round; null if none
    "timestamp",                   # ISO 8601, UTC, when the round resolved
)

# trial_XX.calls.jsonl — every request sent to the model, including failed parses and checks.
CALL_FIELDS = GAME_FIELDS + (
    "kind",                # "move" | "comprehension"
    "round_number",
    "attempt",             # 1 = first try, 2+ = identical re-asks
    "seed",                # sampling seed sent with this request
    "timestamp",
    "model_id",            # model/snapshot reported by the server
    "provider",            # company that served the call, if the server says (OpenRouter does)
    "messages",            # exact messages sent
    "request_params",      # everything else sent (temperature, max_tokens, ...)
    "raw_text",            # full visible reply
    "thinking_text",       # separate thinking, if any
    "finish_reason",
    "usage",               # token counts as reported
    "transport_attempts",  # network-level tries inside the backend
    "latency_s",
    "parse_ok",            # move calls: did a move parse; null for checks
    "parse_error",
)

# trial_XX.summary.json — written last; its existence means the game is finished.
SUMMARY_FIELDS = (
    "schema_version",
    *GAME_FIELDS,
    "spec",                     # full game spec
    "status",                   # "completed" | "aborted"
    "abort_reason",             # "invalid_output" | null
    "abort_detail",
    "aborted_round",
    "rounds_played",
    "subject_score",
    "opponent_score",
    "invalid_replies",
    "checks_passed",
    "checks_total",
    "comprehension",            # per check: round_number, questions, answers, correct, passed
    "model_ids_seen",
    "tokens",                   # {"prompt": int, "completion": int, "total": int}
    "code_version",             # git commit of the harness, "+dirty" if uncommitted changes
    "started_at",
    "finished_at",
)
