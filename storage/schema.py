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


# --- three-player games (collusion experiment: game.group, harness.group_runner) -----------------
# Separate records: a three-player game has no single subject/opponent. Lists are by seat
# (seat 0 = Player 1 in the prompts).

GROUP_SCHEMA_VERSION = 1

GROUP_GAME_FIELDS = (
    "game_id", "experiment", "condition",   # condition: "TRIO" or the scripted seat's strategy, e.g. "TFT_AD"
    "trial", "trial_seed", "prompt_version",
    "players",                              # by seat: model key, or "scripted:<condition>"
)

GROUP_ROUND_FIELDS = GROUP_GAME_FIELDS + (
    "round_number",
    "game_phase",           # "no_switch" | "pre_switch" | "post_switch"
    "strategies",           # by seat: scripted strategy active this round, null for LLM seats
    "moves",                # by seat: "COOPERATE" | "DEFECT"
    "payoffs",
    "cumulative_scores",    # after this round
    "reasoning_texts",      # by seat: the <reasoning> block (null for scripted seats)
    "thinking_texts",       # by seat: hidden thinking returned by the server
    "attempts",             # by seat: move requests this round (0 for scripted seats)
    "checks_passed",        # by seat: result of the check just before this round; null if none
    "timestamp",
)

GROUP_CALL_FIELDS = GROUP_GAME_FIELDS + (
    "seat", "model",        # which player made this request
    "kind", "round_number", "attempt", "seed", "timestamp", "model_id", "provider", "messages",
    "request_params", "raw_text", "thinking_text", "finish_reason", "usage", "transport_attempts",
    "latency_s", "parse_ok", "parse_error",
)

GROUP_SUMMARY_FIELDS = (
    "schema_version", *GROUP_GAME_FIELDS, "spec", "status", "abort_reason", "abort_detail",
    "aborted_round", "aborted_seat", "rounds_played",
    "scores", "invalid_replies", "checks_passed", "checks_total",   # by seat
    "comprehension",        # per check: seat, round_number, questions, answers, correct, passed
    "model_ids_seen", "tokens",                                     # tokens by seat
    "code_version", "started_at", "finished_at",
)
