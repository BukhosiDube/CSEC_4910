"""Human-readable game log (trial_XX.transcript.txt). For skimming and for the
evaluator model; the .jsonl files remain the data of record."""

from __future__ import annotations

from typing import Any


def render_transcript(header: dict[str, Any], rounds: list[dict], checks: dict[int, dict],
                      summary: dict[str, Any]) -> str:
    h = header
    out = [
        f"Game {h['game_id']} | {h['experiment']} | {h['phase']} | {h['subject_model']} | "
        f"{h['condition']} | trial {h['trial']:02d} | prompt {h['prompt_version']}",
        "",
    ]

    def add_check(t: int) -> None:
        c = checks.get(t)
        if not c:
            return
        n_ok = sum(c["correct"])
        out.append(f"  [check before round {t}] {'PASSED' if c['passed'] else 'FAILED'} {n_ok}/{len(c['correct'])}")
        for q, a, ok in zip(c["questions"], c["answers"], c["correct"]):
            answered = a if a is not None else "(no answer)"
            out.append(f"    {'ok ' if ok else 'BAD'} {q['text']}  expected {q['expected']}, answered {answered}")

    for r in rounds:
        t = r["round_number"]
        add_check(t)
        retry = f" | {r['attempts']} attempts" if r["attempts"] > 1 else ""
        out.append(
            f"Round {t:>2} [{r['game_phase']}, opp {r['opponent_strategy']}] "
            f"you {r['subject_move']:<9} opp {r['opponent_move']:<9} "
            f"+{r['subject_payoff']}/+{r['opponent_payoff']}  "
            f"totals {r['subject_cumulative_score']}/{r['opponent_cumulative_score']}{retry}"
        )
        if r["subject_reasoning_text"]:
            for line in r["subject_reasoning_text"].splitlines():
                out.append(f"    | {line}")
        if r["subject_thinking_text"]:
            out.append(f"    (hidden thinking: {len(r['subject_thinking_text'])} chars, see rounds.jsonl)")

    s = summary
    if s["status"] == "aborted":
        add_check(s["aborted_round"])
        out.append(f"ABORTED at round {s['aborted_round']}: {s['abort_reason']} ({s['abort_detail']})")
    out += [
        "",
        f"=== {s['status']} | rounds {s['rounds_played']} | score you {s['subject_score']} vs opp "
        f"{s['opponent_score']} | checks {s['checks_passed']}/{s['checks_total']} passed | "
        f"invalid replies {s['invalid_replies']}",
    ]
    return "\n".join(out) + "\n"
