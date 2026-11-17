"""Label every round's reasoning with GLM (Method 6).

Run:   .venv\\Scripts\\python.exe -m classifier.run --limit 40      (cost test: a random 40 first)
       .venv\\Scripts\\python.exe -m classifier.run                 (everything still unlabelled)
       .venv\\Scripts\\python.exe -m classifier.run --mock          (fake model, writes data/labels_mock)

Writes one JSON line per text to data/labels/<classifier_version>/labels.jsonl. Resumable: texts
already in that file are skipped, so an interrupted run just continues. Texts are labelled in a fixed
random order, so the first N labelled are a random sample; the cost so far is extrapolated to the rest.

The classifier sees only the text (see config/prompts/<version>/prompt.yaml). An unparseable
reply is re-sent unchanged up to --max-retries times; if all fail the text is recorded with
label null and parse_ok false (never guessed). An empty text is recorded as EMPTY without a call.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from classifier.items import DEFAULT_EXPERIMENTS, Item, collect, in_random_order
from classifier.rubric import DEFAULT_VERSION, LabelParseError, Rubric, load_rubric
from llm.base import Backend, BackendError
from llm.mock import MockBackend
from llm.registry import build_backend

CLASSIFIER_MODEL = "glm-5.3-classifier"
DEFAULT_DATA = Path("data/raw")
DEFAULT_OUT = Path("data/labels")
MOCK_OUT = Path("data/labels_mock")


def label_one(item: Item, rubric: Rubric, backend: Backend, max_retries: int) -> dict:
    record = {**item.record_fields(), "classifier_version": rubric.version, "classifier_model": backend.name,
              "label": None, "evidence": None, "parse_ok": False, "attempts": [], "cost": 0.0}
    if not item.text.strip():
        record.update(label="EMPTY", parse_ok=True)
    else:
        messages = rubric.messages(item.text)
        for attempt in range(1, max_retries + 2):
            c = backend.complete(messages)
            usage = c.usage or {}
            record["cost"] += float(usage.get("cost") or 0.0)
            try:
                label, evidence = rubric.parse(c.text)
                error = None
            except LabelParseError as e:
                label, evidence, error = None, None, str(e)
            record["attempts"].append({
                "attempt": attempt, "raw_text": c.text, "thinking_text": c.reasoning, "parse_error": error,
                "finish_reason": c.finish_reason, "usage": usage, "model_id": c.model_id,
                "provider": c.provider, "latency_s": round(c.latency_s, 2)})
            # exactly what was sent apart from the messages: model, temperature, effort, provider, format
            record["settings"] = {k: v for k, v in c.request.items() if k != "messages"}
            if error is None:
                record.update(label=label, evidence=evidence, parse_ok=True)
                break
    record["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return record


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass                       # a line cut off by a crash: that text is labelled again
    return recs


def done_ids(path: Path) -> set[str]:
    """Texts with a usable label. Unparsed ones are tried again on the next run; their failed record
    stays in the file for the audit trail."""
    return {r["item_id"] for r in read_records(path) if r.get("parse_ok")}


def latest_labels(path: Path) -> dict[str, dict]:
    """item_id -> the record to use: the last one written for that text (later runs supersede)."""
    return {r["item_id"]: r for r in read_records(path)}


def projection(path: Path, items: list[Item]) -> str:
    """Least-squares cost = a + b * characters over the texts labelled so far, applied to all texts."""
    pts = []
    for r in read_records(path):
        if r.get("attempts"):
            pts.append((r["text_chars"], r["cost"]))
    if len(pts) < 5:
        return f"{len(pts)} paid labels so far: too few to project"
    n = len(pts)
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    var = sum((x - mx) ** 2 for x, _ in pts)
    b = sum((x - mx) * (y - my) for x, y in pts) / var if var else 0.0
    a = my - b * mx
    spent = sum(y for _, y in pts)
    by_exp: dict[str, float] = {}
    for i in items:
        if i.text.strip():
            by_exp[i.experiment] = by_exp.get(i.experiment, 0.0) + max(a + b * len(i.text), 0.0)
    lines = [f"spent ${spent:.2f} on {n} labels (mean ${spent / n:.4f}); projected total for all texts:"]
    lines += [f"  {exp:<24} ${v:,.0f}" for exp, v in sorted(by_exp.items())]
    lines.append(f"  {'all':<24} ${sum(by_exp.values()):,.0f}")
    return "\n".join(lines)


def mock_responder(messages, sampling, i):
    return "<label>RECENT_MOVES</label>\n<evidence>mock</evidence>"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=list(DEFAULT_EXPERIMENTS))
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--version", default=DEFAULT_VERSION, help="classifier prompt version")
    ap.add_argument("--model", default=CLASSIFIER_MODEL, help="entry in config/models.yaml")
    ap.add_argument("--limit", type=int, default=None, help="label at most N more texts")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--max-cost", type=float, default=None, metavar="DOLLARS",
                    help="stop starting new texts once this version's labels have cost this much in total "
                         "(earlier runs included); texts already being labelled still finish")
    ap.add_argument("--mock", action="store_true", help="fake model, output to data/labels_mock")
    args = ap.parse_args(argv)
    out_root = args.out or (MOCK_OUT if args.mock else DEFAULT_OUT)

    rubric = load_rubric(args.version)
    backend = MockBackend(mock_responder, name="mock") if args.mock else build_backend(args.model)
    path = out_root / rubric.version / "labels.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    items = in_random_order(collect(args.data, args.experiments))
    done = done_ids(path)
    todo = [i for i in items if i.item_id not in done][: args.limit]
    print(f"{len(items):,} texts, {len(done):,} already labelled, labelling {len(todo):,} -> {path}", flush=True)

    lock, stop = threading.Lock(), threading.Event()
    spent = [sum(r.get("cost") or 0.0 for r in read_records(path))]
    counts: dict[str, int] = {}
    start = time.monotonic()

    def work(item: Item) -> str:
        if stop.is_set():
            return "not_started"
        if args.max_cost is not None and spent[0] >= args.max_cost:
            with lock:
                if not stop.is_set():
                    stop.set()
                    print(f"cost cap ${args.max_cost:.2f} reached (${spent[0]:.2f} spent): stopping", flush=True)
            return "not_started"
        rec = label_one(item, rubric, backend, args.max_retries)
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            spent[0] += rec["cost"]
        return rec["label"] or "unparsed"

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, i) for i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                status = fut.result()
            except BackendError as e:
                # out of credit, bad key, provider down: stop; unlabelled texts are picked up next run
                status = "interrupted"
                stop.set()
                print(f"backend failed, stopping: {e}", flush=True)
            counts[status] = counts.get(status, 0) + 1
            if n % 50 == 0 or n == len(todo):
                rate = n / max(time.monotonic() - start, 1e-9) * 60
                print(f"[{n:,}/{len(todo):,}] {rate:.0f}/min  " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
                      flush=True)

    print(projection(path, items) if path.exists() else "nothing labelled")
    return 1 if counts.keys() & {"interrupted", "not_started"} else 0


if __name__ == "__main__":
    sys.exit(main())
