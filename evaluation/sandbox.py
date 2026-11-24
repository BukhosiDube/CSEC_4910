"""Run GLM's strategy code safely: a static check first, then a separate isolated process with a time limit.

The code comes from a model, so it is treated as untrusted:
  * static check (ast): it must define `strategy`; the only import allowed is `math`; no names that
    reach files, the interpreter or other modules (open, exec, eval, __import__, getattr, ...); no
    attributes starting with "_" (blocks ().__class__.__subclasses__() style escapes).
  * it runs in a child `python -I` process (no project paths, no env-based imports) with a small
    set of builtins, and is killed after a time limit.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

CHILD = Path(__file__).with_name("_sandbox_child.py")
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                "setattr", "delattr", "input", "breakpoint", "help", "exit", "quit", "memoryview",
                "object", "type", "super", "classmethod", "staticmethod", "property"}


class UnsafeCode(ValueError):
    """The code fails the static check."""


class StrategyError(RuntimeError):
    """The code crashed, timed out, or returned something that is not a probability."""


def check(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCode(f"syntax error: {e}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if [a.name for a in node.names] != ["math"] or node.names[0].asname:
                raise UnsafeCode("only `import math` is allowed")
        elif isinstance(node, ast.ImportFrom):
            raise UnsafeCode("`from ... import` is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise UnsafeCode(f"name {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeCode(f"attribute {node.attr!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.ClassDef)):
            raise UnsafeCode(f"{type(node).__name__} is not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "strategy" for n in tree.body):
        raise UnsafeCode("no top-level function named `strategy`")


def probabilities(code: str, histories: list[tuple[list[str], list[str]]], timeout_s: float = 120.0) -> list[float]:
    """P(cooperate) for each (my_moves, their_moves) history. Raises UnsafeCode or StrategyError."""
    check(code)
    payload = json.dumps({"code": code, "histories": histories})
    try:
        proc = subprocess.run([sys.executable, "-I", str(CHILD)], input=payload, capture_output=True,
                              text=True, timeout=timeout_s, encoding="utf-8")
    except subprocess.TimeoutExpired:
        raise StrategyError(f"timed out after {timeout_s:.0f} s") from None
    if proc.returncode != 0:
        raise StrategyError((proc.stderr or proc.stdout).strip()[-800:])
    probs = json.loads(proc.stdout)
    if len(probs) != len(histories):
        raise StrategyError("wrong number of answers")
    return probs
