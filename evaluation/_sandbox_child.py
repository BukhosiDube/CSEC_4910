"""Child process for evaluation.sandbox: reads {code, histories} on stdin, prints a JSON list of P(C).

Started as `python -I`; imports only the standard library. Exits non-zero on any problem.
"""

import builtins
import json
import math
import sys

SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "min", "max", "sum", "len", "range", "enumerate", "zip", "list", "tuple", "dict", "set", "frozenset",
    "float", "int", "bool", "round", "sorted", "reversed", "any", "all", "map", "filter", "isinstance", "str",
    "pow", "divmod", "ValueError", "ZeroDivisionError", "Exception")}


def _import(name, *args, **kwargs):
    if name != "math":
        raise ImportError(f"import of {name!r} is not allowed")
    return math


def main() -> None:
    req = json.loads(sys.stdin.read())
    env = {"__builtins__": {**SAFE_BUILTINS, "__import__": _import}, "math": math, "__name__": "strategy_module"}
    exec(compile(req["code"], "<strategy>", "exec"), env)
    fn = env["strategy"]
    out = []
    for mine, theirs in req["histories"]:
        p = fn(list(mine), list(theirs))
        if isinstance(p, bool) or not isinstance(p, (int, float)) or math.isnan(p) or not 0 <= p <= 1:
            raise ValueError(f"strategy returned {p!r}, not a probability in [0, 1] (history length {len(mine)})")
        out.append(float(p))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
