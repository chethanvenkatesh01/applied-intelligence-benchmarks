"""Check generated aggregate results against the committed summary."""
import json
import math
from pathlib import Path

from benchmark import run


def compare(a, b):
    if type(a) is float or type(b) is float:
        return type(a) in (int, float) and type(b) in (int, float) and math.isclose(
            a, b, rel_tol=1e-9, abs_tol=1e-9)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    return a == b


if __name__ == "__main__":
    actual = run()
    actual.pop("rows")
    expected = json.loads(Path("summary.json").read_text(encoding="utf-8"))
    if not compare(actual, expected):
        raise SystemExit("Summary mismatch")
    print("Summary reproducibility check passed (1e-9 float tolerance)")
