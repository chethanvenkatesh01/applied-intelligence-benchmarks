"""Re-run the entire frozen CPU experiment and compare the committed report."""
import json
import math
from pathlib import Path
from digits_benchmark import run


def verify(expected, actual, path="$", *, atol=2e-5, rtol=2e-4):
    # Counts, text, seed IDs, hashes, schema and dependencies must match exactly.
    # Floating fields tolerate small numerical differences between CPU/BLAS implementations.
    if type(expected) is float and isinstance(actual, (int, float)):
        if not math.isclose(expected, actual, abs_tol=atol, rel_tol=rtol):
            raise AssertionError(f"numeric mismatch {path}: {expected} != {actual}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise AssertionError(f"key mismatch {path}")
        for k, v in expected.items():
            verify(v, actual[k], path + "." + k, atol=atol, rtol=rtol)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise AssertionError(f"list mismatch {path}")
        for i, (a, b) in enumerate(zip(expected, actual)):
            verify(a, b, f"{path}[{i}]", atol=atol, rtol=rtol)
    elif type(expected) != type(actual) or expected != actual:
        raise AssertionError(f"exact mismatch {path}: {expected!r} != {actual!r}")


if __name__ == "__main__":
    expected = json.loads(Path(__file__).with_name("digits_summary.json").read_text(encoding="utf-8"))
    actual = run()
    verify(expected, actual)
    print(f"Verified {len(actual['per_split'])} experimental cells, {actual['example_evaluations']} probability vectors, five split manifests and all reported paired intervals.")
