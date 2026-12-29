"""A clean-room benchmark of probabilistic classifiers under correlation shift."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as stats
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Example:
    id: str
    x: tuple[float, float]
    y: int


REGIMES = ("aligned", "neutral", "reversed")


def data(seed: int, n: int, regime: str) -> list[Example]:
    if regime not in REGIMES or n < 1:
        raise ValueError("invalid regime or n")
    rng = random.Random(seed)
    coefficient = {"aligned": 2.5, "neutral": 0.0, "reversed": -2.5}[regime]
    rows = []
    for i in range(n):
        y = rng.randrange(2)
        signed = 2 * y - 1
        stable = 1.0 * signed + rng.gauss(0, 1.0)
        contextual = coefficient * signed + rng.gauss(0, 1.0)
        rows.append(Example(f"{regime}-{seed}-{i}", (round(stable, 8), round(contextual, 8)), y))
    return rows


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


@dataclass(frozen=True)
class Logistic:
    columns: tuple[int, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float

    def predict(self, x: tuple[float, float]) -> float:
        v = sum(w * ((x[ind] - mu) / sd)
                for ind, mu, sd, w in zip(self.columns, self.means, self.scales, self.weights))
        return sigmoid(v + self.intercept)


def train(rows: Sequence[Example], columns: tuple[int, ...],
          epochs: int = 100, learning_rate: float = .2, l2: float = .01) -> Logistic:
    if not rows or not columns or any(c not in (0, 1) for c in columns):
        raise ValueError("training rows and valid feature indices required")
    if len(set(columns)) != len(columns) or epochs < 1 or learning_rate <= 0 or l2 < 0:
        raise ValueError("invalid settings")
    means = tuple(stats.mean(r.x[i] for r in rows) for i in columns)
    scales = tuple(stats.pstdev(r.x[i] for r in rows) or 1.0 for i in columns)
    samples = [tuple((r.x[i] - mu) / sd for i, mu, sd in zip(columns, means, scales)) for r in rows]
    weights = [0.0] * len(columns)
    intercept = 0.0
    for _ in range(epochs):
        grad = [0.0] * len(columns)
        bias = 0.0
        for r, x in zip(rows, samples):
            error = sigmoid(sum(w * t for w, t in zip(weights, x)) + intercept) - r.y
            bias += error
            for i, v in enumerate(x):
                grad[i] += error * v
        weights = [w - learning_rate * (g / len(rows) + l2 * w) for w, g in zip(weights, grad)]
        intercept -= learning_rate * bias / len(rows)
    return Logistic(columns, means, scales, tuple(weights), intercept)


@dataclass(frozen=True)
class Metrics:
    count: int
    accuracy: float
    balanced_accuracy: float | None
    brier: float
    ece: float
    coverage: float
    selective_error: float | None


def evaluate(rows: Sequence[Example], probabilities: Sequence[float]) -> Metrics:
    if not rows or len(rows) != len(probabilities):
        raise ValueError("one probability per nonempty row required")
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
           for p in probabilities):
        raise ValueError("finite probabilities in [0,1] required")
    pairs = list(zip(rows, probabilities))
    correctness = [int(p >= .5) == r.y for r, p in pairs]
    class_accuracies = [stats.mean(ok for ok, r in zip(correctness, rows) if r.y == y)
                        for y in (0, 1) if any(r.y == y for r in rows)]
    accepted = [(r, p) for r, p in pairs if max(p, 1-p) >= .8]
    buckets = [[] for _ in range(10)]
    for r, p in pairs:
        buckets[min(9, int(p * 10))].append((r.y, p))
    ece = sum(len(bucket) * abs(stats.mean(y for y, _ in bucket)
                               - stats.mean(p for _, p in bucket))
              for bucket in buckets if bucket) / len(rows)
    return Metrics(len(rows), stats.mean(correctness),
                   stats.mean(class_accuracies) if len(class_accuracies) == 2 else None,
                   stats.mean((p - r.y) ** 2 for r, p in pairs),
                   ece, len(accepted) / len(rows),
                   stats.mean(int(p >= .5) != r.y for r, p in accepted) if accepted else None)


def export_tasks(rows: Sequence[Example]) -> list[dict]:
    return [{"id": r.id, "features": list(r.x)} for r in rows]


def score_submission(rows: Sequence[Example], submission: Sequence[dict]) -> Metrics:
    expected = {r.id for r in rows}
    answers = {}
    for item in submission:
        if type(item) is not dict or set(item) != {"id", "probability"} or type(item["id"]) is not str:
            raise ValueError("each answer must contain exactly id and probability")
        if item["id"] in answers:
            raise ValueError("duplicate answer ID")
        answers[item["id"]] = item["probability"]
    if set(answers) != expected:
        raise ValueError("missing or unknown answer ID")
    return evaluate(rows, [answers[r.id] for r in rows])


def run(seeds: int = 20, first_seed: int = 12000, train_n: int = 500, test_n: int = 1000) -> dict:
    if not 1 <= seeds <= 100 or train_n < 1 or test_n < 1:
        raise ValueError("invalid dimensions")
    results = []
    for i in range(seeds):
        base = first_seed + 10*i
        training = data(base, train_n, "aligned")
        prior = stats.mean(r.y for r in training)
        full = train(training, (0, 1))
        stable = train(training, (0,))
        for j, regime in enumerate(REGIMES, 1):
            testing = data(base+j, test_n, regime)
            predictions = {
                "prior": [prior] * test_n,
                "two_feature_logistic": [full.predict(r.x) for r in testing],
                "stable_feature_logistic": [stable.predict(r.x) for r in testing],
            }
            for name, probs in predictions.items():
                results.append({"seed": base, "regime": regime, "method": name,
                                **asdict(evaluate(testing, probs))})
    fields = ("accuracy", "balanced_accuracy", "brier", "ece", "coverage", "selective_error")
    summary = []
    for regime in REGIMES:
        for name in ("prior", "two_feature_logistic", "stable_feature_logistic"):
            group = [r for r in results if r["regime"] == regime and r["method"] == name]
            record = {"regime": regime, "method": name}
            for f in fields:
                values = [r[f] for r in group if r[f] is not None]
                record[f"mean_{f}"] = stats.mean(values) if values else None
                record[f"valid_seeds_{f}"] = len(values)
            summary.append(record)
    return {"seeds": seeds, "first_seed": first_seed, "train_n": train_n, "test_n": test_n,
            "evaluated_probabilities": seeds * 3 * 3 * test_n, "coverage_threshold": .8,
            "summary": summary, "rows": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode")
    experiment = sub.add_parser("experiment")
    experiment.add_argument("--seeds", type=int, default=20)
    experiment.add_argument("--first-seed", type=int, default=12000)
    for name in ("export", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--seed", type=int, required=True)
        sp.add_argument("--regime", choices=REGIMES, required=True)
        sp.add_argument("--n", type=int, default=1000)
        if name == "score":
            sp.add_argument("submission", type=Path)
    a = p.parse_args()
    if a.mode in ("export", "score"):
        rows = data(a.seed, a.n, a.regime)
        result = export_tasks(rows) if a.mode == "export" else asdict(
            score_submission(rows, json.loads(a.submission.read_text(encoding="utf-8"))))
    else:
        result = run(getattr(a, "seeds", 20), getattr(a, "first_seed", 12000))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
