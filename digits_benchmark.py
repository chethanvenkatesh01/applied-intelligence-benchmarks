"""CPU-only real-data robustness and calibration study on UCI optical digits."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

SEEDS = (15001, 15002, 15003, 15004, 15005)
REGIMES = ("clean", "shift", "occlusion", "noise", "combined")
METHODS = ("prior", "logistic", "rbf_svc", "random_forest")
EPS = 1e-12
CLASSES = 10
TARGET_COVERAGE = 0.8


def digest(array: np.ndarray, dtype: str) -> str:
    """Stable SHA256 over shape and little-endian contiguous array bytes."""
    arr = np.ascontiguousarray(array, dtype=dtype)
    h = hashlib.sha256(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def get_data():
    data = load_digits()
    # Dataset definition is 64 integer pixel-in-density features in [0, 16].
    if data.data.shape != (1797, 64) or data.target.shape != (1797,):
        raise ValueError("unexpected bundled optical digits dataset shape")
    if not np.all(data.data == np.round(data.data)) or np.any(data.data < 0) or np.any(data.data > 16):
        raise ValueError("unexpected pixel encoding")
    y = data.target.astype(np.int64)
    if not np.array_equal(np.unique(y), np.arange(CLASSES)):
        raise ValueError("unexpected digit labels")
    # Fixed normalization, not learned from data.
    return data.data.astype(np.float64) / 16.0, y, {
        "features_sha256": digest(data.data, "<i2"),
        "labels_sha256": digest(y, "<i8"),
        "samples": len(y), "features": 64, "classes": CLASSES,
    }


def split_indices(y, seed):
    """Disjoint 60/10/10/20 train / temperature / coverage / test split."""
    idx = np.arange(len(y))
    remaining, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    train, calibration = train_test_split(remaining, test_size=0.25, stratify=y[remaining], random_state=seed + 1)
    temperature, coverage = train_test_split(calibration, test_size=0.5, stratify=y[calibration], random_state=seed + 2)
    return {k: np.sort(v) for k, v in zip(("train", "temperature", "coverage", "test"), (train, temperature, coverage, test))}


def corrupt(x, regime, seed):
    """Independent fixed-seed pixel corruptions; no labels or model state used."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime: {regime}")
    img = np.asarray(x, dtype=np.float64).reshape(-1, 8, 8).copy()
    rng = np.random.default_rng(seed)
    if regime in ("shift", "combined"):
        shifted = np.zeros_like(img)
        shifted[:, 1:, 1:] = img[:, :-1, :-1]
        img = shifted
    if regime in ("occlusion", "combined"):
        img[:, 3:5, 3:5] = 0.0
    if regime == "noise":
        img = np.clip(img + rng.normal(0.0, 0.18, size=img.shape), 0.0, 1.0)
    return img.reshape(-1, 64)


def validate_probabilities(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != CLASSES or np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError("probabilities must be finite, normalized N×10 rows")
    return p


def apply_temperature(p, temp):
    p = validate_probabilities(p)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError("temperature must be positive and finite")
    z = np.log(np.clip(p, EPS, 1.0)) / temp
    z -= z.max(axis=1, keepdims=True)
    v = np.exp(z)
    return v / v.sum(axis=1, keepdims=True)


def per_example_nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))


def fit_temperature(p, y):
    """NLL minimization uses only the dedicated clean temperature-calibration set."""
    validate_probabilities(p)
    fit = minimize_scalar(lambda log_t: float(per_example_nll(apply_temperature(p, np.exp(log_t)), y).mean()),
                          bounds=(np.log(0.05), np.log(10.0)), method="bounded", options={"xatol": 1e-8})
    if not fit.success:
        raise RuntimeError("temperature optimization did not converge")
    candidate = float(np.exp(fit.x))
    # Include the unchanged prediction among admissible candidates.
    return candidate if per_example_nll(apply_temperature(p, candidate), y).mean() < per_example_nll(p, y).mean() else 1.0


def confidence(p):
    return np.max(validate_probabilities(p), axis=1)


def coverage_threshold(p):
    """Choose a confidence cut point on clean, independent coverage set only."""
    c = np.sort(confidence(p))[::-1]
    if len(c) == 0:
        raise ValueError("empty coverage calibration set")
    # At least ceil(80% × n) accepted; ties may increase coverage.
    return float(c[int(np.ceil(TARGET_COVERAGE * len(c))) - 1])


def risk_coverage_auc(correct, conf):
    """Right-endpoint, threshold-group risk integration; ties are indivisible."""
    order = np.argsort(-conf, kind="stable")
    errors = (~np.asarray(correct, dtype=bool)[order]).astype(float)
    c = conf[order]
    ends = np.r_[np.flatnonzero(c[1:] != c[:-1]) + 1, len(c)]
    risk = np.cumsum(errors)[ends - 1] / ends
    coverage = ends / len(c)
    return float(np.dot(np.diff(np.r_[0.0, coverage]), risk))


def metrics(p, y, threshold):
    p = validate_probabilities(p)
    y = np.asarray(y, dtype=int)
    if p.shape[0] != len(y) or len(y) == 0 or np.any(y < 0) or np.any(y >= CLASSES):
        raise ValueError("invalid labels or length")
    pred = p.argmax(axis=1)
    correct = pred == y
    conf = p.max(axis=1)
    ece = 0.0
    # Bins [0,.1), ... [.9,1] over maximum class confidence.
    bins = np.minimum((10 * conf).astype(int), 9)
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += float(mask.mean()) * abs(float(conf[mask].mean()) - float(correct[mask].mean()))
    accepted = conf >= threshold
    one_hot = np.eye(CLASSES)[y]
    recalls = [correct[y == c].mean() for c in np.unique(y)]
    return {
        "n": len(y), "accuracy": float(correct.mean()), "balanced_accuracy": float(np.mean(recalls)),
        "nll": float(per_example_nll(p, y).mean()), "brier_multiclass": float(np.sum((p - one_hot) ** 2, axis=1).mean()),
        "ece_top_label_10": ece, "aurc": risk_coverage_auc(correct, conf),
        "coverage": float(accepted.mean()), "selective_error": float((~correct[accepted]).mean()) if accepted.any() else None,
        "accepted": int(accepted.sum()), "accepted_errors": int((~correct[accepted]).sum()),
    }


def paired_bootstrap(delta, seed, n_reps=1000):
    """Conditional, within-test-image illustrative percentile interval for a paired difference."""
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(delta), size=(n_reps, len(delta)))
    boot = delta[ids].mean(axis=1)
    return {"mean": float(delta.mean()), "p2_5": float(np.quantile(boot, 0.025)), "p97_5": float(np.quantile(boot, 0.975)), "replicates": n_reps}


def models(seed):
    return {
        "logistic": LogisticRegression(C=5.0, solver="lbfgs", max_iter=500, tol=1e-4, random_state=seed),
        "rbf_svc": SVC(C=10.0, gamma="scale", kernel="rbf", probability=True, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2, n_jobs=1, random_state=seed),
    }


def summarize(rows):
    result = []
    metrics_keys = ("accuracy", "balanced_accuracy", "nll", "brier_multiclass", "ece_top_label_10", "aurc", "coverage", "selective_error")
    for regime in REGIMES:
        for method in METHODS:
            for variant in ("raw", "temperature") if method != "prior" else ("raw",):
                subset = [r for r in rows if r["regime"] == regime and r["method"] == method and r["variant"] == variant]
                aggregate = dict(regime=regime, method=method, variant=variant, n_splits=len(subset), predictions=sum(r["n"] for r in subset))
                for name in metrics_keys:
                    vals = [r[name] for r in subset if r[name] is not None]
                    aggregate[name] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "defined_splits": len(vals)} if vals else None
                result.append(aggregate)
    return result


def run(seeds=SEEDS, predictions=None):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("nonempty unique split seeds required")
    x, y, provenance = get_data()
    rows, splits, intervals = [], [], []
    with threadpool_limits(limits=1):
        for seed in seeds:
            idx = split_indices(y, seed)
            splits.append({"seed": seed, "partitions": {k: {"count": len(ids), "sha256": digest(ids, "<i8")} for k, ids in idx.items()}})
            train, tempids, covids, test = [idx[k] for k in ("train", "temperature", "coverage", "test")]
            trained = models(seed)
            for model in trained.values():
                model.fit(x[train], y[train])
                if not np.array_equal(model.classes_, np.arange(CLASSES)):
                    raise ValueError("invalid model classes")
            prior = np.bincount(y[train], minlength=CLASSES) / len(train)
            xtests = {r: corrupt(x[test], r, seed + 2000) for r in REGIMES}
            for method in METHODS:
                predict = (lambda x1: np.tile(prior, (len(x1), 1))) if method == "prior" else trained[method].predict_proba
                tp, cp = predict(x[tempids]), predict(x[covids])
                predictions_raw = {r: predict(xtests[r]) for r in REGIMES}
                temperature = fit_temperature(tp, y[tempids]) if method != "prior" else 1.0
                for variant in ("raw", "temperature") if method != "prior" else ("raw",):
                    transform = (lambda p: apply_temperature(p, temperature)) if variant == "temperature" else validate_probabilities
                    cov = transform(cp)
                    threshold = coverage_threshold(cov)
                    probs = {r: transform(p) for r, p in predictions_raw.items()}
                    for regime, p in probs.items():
                        record = dict(seed=seed, regime=regime, method=method, variant=variant,
                                      temperature=temperature if variant == "temperature" else 1.0,
                                      threshold=threshold, calibration_coverage=float((confidence(cov) >= threshold).mean()))
                        record.update(metrics(p, y[test], threshold))
                        rows.append(record)
                        if predictions is not None:
                            for i, image_id in enumerate(test):
                                predictions.write(json.dumps({"seed": seed, "id": int(image_id), "label": int(y[image_id]), "regime": regime, "method": method,
                                    "variant": variant, "probabilities": p[i].tolist(), "accepted": bool(confidence(p[i:i+1])[0] >= threshold)}, separators=(",", ":")) + "\n")
                        # Fixed primary split and paired original image; not repeated-split inference.
                        if seed == seeds[0] and regime != "clean":
                            clean = probs["clean"]
                            delta_error = (p.argmax(axis=1) != y[test]).astype(float) - (clean.argmax(axis=1) != y[test]).astype(float)
                            delta_nll = per_example_nll(p, y[test]) - per_example_nll(clean, y[test])
                            intervals.append(dict(seed=seed, regime=regime, method=method, variant=variant,
                                corruption_minus_clean_error=paired_bootstrap(delta_error, seed + 3000),
                                corruption_minus_clean_nll=paired_bootstrap(delta_nll, seed + 3000)))
    return {"schema_version": 1, "dataset": provenance, "dependencies": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
            "split_seeds": list(seeds), "split_manifest": splits, "example_evaluations": sum(r["n"] for r in rows),
            "per_split": rows, "aggregates": summarize(rows), "primary_split_paired_intervals": intervals}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="write report JSON rather than stdout")
    p.add_argument("--predictions-jsonl", type=Path, help="optional fully reproducible per-example probability records")
    p.add_argument("--quick", action="store_true", help="diagnostic first split only, not the published experiment")
    args = p.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    if args.predictions_jsonl:
        with args.predictions_jsonl.open("w", encoding="utf-8") as f:
            result = run(seeds, f)
    else:
        result = run(seeds)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
