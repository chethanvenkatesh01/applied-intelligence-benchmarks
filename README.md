# Applied Intelligence Benchmarks

**Experiment 01 — Robustness, confidence, and spurious correlations**

A reproducible, model-agnostic probability-scoring experiment on independently generated classification data. This first release tests conventional statistical models; it does **not** contain local or frontier language-model results.

## Research question

A classifier can appear excellent when the training and evaluation environment share a contextual correlation, then become confidently wrong when that correlation changes. Does a model restricted to a stable signal retain performance, and does a confidence threshold catch the failures?

## Reproduce

Python 3.10+; standard library only.

```bash
python -m unittest -v
python benchmark.py experiment
```

### Design

The binary label is sampled uniformly. Feature 0 is Gaussian noise plus a signed mean of ±1 determined by the label. Feature 1 is Gaussian noise plus a signed mean of ±2.5 in the aligned training and test regime, zero in the neutral test regime, and the reversed signed mean in the reversed test regime. Both features use unit Gaussian noise. Twenty seed groups each have 500 training observations and 1,000 independent test observations per regime, giving 60,000 test observations and **180,000 evaluated probabilities** across three methods.

Models are fixed before test evaluation: a constant training prior, logistic regression with both features, and logistic regression with feature 0 only. The logistic models use training-only standardized features, fixed batch-gradient settings (100 steps, 0.2 learning rate, L2 0.01), and no hyperparameter tuning on the test sets.

Importantly, selecting feature 0 uses knowledge of the synthetic data-generating mechanism. This is an oracle-informed feature-selection comparison, not a demonstration that a learner discovers invariant features from observations.

We report accuracy, balanced accuracy, Brier score, fixed 10-bin expected calibration error (ECE, bins on positive-class probability), and selective coverage/error at confidence ≥0.8. Coverage and error are jointly necessary: the prior accepts no examples, so its selective error is undefined.

### Observed results

Means over 20 seed groups. Full aggregate values and counts are in [summary.json](summary.json); per-seed outputs are reproducible from the runner. Selective error is averaged only across seeds with accepted predictions. These are descriptive aggregates, not confidence intervals.

| Test regime | Model | Accuracy | Brier | ECE | Coverage | Selective error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| aligned | prior | 50.34% | 0.2502 | 0.0159 | 0.00% | — |
| aligned | two_feature_logistic | 99.40% | 0.0154 | 0.0780 | 90.20% | 0.01% |
| aligned | stable_feature_logistic | 84.23% | 0.1154 | 0.0644 | 51.13% | 4.05% |
| neutral | prior | 50.11% | 0.2503 | 0.0207 | 0.00% | — |
| neutral | two_feature_logistic | 76.10% | 0.1631 | 0.0432 | 34.34% | 8.30% |
| neutral | stable_feature_logistic | 84.28% | 0.1150 | 0.0639 | 51.84% | 4.18% |
| reversed | prior | 50.33% | 0.2502 | 0.0179 | 0.00% | — |
| reversed | two_feature_logistic | 13.93% | 0.5740 | 0.6310 | 47.59% | 97.43% |
| reversed | stable_feature_logistic | 84.20% | 0.1156 | 0.0622 | 51.87% | 4.25% |

In the aligned regime the two-feature model achieves 99.40% accuracy. Under reversal, accuracy falls to 13.93%; among the 47.59% of examples it accepts with confidence at least 0.8, the mean selective error is 97.43%. The stable-feature model retains approximately 84% accuracy in all three regimes. In this controlled setting, confidence filtering by itself does not repair correlation shift.

## Evaluate another predictor

The export and score interface accepts any predictor producing binary-class probabilities. Generate a feature-only task list:

```bash
python benchmark.py export --seed 19001 --regime reversed --n 100
```

Submit a JSON array of objects, one per exported ID, with precisely `id` and `probability` (probability of class 1). Score it using the same seed, regime, and count:

```bash
python benchmark.py score --seed 19001 --regime reversed --n 100 predictions.json
```

The scorer rejects duplicate, missing or unknown IDs and invalid probabilities. Test labels are not included in the export, but the generator and seed are public. This is a reproducibility interface, not a secret or contamination-resistant benchmark. There are no provider adapters, model downloads or API calls in this release.

## Limitations

This synthetic binary-classification study is not a general measure of intelligence, novel algorithm, production performance evaluation, or benchmark of commercial products. The shift is deliberately designed to stress dependence on contextual features. There is no model-family comparison, public real-world dataset, generative reasoning benchmark, causal identification from observed data, or claim about actual language-model reliability. Such comparisons require separately specified tasks, public model configurations and independent evaluation.

Seven local regression tests passed, covering metric correctness, probability validation, split IDs, submission alignment, deterministic generation and feature isolation. The CI checks aggregate reproducibility within a small numerical tolerance for cross-platform floating-point differences.

## Provenance

Original standalone generator, logistic training and probability evaluation; synthetic data only. Python standard library. MIT licensed.
