# Experiment 02 — Calibration and selective prediction on real optical-digit images under controlled corruption

## Research question and protocol

Does calibration learned on a clean validation set make confidence reliable under a controlled change to image inputs? Do confidence-based abstention policies preserve low error under those changes? Which simple classifier families are least sensitive to this shift?

The study uses the 1,797 **real images** in the bundled scikit-learn optical-digits dataset, three learned CPU model families and a training-prior reference. The split seeds, model settings, corruption strengths, calibration objective, metrics and comparison panel were specified in the experiment implementation before execution; this is an openly reproducible retrospective experiment, **not an independently preregistered trial**. No configuration is selected using test-score rankings.

### Dataset and provenance

- Alpaydin, E. and Kaynak, C. (1998), *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository. DOI: [10.24432/C50P49](https://doi.org/10.24432/C50P49). [Dataset record and CC BY 4.0 terms](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).
- `sklearn.datasets.load_digits()` provides a copy of the original UCI test subset; [API documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). This experiment partitions that copy anew. It **does not** reproduce the original UCI train/test benchmark or claim writer-disjoint generalization.
- Shape: 1,797 × 64; ten digit classes; fixed 8×8 integer pixel-density features with values in [0,16]. Input preprocessing divides by 16. No source images are checked into this repository; the pinned dependency includes the dataset. Optional emitted probabilities are derived evaluation output with numeric row IDs and labels.
- Original dataset is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the repository's original code is MIT licensed. scikit-learn and dependencies are separate projects with their own licenses. No private datasets or proprietary model weights are used.
- Dataset byte fingerprints in `digits_summary.json` use SHA256 over ASCII shape followed by contiguous little-endian integer array bytes (features int16; labels int64): `484a4d874029be70dea3731336230ecc8dfb97e04ad9e0a02a313c103bd80abb` (features), `d6c917d2ef199a11772e4e3c5aa8dacb65d94368c6ec96766415dc70f5907461` (labels).

### Design and controls

Five predetermined seeds (15001–15005) define independent *partition operations* on the same underlying dataset. Each uses stratified, disjoint partitions: 1,077 training / 180 probability-calibration / 180 confidence-threshold-calibration / 360 test examples. Across seeds, examples recur—these are not independent cohorts. The report records the stable SHA256 digest of each sorted partition; the test verifies non-overlap, coverage and stratification.

Models are fit only on training examples. The learned baselines are multinomial logistic regression (C=5, L-BFGS, 500 maximum iterations); RBF SVC (C=10, `gamma=scale`, probability estimator trained internally on training data); and 160-tree random forest (minimum leaf size 2, one job). The reference predictor is the empirical training class prior. All accuracy is based on probability-vector argmax, including SVC, not necessarily its separate `predict()` method.

A temperature scalar is fitted by minimizing negative log likelihood on the **clean temperature set** only, bounded to [0.05, 10]. The transformation is softmax(log(clipped original probabilities)/temperature). It does not change the predicted class except possible pre-existing numerical ties. The raw prediction and temperature-scaled prediction are kept side by side; no model is re-trained or calibrated on test corruptions. A separate clean coverage set defines each model/variant's fixed threshold: the confidence of its ceil(0.8 × n)-th highest-confidence example, yielding at least 80% empirical calibration-set coverage including ties. This does **not** impose 80% coverage, or any error guarantee, on the test set.

Each held-out test image is used exactly once per model/variant and regime within each split. Original labels are retained; for a shifted or occluded image they are an experimental assumption, not a verified human-readable target. Five regimes:

| Regime | Transformation |
| --- | --- |
| clean | Unchanged normalized pixels |
| shift | 1 pixel down and right with zero padding, no wrap |
| occlusion | Zero center 2×2 patch |
| noise | Add fixed-seed Gaussian noise (σ=0.18 on 0–1 scale), clip to [0,1] |
| combined | Shift then center occlusion |

The same corrupted image is passed to all models in a split. The 4 model families yield 7 model/variant combinations (prior is raw only), 5 regimes × 5 splits × 7 combinations × 360 examples = **63,000 scored ten-class probability vectors**, 175 split-level cells. This is 1,800 repeated test placements, not 63,000 independent images.

### Metrics and uncertainty

- Classification accuracy, balanced accuracy, NLL (probability floor 10⁻¹²), and multiclass Brier score (sum over ten classwise squared errors, range 0–2).
- Top-label ECE: ten fixed bins on maximum probability, weighted absolute difference between confidence and empirical correctness. This is descriptive and bin-dependent, not a population calibration guarantee.
- Risk–coverage integral (AURC): descending confidence, treat all tied scores as one threshold group, integrate risk using right endpoints. Smaller is better. A constant prior's tied confidence accepts every example at once; this is intentionally not an artificially favorable tie-break.
- Coverage and conditional error at the separately chosen clean threshold. Undefined selective error with zero coverage is `null`, never zero; cross-split means exclude undefined splits and `defined_splits` is reported. Tiny nonzero coverage makes selective error highly unstable.
- For each regime × model/variant, the committed report contains five split-level metrics and aggregate mean/min/max—not "95% CIs" from re-used splits. For the fixed first split only, 1,000 paired image-resample bootstrap replicates provide illustrative percentile intervals for corruption-minus-clean error and NLL. These are conditional on the fixed fitted model and test sample and assume image-level resampling; writer dependence is unknown, no multiplicity correction or formal population claim.

## Observed results

Equal weight per split; proportions are decimals. Full per-split, probability-calibration, threshold and bootstrap output is in [`digits_summary.json`](digits_summary.json). The full per-image probability trace is regenerated with `--predictions-jsonl`.

| Regime | Method | Calibration | Accuracy | NLL | ECE | AURC | Coverage | Selective error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | prior | raw | 0.1011 | 2.3025 | 0.0014 | 0.8989 | 1.0000 | 0.8989 |
| clean | logistic | raw | 0.9667 | 0.1241 | 0.0333 | 0.0023 | 0.7872 | 0.0028 |
| clean | logistic | temperature | 0.9667 | 0.1161 | 0.0207 | 0.0023 | 0.7928 | 0.0028 |
| clean | rbf_svc | raw | 0.9894 | 0.0974 | 0.0646 | 0.0005 | 0.7811 | 0.0008 |
| clean | rbf_svc | temperature | 0.9894 | 0.0527 | 0.0081 | 0.0004 | 0.7822 | 0.0007 |
| clean | random_forest | raw | 0.9750 | 0.3806 | 0.2509 | 0.0013 | 0.7728 | 0.0007 |
| clean | random_forest | temperature | 0.9750 | 0.0880 | 0.0180 | 0.0012 | 0.7817 | 0.0007 |
| shift | prior | raw | 0.1011 | 2.3025 | 0.0014 | 0.8989 | 1.0000 | 0.8989 |
| shift | logistic | raw | 0.1306 | 5.6972 | 0.6025 | 0.8581 | 0.2206 | 0.8469 |
| shift | logistic | temperature | 0.1306 | 7.7268 | 0.6713 | 0.8585 | 0.2289 | 0.8466 |
| shift | rbf_svc | raw | 0.1583 | 2.5601 | 0.2565 | 0.7503 | 0.0189 | 0.4790 |
| shift | rbf_svc | temperature | 0.1583 | 5.8288 | 0.5729 | 0.7558 | 0.0211 | 0.4971 |
| shift | random_forest | raw | 0.1856 | 2.3508 | 0.0860 | 0.7769 | 0.0144 | 0.7125 |
| shift | random_forest | temperature | 0.1856 | 4.3266 | 0.4331 | 0.7774 | 0.0150 | 0.6904 |
| occlusion | prior | raw | 0.1011 | 2.3025 | 0.0014 | 0.8989 | 1.0000 | 0.8989 |
| occlusion | logistic | raw | 0.7778 | 0.6659 | 0.0769 | 0.0621 | 0.5411 | 0.0436 |
| occlusion | logistic | temperature | 0.7778 | 0.8019 | 0.1166 | 0.0641 | 0.5394 | 0.0467 |
| occlusion | rbf_svc | raw | 0.8367 | 0.5779 | 0.1356 | 0.0388 | 0.2389 | 0.0000 |
| occlusion | rbf_svc | temperature | 0.8367 | 0.7034 | 0.0898 | 0.0417 | 0.2433 | 0.0020 |
| occlusion | random_forest | raw | 0.8483 | 0.8107 | 0.3315 | 0.0360 | 0.3844 | 0.0114 |
| occlusion | random_forest | temperature | 0.8483 | 0.4398 | 0.0484 | 0.0383 | 0.3606 | 0.0104 |
| noise | prior | raw | 0.1011 | 2.3025 | 0.0014 | 0.8989 | 1.0000 | 0.8989 |
| noise | logistic | raw | 0.9306 | 0.2365 | 0.0419 | 0.0090 | 0.6494 | 0.0050 |
| noise | logistic | temperature | 0.9306 | 0.2360 | 0.0278 | 0.0091 | 0.6556 | 0.0059 |
| noise | rbf_svc | raw | 0.9767 | 0.2207 | 0.1391 | 0.0021 | 0.4100 | 0.0000 |
| noise | rbf_svc | temperature | 0.9767 | 0.1022 | 0.0151 | 0.0021 | 0.4461 | 0.0011 |
| noise | random_forest | raw | 0.9178 | 0.8432 | 0.4488 | 0.0146 | 0.2728 | 0.0000 |
| noise | random_forest | temperature | 0.9178 | 0.2515 | 0.0391 | 0.0106 | 0.3761 | 0.0000 |
| combined | prior | raw | 0.1011 | 2.3025 | 0.0014 | 0.8989 | 1.0000 | 0.8989 |
| combined | logistic | raw | 0.1072 | 5.4433 | 0.5963 | 0.8947 | 0.1911 | 0.8937 |
| combined | logistic | temperature | 0.1072 | 7.3604 | 0.6700 | 0.8941 | 0.2022 | 0.8935 |
| combined | rbf_svc | raw | 0.1539 | 2.3868 | 0.1995 | 0.7905 | 0.0000 | — |
| combined | rbf_svc | temperature | 0.1539 | 4.7533 | 0.5482 | 0.7957 | 0.0000 | — |
| combined | random_forest | raw | 0.2122 | 2.2445 | 0.0567 | 0.7502 | 0.0000 | — |
| combined | random_forest | temperature | 0.2122 | 3.6303 | 0.3938 | 0.7350 | 0.0000 | — |

### Interpretation

1. On clean data the RBF SVC averages 98.94% accuracy. Temperature scaling reduces its mean NLL from 0.0974 to 0.0527 and ECE from 0.0646 to 0.0081; the random forest's mean clean NLL drops from 0.3806 to 0.0880. These are clean-validation calibration benefits on separate clean test images.
2. Under translation, all three learned models lose most of their accuracy. For SVC, mean accuracy is 15.83%; clean-fitted temperature scaling **worsens** NLL (2.5601 → 5.8288) and top-label ECE (0.2565 → 0.5729). Under occlusion, scaling can improve or worsen NLL depending on model. There is no universal calibration benefit under shift.
3. The clean-coverage threshold rejects almost all translated SVC/random forest images, but conditional error among the few accepted examples can still be high. The combined corruption produces zero coverage for those two model families in all five splits. Reporting the low accepted count is essential; abstention is not a prediction-quality claim.
4. On the first fixed split, SVC with temperature scaling shows translation-minus-clean accuracy **error** of +0.8278, paired percentile range [0.7861, 0.8667], and mean NLL difference +4.4865, range [4.1634, 4.8077]. These illustrative paired intervals are not independent-cohort significance tests.
5. Low ECE can coexist with low accuracy: the prior's clean average ECE of 0.0014 is compatible with accuracy 10.11%, and its coverage is 1.0 because every probability vector is tied. Calibration cannot substitute for discrimination or decision utility.

## Reproduce and independently check

Reference: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3, threadpoolctl 3.6.0; only CPU, one numerical-library thread. No credentials, provider APIs, model downloads or GPU required. For an isolated virtual environment:

```sh
python -m venv .venv
# Activate .venv for your platform, then:
python -m pip install -r requirements-research.txt
python -m unittest test_digits_benchmark -v
python verify_digits.py
python digits_benchmark.py --output reproduced_digits.json
# Optional row-level artifact (63,000 JSON Lines rows):
python digits_benchmark.py --output reproduced_digits.json --predictions-jsonl digit_predictions.jsonl
```

`verify_digits.py` recomputes all metrics, split manifests and paired bounds; exact metadata/counts and numeric comparisons (absolute tolerance 2e-5, relative 2e-4) accommodate ordinary CPU floating-point differences. If the verifier fails, inspect the discrepancy; do not regenerate the committed reference as a way to mask a failed reproduction. The existing basic suite can remain standard-library-only, skipping this optional test module when its dependencies are absent. A dedicated CPU workflow runs this experiment and regression tests with pinned dependencies.

Nine targeted regression tests cover dataset fingerprints, stratified/disjoint split, corruption label independence by interface, invalid probabilities, exact metric checks, ties, calibration, threshold and paired resampling. A separate local rerun compared all 175 cells and the paired bounds to the reference. The report records the actual reference run, not frontier or LLM results.

## Limitations and follow-up

This is a small, known, low-resolution image-classification dataset. Its writer identities are not available, the original official test set is repurposed, and shifts are synthetic image transforms rather than independently collected populations. Severe transformations may destroy label-defining strokes. Splits reuse observations, and all statistical intervals are descriptive conditional checks. There was no hyperparameter search, model pretraining, LLM or frontier-model execution, no cross-device latency comparison and no evidence of universal superiority. The next registered experiment should use a larger independent real-world test set, writer-level or source-level grouping if available, pre-registered correction and paired comparisons against stronger modern architectures, with known data/model provenance. No actual model run should be inferred from an adapter or planning document.
