# SMOTE Paper Re-experiment

Re-implementation of the core C4.5 experiment from:

**Chawla et al. (2002).** *SMOTE: Synthetic Minority Over-sampling Technique.*

The project investigates the effect of combining SMOTE oversampling with majority-class undersampling on imbalanced classification.

## 1. Experimental Setup

The implementation reproduces the paper's C4.5 experiment using the following setup:

| Component | Configuration |
|---|---|
| Classifier | Weka J48 (C4.5-family decision tree) |
| Cross-validation | 10-fold Stratified Cross-Validation |
| SMOTE | k = 5 nearest neighbors |
| Oversampling | 100% to 500% |
| Undersampling | 5% to 2000% |
| Evaluation metrics | True Positive Rate (TPR), False Positive Rate (FPR) |
| ROC analysis | ROC curves and trapezoidal AUC |

The datasets and experiment parameters are configured in `experiment_config.json`.

### Configuration

The configuration file controls:

- **Dataset:** Dataset name, OpenML ID, target column, and minority-class label.
- **Classifier:** Classification algorithm.
- **Cross-validation:** Number of folds.
- **SMOTE:** Oversampling percentages and number of nearest neighbors (`k`).
- **Undersampling:** Majority-class undersampling percentages.
- **Random seed:** Controls randomized operations for reproducibility.

Labels are encoded as:
- `0`: Majority class
- `1`: Minority class

SMOTE and undersampling are applied only to each training fold. Test folds remain unchanged.

## 2. Differences from the Original Paper

This project reproduces the core C4.5 experiment rather than the entire experimental study.

| Aspect | Original Paper | This Implementation |
|---|---|---|
| Classifier | C4.5 Release 8 | Weka J48, a C4.5-family implementation |
| Experimental scope | C4.5, Ripper, and Naive Bayes experiments | C4.5 experiment only |
| Cross-validation | 10-fold CV | 10-fold Stratified CV with shuffling |
| Random seed | Not specified | Configurable random seed |
| SMOTE | k = 5 | k = 5 |
| Undersampling levels | Paper-defined levels; Mammography uses a range of 5%–2000% | Configurable levels, using selected values from the paper's general levels |
| ROC convex hull | Graham's algorithm | Upper convex hull implementation |
| AUC | Trapezoidal rule | Trapezoidal rule |

Additional implementation details:

- The same cross-validation folds are reused across all experiment configurations to ensure fair comparisons.
- Mean TPR and FPR are calculated across the 10 folds.
- The original dataset's operating point is included in each ROC curve.
- The implementation does not reproduce the paper's Ripper and Naive Bayes experiments.

These differences should be considered when comparing the reproduced results with the original paper.

## 3. Project Structure

```text
SMOTE_paper_re-experiment/
├── dataset/
├── scripts/
│   ├── dataset.py
│   ├── preprocess.py
│   ├── evaluation.py
│   └── visualization.py
├── smote-src/
│   └── smote.py
├── experiment_config.json
├── run_experiment.py
├── results/
└── pyproject.toml
```

## 4. How to Run

Install dependencies and run the experiment:

```bash
uv sync
uv run run_experiment.py
```

The first run downloads the configured dataset from OpenML if it is not already cached.

## 5. Outputs

After execution, results are saved in the `results/` directory:

- `experiment_config.json`: Copy of the configuration used for the run.
- `metrics.csv`: TPR and FPR for each experiment configuration.
- `figures/`: Generated ROC curves and AUC summary.

## 6. Reproducibility

To reproduce an experiment:

1. Use the same `experiment_config.json`.
2. Use the same dataset and cached data.
3. Keep the same random seed.
4. Run the commands described above.

Note that results may differ from the original paper because of differences in classifier implementation, cross-validation procedure, and experimental scope.