import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix

from weka.core import jvm
from weka.core.dataset import Attribute, Instance, Instances
from weka.classifiers import Classifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "smote-src"))
from smote import smote


def undersample(X, y, percentage, reference_minority_count, random_state):
    rng = np.random.default_rng(random_state)

    minority_idx = np.where(y == 1)[0]
    majority_idx = np.where(y == 0)[0]

    # Use the minority count before SMOTE as the reference.
    target_majority = int(reference_minority_count * 100 / percentage)
    target_majority = min(target_majority, len(majority_idx))
    target_majority = max(target_majority, 1)

    selected_majority = rng.choice(
        majority_idx,
        size=target_majority,
        replace=False
    )

    selected = np.concatenate([minority_idx, selected_majority])
    rng.shuffle(selected)

    return X[selected], y[selected]


def create_weka_instances(X, y=None):
    attributes = [
        Attribute.create_numeric(f"attr{i}")
        for i in range(X.shape[1])
    ]
    attributes.append(Attribute.create_nominal("class", ["0", "1"]))

    data = Instances.create_instances("mammography", attributes, len(X))
    data.class_is_last()

    for i, row in enumerate(X):
        values = list(map(float, row))

        if y is not None:
            values.append(float(y[i]))
        else:
            values.append(Instance.missing_value())

        data.add_instance(Instance.create_instance(values))

    return data


def evaluate_configuration(
    X,
    y,
    smote_percentage,
    undersampling_percentage,
    config,
    folds
):
    fold_tpr = []
    fold_fpr = []

    seed = config["random_seed"]
    k = config["smote"]["k"]

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        fold_seed = seed + fold_idx

        # Store the original minority count before SMOTE.
        reference_minority_count = np.sum(y_train == 1)

        if smote_percentage > 0:
            X_train, y_train = smote(
                X_train,
                y_train,
                minority_class=1,
                N=smote_percentage,
                k=k,
                random_state=fold_seed
            )

        X_train, y_train = undersample(
            X_train,
            y_train,
            percentage=undersampling_percentage,
            reference_minority_count=reference_minority_count,
            random_state=fold_seed
        )

        train_data = create_weka_instances(X_train, y_train)
        test_data = create_weka_instances(X_test, y_test)

        classifier = Classifier(
            classname="weka.classifiers.trees.J48"
        )
        classifier.build_classifier(train_data)

        predictions = np.array([
            int(classifier.classify_instance(instance))
            for instance in test_data
        ])

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        tpr = tp / (tp + fn) if tp + fn else 0
        fpr = fp / (fp + tn) if fp + tn else 0

        fold_tpr.append(tpr)
        fold_fpr.append(fpr)

    return {
        "TPR": np.mean(fold_tpr),
        "FPR": np.mean(fold_fpr)
    }


def evaluate_raw_configuration(X, y, config, folds):
    """Evaluate the original dataset without SMOTE or undersampling."""
    fold_tpr = []
    fold_fpr = []

    for train_idx, test_idx in folds:
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        train_data = create_weka_instances(X_train, y_train)
        test_data = create_weka_instances(X_test, y_test)

        classifier = Classifier(
            classname="weka.classifiers.trees.J48"
        )
        classifier.build_classifier(train_data)

        predictions = np.array([
            int(classifier.classify_instance(instance))
            for instance in test_data
        ])

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        tpr = tp / (tp + fn) if tp + fn else 0
        fpr = fp / (fp + tn) if fp + tn else 0

        fold_tpr.append(tpr)
        fold_fpr.append(fpr)

    return {
        "TPR": np.mean(fold_tpr),
        "FPR": np.mean(fold_fpr)
    }


def run_experiments(X, y, config):
    if config["classifier"]["name"] != "weka_j48":
        raise ValueError("Unsupported classifier.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be encoded as 0 and 1.")
    
    if np.sum(y == 1) >= np.sum(y == 0):
        raise ValueError("Class 1 must be the minority class.")

    if any(p <= 0 for p in config["undersampling_percentages"]):
        raise ValueError("Undersampling percentages must be positive.")
    
    if any(p <= 0 for p in config["smote"]["percentages"]):
        raise ValueError("SMOTE percentages must be positive.")

    cv = config["cross_validation"]

    splitter = StratifiedKFold(
        n_splits=cv["n_splits"],
        shuffle=True,
        random_state=config["random_seed"]
    )

    folds = list(splitter.split(X, y))

    smote_levels = [0] + config["smote"]["percentages"]
    undersampling_levels = config["undersampling_percentages"]

    results = []

    jvm.start()

    try:
        # Evaluate the raw dataset once.
        raw_metrics = evaluate_raw_configuration(
            X, y, config, folds
        )

        # Add the same raw point to the beginning of every ROC curve.
        for smote_pct in smote_levels:
            results.append({
                "smote_percentage": smote_pct,
                "undersampling_percentage": 0,
                **raw_metrics
            })

        total = len(smote_levels) * len(undersampling_levels)
        completed = 0

        for smote_pct in smote_levels:
            for under_pct in undersampling_levels:
                metrics = evaluate_configuration(
                    X,
                    y,
                    smote_pct,
                    under_pct,
                    config,
                    folds
                )

                results.append({
                    "smote_percentage": smote_pct,
                    "undersampling_percentage": under_pct,
                    **metrics
                })

                completed += 1
                print(f"Progress: {completed}/{total}")

    finally:
        jvm.stop()

    return pd.DataFrame(results)
