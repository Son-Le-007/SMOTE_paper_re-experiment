import numpy as np


def preprocess_dataset(df, config):
    target = config["dataset"]["target"]
    minority_class = config["dataset"]["minority_class"]

    # Check target column
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    # Extract features and labels
    X = df.drop(columns=[target]).to_numpy(dtype=float)
    raw_y = df[target].to_numpy()

    # Check missing and invalid values
    if not np.isfinite(X).all():
        raise ValueError("Features contain NaN or infinite values.")

    # if not np.isin(raw_y, [-1, 1]).all():
    #     raise ValueError("Unexpected class labels in dataset.")

    # if minority_class != 1:
    #     raise ValueError("Unexpected minority class configuration.")

    # Convert labels: -1 -> 0, +1 -> 1
    y = (raw_y == minority_class).astype(int)

    print(f"X shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y)}")

    return X, y
