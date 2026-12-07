from pathlib import Path
import json

import pandas as pd
import openml


ROOT = Path(__file__).resolve().parents[1]


def get_dataset(config):
    dataset_dir = ROOT / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    dataset_config = config["dataset"]

    name = dataset_config["name"].lower()
    dataset_id = dataset_config["openml_id"]
    target = dataset_config["target"]

    csv_path = dataset_dir / f"{name}.csv"
    metadata_path = dataset_dir / f"{name}_metadata.json"

    # Check whether the cached dataset matches the configuration.
    expected_metadata = {
        "openml_id": dataset_id,
        "target": target
    }

    use_cache = False

    if csv_path.exists() and metadata_path.exists():
        with open(metadata_path, "r") as f:
            cached_metadata = json.load(f)

        use_cache = cached_metadata == expected_metadata

    if use_cache:
        df = pd.read_csv(csv_path)

    else:
        dataset = openml.datasets.get_dataset(dataset_id)

        X, y, _, _ = dataset.get_data(
            target=target,
            dataset_format="dataframe"
        )

        df = X.copy()
        df[target] = y.to_numpy()

        df.to_csv(csv_path, index=False)

        with open(metadata_path, "w") as f:
            json.dump(expected_metadata, f, indent=4)

    print(f"Dataset: {csv_path}")
    print(f"Shape: {df.shape}")

    return df
