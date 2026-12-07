import json
import shutil
from pathlib import Path

from scripts.dataset import get_dataset
from scripts.preprocess import preprocess_dataset
from scripts.evaluation import run_experiments
from scripts.visualization import plot_results


ROOT = Path(__file__).resolve().parent


def main():
    config_path = ROOT / "experiment_config.json"

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    # Prepare output directory and preserve experiment configuration.
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, results_dir / "experiment_config.json")

    # Load and preprocess dataset.
    df = get_dataset(config)
    X, y = preprocess_dataset(df, config)

    # Run experiments.
    results = run_experiments(X, y, config)

    if results.empty:
        raise ValueError("No experiment results were generated.")

    # Save metrics.
    results.to_csv(results_dir / "metrics.csv", index=False)

    # Generate figures and AUC summary.
    plot_results(results, results_dir / "figures")

    print("\nExperiment completed.")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()
