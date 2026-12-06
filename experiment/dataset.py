from pathlib import Path
import openml

dataset = openml.datasets.get_dataset(310)
X, y, _, _ = dataset.get_data(
    target="class",
    dataset_format="dataframe"
)

print("Shape:", X.shape)
print("Missing values:\n", X.isna().sum())
print("Data types:\n", X.dtypes)
print("Class distribution:\n", y.value_counts())
print("Duplicates:", X.assign(label=y).duplicated().sum())
print("Feature statistics:\n", X.describe())

output_dir = Path("dataset")
output_dir.mkdir(parents=True, exist_ok=True)
X.assign(class_=y).to_csv(output_dir / f"{dataset.name}.csv", index=False)