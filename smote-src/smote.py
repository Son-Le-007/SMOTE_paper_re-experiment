import numpy as np
from sklearn.neighbors import NearestNeighbors


def smote(X, y, minority_class, N=100, k=5, random_state=None):
    """
    Generate synthetic minority samples using the SMOTE algorithm.
    """

    rng = np.random.default_rng(random_state)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    # Extract all minority samples
    minority_indices = np.where(y == minority_class)[0]
    Sample = X[minority_indices].copy()

    T = len(Sample)

    if T <= k:
        raise ValueError(
            f"Not enough minority samples for SMOTE: "
            f"found {T}, but k={k} requires at least {k + 1} samples."
        )
    if N <= 0:
        raise ValueError("N must be greater than 0.")

    if N >= 100 and N % 100 != 0:
        raise ValueError(
            "For N >= 100, N must be an integer multiple of 100."
        )

    # Select source samples when N < 100
    source_indices = np.arange(T)

    if N < 100:
        rng.shuffle(source_indices)
        T = int((N / 100) * T)
        source_indices = source_indices[:T]
        N = 100

    # Number of synthetic samples per source sample
    N = int(N / 100)

    if N == 0 or T == 0:
        return X.copy(), y.copy()

    # Compute k nearest neighbors using all minority samples
    neighbors = NearestNeighbors(n_neighbors=k + 1)
    neighbors.fit(Sample)

    _, indices = neighbors.kneighbors(Sample)

    # Remove the current sample by index
    nnarray = np.empty((len(Sample), k), dtype=int)

    for i, row in enumerate(indices):
        row = row[row != i]
        nnarray[i] = row[:k]

    Synthetic = []

    # Generate synthetic samples
    for i in source_indices:
        for _ in range(N):

            nn = rng.integers(0, k)
            neighbor = Sample[nnarray[i, nn]]

            dif = neighbor - Sample[i]
            gap = rng.random()

            synthetic_sample = Sample[i] + gap * dif
            Synthetic.append(synthetic_sample)

    Synthetic = np.asarray(Synthetic)

    synthetic_labels = np.full(
        len(Synthetic), minority_class, dtype=y.dtype
    )

    X_resampled = np.vstack([X, Synthetic])
    y_resampled = np.concatenate([y, synthetic_labels])

    return X_resampled, y_resampled
