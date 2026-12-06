
import numpy as np
from sklearn.neighbors import NearestNeighbors


def smote(X, y, minority_class, N=100, k=5, random_state=None):
    """
    Generate synthetic minority samples using the SMOTE algorithm.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Original feature matrix.
    y : array-like, shape (n_samples,)
        Original labels.
    minority_class : int
        Label of the minority class.
    N : int
        Amount of SMOTE in percentage (e.g. 100, 200, 400).
    k : int
        Number of nearest neighbors.
    random_state : int or None
        Random seed for reproducibility.

    Returns
    -------
    X_resampled, y_resampled
        Original data combined with synthetic minority samples.
    """

    rng = np.random.default_rng(random_state)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    # Extract minority class samples
    minority_indices = np.where(y == minority_class)[0]
    Sample = X[minority_indices].copy()

    T = len(Sample)

    if T <= k:
        raise ValueError("Number of minority samples must be greater than k.")

    if N <= 0:
        raise ValueError("N must be greater than 0.")

    # If N < 100, randomize minority samples
    if N < 100:
        rng.shuffle(Sample)
        T = int((N / 100) * T)
        Sample = Sample[:T]
        N = 100

    # Number of synthetic samples per selected minority sample
    N = int(N / 100)

    if N == 0:
        return X.copy(), y.copy()

    # Compute k nearest neighbors for minority samples only
    neighbors = NearestNeighbors(n_neighbors=k + 1)
    neighbors.fit(Sample)

    nnarray = neighbors.kneighbors(Sample, return_distance=False)[:, 1:]

    Synthetic = []

    # Generate synthetic samples
    for i in range(T):
        for _ in range(N):

            # Choose a random nearest neighbor
            nn = rng.integers(0, k)
            neighbor = Sample[nnarray[i, nn]]

            synthetic_sample = np.empty(X.shape[1])

            for attr in range(X.shape[1]):
                dif = neighbor[attr] - Sample[i, attr]
                gap = rng.random()

                synthetic_sample[attr] = Sample[i, attr] + gap * dif

            Synthetic.append(synthetic_sample)

    Synthetic = np.asarray(Synthetic)

    # Assign minority label to synthetic samples
    synthetic_labels = np.full(len(Synthetic), minority_class, dtype=y.dtype)

    # Combine original and synthetic samples
    X_resampled = np.vstack([X, Synthetic])
    y_resampled = np.concatenate([y, synthetic_labels])

    return X_resampled, y_resampled
