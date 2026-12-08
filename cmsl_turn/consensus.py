"""Construct local trajectory prototypes and align them at a fixed tree cut."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist


def local_prototypes(X: np.ndarray, local_codes: np.ndarray, codebook_size: int) -> np.ndarray:
    """Average observed training and validation steps within each local code."""
    X = np.asarray(X, dtype=np.float32)
    local_codes = np.asarray(local_codes)
    prototypes = np.zeros((codebook_size, *X.shape[1:]), dtype=np.float32)
    for code in range(codebook_size):
        members = X[local_codes == code]
        if len(members):
            prototypes[code] = members.mean(axis=0)
    return prototypes


def align_prototypes(prototypes: np.ndarray, n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based local-to-consensus codes and equal-weight cluster centroids.

    Concatenate the nonzero local prototypes in fold, then local-code order.
    The frozen study uses n_states=5 and displays codes 0–4 as C1–C5.
    """
    flat = prototypes.reshape(len(prototypes), -1)
    tree = linkage(pdist(flat, metric="cosine"), method="average")
    labels = fcluster(tree, t=n_states, criterion="maxclust") - 1
    _, local_to_consensus = np.unique(labels, return_inverse=True)
    centroids = np.stack([flat[labels == label].mean(axis=0) for label in np.unique(labels)])
    return local_to_consensus, centroids.reshape(-1, *prototypes.shape[1:])
