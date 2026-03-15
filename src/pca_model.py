from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class PCAModel:
    """
    PCA (Eigenfaces) implemented manually using NumPy.

    Expected input faces matrix shape:
      faces_matrix: (pixels, n_images)

    PCA steps:
      1) Compute mean face
      2) Center data by subtracting mean
      3) Compute surrogate covariance matrix L = A^T A (n x n)
      4) Solve eigenproblem for L
      5) Map eigenvectors back to pixel space to form eigenfaces
      6) Keep top-k eigenfaces
      7) Project faces onto eigenfaces to get feature vectors
    """

    k: int
    mean_face: Optional[np.ndarray] = None  # (pixels, 1)
    eigenfaces: Optional[np.ndarray] = None  # (pixels, k)
    eigenvalues: Optional[np.ndarray] = None  # (k,)
    img_shape: Optional[Tuple[int, int]] = None  # (h, w) for visualization

    def fit(self, faces_matrix: np.ndarray, img_shape: Optional[Tuple[int, int]] = None) -> "PCAModel":
        if faces_matrix.ndim != 2:
            raise ValueError("faces_matrix must be 2D with shape (pixels, n_images)")

        pixels, n = faces_matrix.shape
        if n < 2:
            raise ValueError("Need at least 2 images to compute PCA.")

        k = int(self.k)
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        k = min(k, n - 1)
        self.k = k
        self.img_shape = img_shape

        X = faces_matrix.astype(np.float64, copy=False)  # (pixels, n)
        mean_face = np.mean(X, axis=1, keepdims=True)  # (pixels, 1)
        A = X - mean_face  # centered (pixels, n)

        # Surrogate covariance in sample space: L = A^T A / n  (n x n)
        # This is much smaller than the pixel-space covariance when pixels >> n.
        L = (A.T @ A) / float(n)

        # L is symmetric PSD, so eigh is stable and returns ascending eigenvalues.
        eigvals, eigvecs = np.linalg.eigh(L)  # eigvecs: (n, n)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        # Keep only components with non-trivial eigenvalues.
        eps = 1e-12
        valid = eigvals > eps
        eigvals = eigvals[valid]
        eigvecs = eigvecs[:, valid]
        if eigvals.size == 0:
            raise ValueError("All eigenvalues are ~0; PCA cannot be computed for this dataset.")

        k = min(self.k, eigvals.size)
        eigvals_k = eigvals[:k]
        eigvecs_k = eigvecs[:, :k]  # (n, k)

        # Map eigenvectors back to pixel space to obtain eigenfaces:
        # u_i = A v_i / sqrt(lambda_i)
        eigenfaces = A @ (eigvecs_k / np.sqrt(eigvals_k.reshape(1, -1)))  # (pixels, k)

        # Normalize eigenfaces to unit length.
        norms = np.linalg.norm(eigenfaces, axis=0, keepdims=True) + 1e-12
        eigenfaces = eigenfaces / norms

        self.mean_face = mean_face
        self.eigenfaces = eigenfaces
        self.eigenvalues = eigvals_k
        return self

    def transform(self, faces_matrix: np.ndarray) -> np.ndarray:
        """
        Project faces to PCA feature space.

        Input:
          faces_matrix: (pixels, n_images)
        Output:
          features: (n_images, k)
        """
        if self.mean_face is None or self.eigenfaces is None:
            raise RuntimeError("PCAModel is not fitted. Call fit() first.")

        X = faces_matrix.astype(np.float64, copy=False)
        A = X - self.mean_face  # (pixels, n)
        feats = self.eigenfaces.T @ A  # (k, n)
        return feats.T  # (n, k)

    def fit_transform(self, faces_matrix: np.ndarray, img_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
        self.fit(faces_matrix, img_shape=img_shape)
        return self.transform(faces_matrix)

