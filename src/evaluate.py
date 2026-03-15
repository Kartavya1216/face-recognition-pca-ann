import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ann_model import ANNModel
from dataset_loader import load_dataset
from pca_model import PCAModel


def _default_dataset_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))


def _default_results_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))


def _can_stratify(y: np.ndarray) -> bool:
    _, counts = np.unique(y, return_counts=True)
    return bool(np.all(counts >= 2))


def evaluate_k_sweep(
    dataset_dir: str,
    results_dir: str,
    k_values=(10, 20, 30, 40, 50),
    test_size: float = 0.4,
    random_state: int = 42,
    img_size=(100, 100),
) -> tuple[list[int], list[float]]:
    os.makedirs(results_dir, exist_ok=True)

    faces_matrix, labels_str, _, _ = load_dataset(dataset_dir, img_size=img_size)
    X_samples = faces_matrix.T  # (n_images, pixels)

    le = LabelEncoder()
    y = le.fit_transform(labels_str)

    stratify = y if _can_stratify(y) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_samples,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    faces_train = X_train.T
    faces_test = X_test.T

    ks_used: list[int] = []
    accuracies: list[float] = []

    for k in k_values:
        pca = PCAModel(k=int(k)).fit(faces_train, img_shape=img_size)
        X_train_pca = pca.transform(faces_train)
        X_test_pca = pca.transform(faces_test)

        ann = ANNModel().train(X_train_pca, y_train)
        y_pred = ann.predict(X_test_pca)
        acc = float(accuracy_score(y_test, y_pred))

        print(f"Training PCA with k = {pca.k}")
        print(f"Accuracy = {acc:.4f}\n")

        ks_used.append(int(pca.k))
        accuracies.append(acc)

    # Plot accuracy vs k
    plt.figure(figsize=(8, 5))
    plt.plot(ks_used, accuracies, marker="o")
    plt.title("Accuracy vs Number of PCA Components (k)")
    plt.xlabel("k (number of eigenfaces)")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    out_path = os.path.join(results_dir, "accuracy_vs_k.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"Saved plot to: {out_path}")
    return ks_used, accuracies


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PCA+ANN accuracy for different k values.")
    parser.add_argument("--dataset_dir", type=str, default=_default_dataset_dir(), help="Path to dataset/ directory.")
    parser.add_argument("--results_dir", type=str, default=_default_results_dir(), help="Path to results/ directory.")
    parser.add_argument("--k_values", type=str, default="10,20,30,40,50", help="Comma-separated k values.")
    parser.add_argument("--test_size", type=float, default=0.4, help="Test split ratio (default 0.4).")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    k_values = tuple(int(x.strip()) for x in args.k_values.split(",") if x.strip())
    evaluate_k_sweep(
        dataset_dir=args.dataset_dir,
        results_dir=args.results_dir,
        k_values=k_values,
        test_size=args.test_size,
        random_state=args.random_state,
        img_size=(100, 100),
    )


if __name__ == "__main__":
    main()

