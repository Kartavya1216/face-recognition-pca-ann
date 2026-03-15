import argparse
import os
import pickle
from typing import Optional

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


def train_one(
    dataset_dir: str,
    results_dir: str,
    k: int,
    test_size: float = 0.4,
    random_state: int = 42,
    img_size=(100, 100),
):
    os.makedirs(results_dir, exist_ok=True)

    faces_matrix, labels_str, _, _ = load_dataset(dataset_dir, img_size=img_size)
    X_samples = faces_matrix.T

    le = LabelEncoder()
    y = le.fit_transform(labels_str)

    stratify: Optional[np.ndarray] = y if _can_stratify(y) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_samples,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    faces_train = X_train.T
    faces_test = X_test.T

    pca = PCAModel(k=k).fit(faces_train, img_shape=img_size)

    X_train_pca = pca.transform(faces_train)
    X_test_pca = pca.transform(faces_test)

    ann = ANNModel().train(X_train_pca, y_train)

    y_pred = ann.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)

    print(f"Training PCA with k = {pca.k}")
    print(f"Accuracy = {acc:.4f}")

    # SAVE TRAIN FEATURES FOR DISTANCE CHECK
    model_bundle = {
        "pca": pca,
        "ann": ann,
        "label_encoder": le,
        "train_features": X_train_pca,
        "img_size": img_size,
        "distance_threshold": 3.0,
    }

    model_path = os.path.join(results_dir, f"model_k{pca.k}.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model_bundle, f)

    print(f"Saved trained model to: {model_path}")

    return model_path


def main():
    parser = argparse.ArgumentParser(description="Train PCA (Eigenfaces) + ANN face recognizer.")
    parser.add_argument("--dataset_dir", type=str, default=_default_dataset_dir())
    parser.add_argument("--results_dir", type=str, default=_default_results_dir())
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--test_size", type=float, default=0.4)
    parser.add_argument("--random_state", type=int, default=42)

    args = parser.parse_args()

    train_one(
        dataset_dir=args.dataset_dir,
        results_dir=args.results_dir,
        k=args.k,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()