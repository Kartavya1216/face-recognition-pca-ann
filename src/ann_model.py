from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.neural_network import MLPClassifier


@dataclass
class ANNModel:
    hidden_layer_sizes: tuple = (100,)
    activation: str = "relu"
    max_iter: int = 500
    random_state: int = 42

    clf: Optional[MLPClassifier] = None

    def train(self, X: np.ndarray, y: np.ndarray) -> "ANNModel":
        self.clf = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.clf.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("ANNModel is not trained. Call train() first.")
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("ANNModel is not trained. Call train() first.")
        return self.clf.predict_proba(X)

