import pickle
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


class MLClassifier:

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = None
        self.accuracy = None

    def train(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> None:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=self.random_state)
        self.model = RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state)
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, predictions)

    def predict(self, X: pd.DataFrame) -> list:
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call train() first.")
        return self.model.predict(X).tolist()

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call train() first.")
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {path}")