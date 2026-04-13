from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    n_estimators: int = 100
    random_state: int = 42
    test_size: float = 0.2


@dataclass
class DataConfig:
    filepath: str = "notebooks/churn_data.csv"
    target_column: str = "churned"


@dataclass
class TrainingResult:
    accuracy: float
    n_samples: int
    n_features: int
    feature_names: list
    model_config: ModelConfig = field(default_factory=ModelConfig)

    def summary(self) -> str:
        return (
            f"Accuracy:   {self.accuracy:.2%}\n"
            f"Samples:    {self.n_samples}\n"
            f"Features:   {self.n_features}\n"
            f"Feature names: {self.feature_names}\n"
            f"Estimators: {self.model_config.n_estimators}"
        )