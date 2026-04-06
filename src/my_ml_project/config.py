from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Configuration for the ML model."""
    n_estimators: int = 100
    random_state: int = 42
    test_size: float = 0.2


@dataclass
class DataConfig:
    """Configuration for data loading."""
    filepath: str = "notebooks/sample_data.csv"
    target_column: str = "target"


@dataclass
class TrainingResult:
    """Holds the result of a training run."""
    accuracy: float
    n_samples: int
    n_features: int
    model_config: ModelConfig = field(default_factory=ModelConfig)

    def summary(self) -> str:
        """Print a human readable summary."""
        return (
            f"Accuracy:   {self.accuracy:.2%}\n"
            f"Samples:    {self.n_samples}\n"
            f"Features:   {self.n_features}\n"
            f"Estimators: {self.model_config.n_estimators}"
        )
