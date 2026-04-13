from my_ml_project.classifier import MLClassifier
from my_ml_project.config import DataConfig, ModelConfig, TrainingResult
from my_ml_project.data import load_csv, split_features_target


def main():
    data_config = DataConfig()
    model_config = ModelConfig(n_estimators=200)

    print("Loading churn data...")
    df = load_csv(data_config.filepath)
    X, y = split_features_target(df, target_column=data_config.target_column)

    print("Training churn model...")
    classifier = MLClassifier(
        n_estimators=model_config.n_estimators,
        random_state=model_config.random_state,
    )
    classifier.train(X, y, test_size=model_config.test_size)
    classifier.save("notebooks/churn_model.pkl")

    result = TrainingResult(
        accuracy=classifier.accuracy,
        n_samples=len(df),
        n_features=len(X.columns),
        feature_names=list(X.columns),
        model_config=model_config,
    )
    print(result.summary())


if __name__ == "__main__":
    main()