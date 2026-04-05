from my_ml_project.data import load_csv, split_features_target
from my_ml_project.model import train_model


def main():
    print("Loading data...")
    df = load_csv("notebooks/sample_data.csv")

    X, y = split_features_target(df, target_column="target")

    print("Training model...")
    model, accuracy = train_model(X, y)

    print(f"Done. Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()