import json
from pathlib import Path

from src.data_utils import load_data
from src.model_utils import save_model, train_model


def main():
    df = load_data("data/customer_churn_sample.csv")
    model, metrics = train_model(df)
    save_model(model, "models/churn_model.joblib")

    Path("models").mkdir(exist_ok=True)
    Path("models/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
