import json
import os
from pathlib import Path

import joblib
import pandas as pd

model = None


def init():
    global model
    model_dir = Path(os.getenv("AZUREML_MODEL_DIR", "."))
    model_path = model_dir / "model.pkl"

    # In some deployments Azure ML mounts model files one level deeper.
    if not model_path.exists():
        matches = list(model_dir.rglob("model.pkl"))
        if not matches:
            raise FileNotFoundError(f"model.pkl not found under {model_dir}")
        model_path = matches[0]

    model = joblib.load(model_path)


def run(raw_data):
    try:
        data = json.loads(raw_data)

        # Accept either {"data": [{...}]} or a direct list [{...}]
        records = data.get("data", data)
        input_df = pd.DataFrame(records)

        if "customer_id" in input_df.columns:
            input_df = input_df.drop(columns=["customer_id"])

        predictions = model.predict(input_df)
        probabilities = model.predict_proba(input_df)[:, 1]

        result = []
        for pred, prob in zip(predictions, probabilities):
            result.append({
                "churn_prediction": "Yes" if int(pred) == 1 else "No",
                "churn_probability": round(float(prob), 4)
            })

        return result

    except Exception as e:
        return {"error": str(e)}
