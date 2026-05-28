# ML Customer Churn Predictor

An end-to-end **Machine Learning project** that predicts whether a customer is likely to churn.

It includes:

- Sample dataset
- Data preprocessing
- Model training
- Evaluation metrics
- Saved model artifact
- FastAPI prediction API
- Streamlit frontend
- Tests
- Dockerfile

## ML problem

Binary classification:

```text
Input: customer usage + billing features
Output: churn risk: 0 = not churned, 1 = churned
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train model

```bash
python train.py
```

This creates:

```text
models/churn_model.joblib
models/metrics.json
```

## Run API

```bash
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Example API input

```json
{
  "tenure_months": 8,
  "monthly_charges": 79.5,
  "total_charges": 650.0,
  "support_calls": 5,
  "contract_type": "month-to-month",
  "internet_service": "fiber",
  "payment_method": "electronic-check"
}
```

## Run Streamlit UI

```bash
streamlit run streamlit_app.py
```

## Tests

```bash
pytest -q
```
