import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="Churn Predictor API")

model = None


@app.on_event("startup")
def load_model():
    global model
    with open("notebooks/churn_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully")


class CustomerData(BaseModel):
    age: int
    monthly_charges: float
    tenure_months: int
    num_products: int
    has_complained: int


class PredictionResponse(BaseModel):
    churned: bool
    probability: float
    message: str


@app.get("/")
def root():
    return {"message": "Churn Predictor API is running"}


@app.post("/predict")
def predict(customer: CustomerData) -> PredictionResponse:
    features = np.array([[
        customer.age,
        customer.monthly_charges,
        customer.tenure_months,
        customer.num_products,
        customer.has_complained,
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return PredictionResponse(
        churned=bool(prediction),
        probability=round(float(probability), 3),
        message="High churn risk" if prediction else "Low churn risk",
    )