from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# Load trained model
model = joblib.load("models/loan_model.pkl")


class LoanRequest(BaseModel):
    age: int
    income: float
    credit_score: int


@app.get("/")
def home():
    return {"message": "Loan Prediction API is running"}


@app.post("/predict")
def predict(data: LoanRequest):

    input_data = np.array([[data.age, data.income, data.credit_score]])

    prediction = model.predict(input_data)[0]

    result = "Approved" if prediction == 1 else "Rejected"

    return {"Loan Status": result}
