from fastapi import FastAPI
import joblib
import pandas as pd

from src.dataclean import clean_data

app = FastAPI(
    title="Paddy Clustering API",
    version="1.0.0"
)

# Load once when the application starts
preprocessor = joblib.load("model/preprocessor.pkl")
model = joblib.load("model/cluster_model.pkl")


@app.get("/")
def home():
    return {"message": "Paddy Clustering API is running"}


@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    df = clean_data(df)

    X = preprocessor.transform(df)

    cluster = int(model.predict(X)[0])

    cluster_descriptions = {
    0: "Moderate Climate Farming Pattern",
    1: "High Humidity Farming Pattern",
    2: "Warm & Windy Farming Pattern"
    }

    return {
        "cluster": cluster,
        "description": cluster_descriptions[cluster]
    }