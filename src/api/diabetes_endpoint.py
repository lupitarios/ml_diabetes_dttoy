import os
import pickle
from fastapi import FastAPI
from pydantic import BaseModel

# Get the folder where the current script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Go to the model folder relative to this file
MODEL_PATH = os.path.join(BASE_DIR, "..", "model\\artifacts", "diabetes_model.pkl")
# Normalize the path for Linux
MODEL_PATH = os.path.normpath(MODEL_PATH)
print("Model path: ", MODEL_PATH)

# Load the pickle model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
    print("Model loaded successfully Type")

app = FastAPI()

class DiabetesFeatures(BaseModel):
        age: float
        sex: int
        bmi: float
        bp: float
        s1: float
        s2: float
        s3: float
        s4: float
        s5: float
        s6: float

# Endpoint prediction
@app.post('/predict')
def predict_diabetes(data: DiabetesFeatures):
    # FastAPI gives us an DiabetesFeatures instance with validated fields
    features = [[
        data.age,
        data.sex,
        data.bmi,
        data.bp,
        data.s1,
        data.s2,
        data.s3,
        data.s4,
        data.s5,
        data.s6
    ]]

    print("Features for prediction: ", features)
    print("Feature type: ", type(features))

    pred = model.predict(features)[0]
    print("Prediction type: ", type(pred))

    # Return the result as JSON
    return {'prediction': float(pred)}

# To run the FastAPI app, use the command:
# uvicorn src.api.diabetes_endpoint:app --reload
# This will start the server and you can access the API at http://127.0.0.1:8000/predict