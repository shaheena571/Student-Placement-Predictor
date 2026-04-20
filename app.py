from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([
        float(data["cgpa"]),
        int(data["internships"]),
        int(data["skills"]),
        int(data["projects"])
    ]).reshape(1, -1)

    prob = model.predict_proba(features)[0][1]

    importance = model.feature_importances_

    suggestions = []
    if data["cgpa"] < 7:
        suggestions.append("Increase CGPA")
    if data["internships"] < 2:
        suggestions.append("Do more internships")
    if data["skills"] < 3:
        suggestions.append("Learn more skills")

    return jsonify({
        "placement_probability": float(prob),
        "feature_importance": importance.tolist(),
        "suggestions": suggestions
    })

if __name__ == "__main__":
    app.run(debug=True)