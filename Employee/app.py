
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained machine learning model
model = joblib.load("employee_model.pkl")

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction page
@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "Education": request.form["Education"],
        "JoiningYear": int(request.form["JoiningYear"]),
        "City": request.form["City"],
        "PaymentTier": int(request.form["PaymentTier"]),
        "Age": int(request.form["Age"]),
        "Gender": request.form["Gender"],
        "EverBenched": request.form["EverBenched"],
        "ExperienceInCurrentDomain": int(
            request.form["ExperienceInCurrentDomain"]
        )
    }

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "Employee may leave"
    else:
        result = "Employee may stay"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)
