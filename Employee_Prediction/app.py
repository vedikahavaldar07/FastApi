from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained ML model
model = joblib.load("employee_model.pkl")


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction page
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Collect employee details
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

        # Convert into DataFrame
        input_data = pd.DataFrame([data])

        # Predict employee status
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            result = "Employee is likely to LEAVE the company."
        else:
            result = "Employee is likely to STAY in the company."

        return render_template(
            "index.html",
            prediction=result
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            prediction="Invalid input. Please check your details."
        )


# Run application
if __name__ == "__main__":
    app.run(debug=True)
