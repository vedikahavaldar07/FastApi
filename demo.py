import os

import gradio as gr
import requests

API = os.getenv("API_URL", "http://127.0.0.1:8000")


def predict(tenure, monthly, total, contract):
    if tenure is None or int(tenure) != tenure:
        return "Enter tenure as a whole number of months."
    try:
        response = requests.post(API + "/predict", json={
            "tenure": int(tenure),
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Contract": contract,
        }, timeout=15)
        response.raise_for_status()
        result = response.json()
        return f"Churn: {result['prediction']} ({result['churn_probability']:.1%})"
    except requests.RequestException:
        return "Prediction unavailable. Check the input and API connection."


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Tenure (months)", value=2, minimum=0),
        gr.Number(label="Monthly charges", value=70.5, minimum=0),
        gr.Number(label="Total charges (optional)", value=141.0, minimum=0),
        gr.Dropdown(["Month-to-month", "One year", "Two year"],
                    value="Month-to-month", label="Contract"),
    ],
    outputs=gr.Textbox(label="Prediction"),
)

if __name__ == "__main__":
    demo.launch()