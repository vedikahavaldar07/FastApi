import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("Employee.csv")

X = df.drop("LeaveOrNot", axis=1)
y = df["LeaveOrNot"]

cat_cols = ["Education", "City", "Gender", "EverBenched"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
], remainder="passthrough")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X, y)

joblib.dump(model, "employee_model.pkl")

print("Model trained and saved successfully!")