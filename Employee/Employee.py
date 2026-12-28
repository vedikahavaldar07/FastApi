import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("Employee.csv")

# Display dataset
print("Dataset:")
print(df.head())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Encode categorical columns
le = LabelEncoder()

categorical_cols = ['Education', 'City', 'Gender', 'EverBenched']

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Separate features and target
X = df.drop('LeaveOrNot', axis=1)
y = df['LeaveOrNot']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Predict new employee
new_employee = pd.DataFrame([{
    'Education': le.fit_transform(['Bachelors'])[0],
    'JoiningYear': 2017,
    'City': 0,
    'PaymentTier': 3,
    'Age': 28,
    'Gender': 1,
    'EverBenched': 0,
    'ExperienceInCurrentDomain': 2
}])

print("\nNew Employee Prediction:")
print(model.predict(new_employee))