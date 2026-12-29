
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Employee Leave Prediction",
    page_icon="👨‍💼",
    layout="wide"
)

st.title("👨‍💼 Employee Leave Prediction System")

st.write(
    "Predict employee leave patterns using Machine Learning."
)


# --------------------------------
# 2. Load and Train Model
# --------------------------------

@st.cache_resource
def train_model():

    # Load dataset
    df = pd.read_csv("Employee.csv")

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove rows with missing target
    df = df.dropna(subset=["LeaveOrNot"])

    # Separate features and target
    X = df.drop(
        columns=["LeaveOrNot", "Gender"],
        errors="ignore"
    )

    y = df["LeaveOrNot"].astype(int)

    # Identify numerical columns
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    # Identify categorical columns
    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numerical preprocessing
    numeric_transformer = Pipeline(steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    # Create classification pipeline
    model = Pipeline(steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        )
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Probability of leaving
    y_probability = model.predict_proba(X_test)[:, 1]

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        y_probability
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Stays", "Leaves"],
        output_dict=True,
        zero_division=0
    )

    return (
        model,
        df,
        X,
        y,
        y_test,
        y_pred,
        accuracy,
        precision,
        recall,
        f1,
        auc,
        matrix,
        report,
        numeric_features,
        categorical_features
    )


# --------------------------------
# 3. Train Model
# --------------------------------

try:

    (
        model,
        df,
        X,
        y,
        y_test,
        y_pred,
        accuracy,
        precision,
        recall,
        f1,
        auc,
        matrix,
        report,
        numeric_features,
        categorical_features
    ) = train_model()

except Exception as e:

    st.error(
        f"Error loading dataset or training model: {e}"
    )

    st.stop()


st.success("Machine Learning Model Trained Successfully!")


# --------------------------------
# 4. Sidebar Navigation
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Dataset",
        "Model Performance",
        "Predict Employee Leave"
    ]
)


# --------------------------------
# 5. Home Page
# --------------------------------

if page == "Home":

    st.subheader("Welcome to Employee Leave Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Employees",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Features",
        len(X.columns)
    )

    col3.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.divider()

    st.subheader("About This Project")

    st.write(
        """
        Employee Leave Prediction is a Machine Learning
        project that analyzes employee information
        to estimate whether an employee belongs to
        the leaving or staying class.

        **Algorithm:** Random Forest Classifier

        **Input:** Education, Joining Year, City,
        Payment Tier, Age, Experience and Benched Status.

        **Output:** Predicted class and estimated
        probability of leaving.
        """
    )

    st.info(
        "This is an educational prediction system. "
        "Predictions should not be used to make employment "
        "decisions about individual employees."
    )

    st.subheader("Employee Leave Distribution")

    leave_counts = (
        df["LeaveOrNot"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    chart_data = pd.DataFrame({
        "Employee Count": leave_counts.values
    }, index=["Stays", "Leaves"])

    st.bar_chart(chart_data)


# --------------------------------
# 6. Dataset Page
# --------------------------------

elif page == "Dataset":

    st.subheader("Employee Dataset Overview")

    st.write("First 10 Records")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write("### Dataset Shape")

        st.write(
            f"Rows: {df.shape[0]}"
        )

        st.write(
            f"Columns: {df.shape[1]}"
        )

    with col2:

        st.write("### Missing Values")

        st.write(
            df.isnull().sum()
        )

    st.subheader("Leave Distribution")

    leave_counts = (
        df["LeaveOrNot"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    distribution = pd.DataFrame({
        "Employee Count": leave_counts.values
    }, index=["Stays", "Leaves"])

    st.bar_chart(distribution)

    st.subheader("Dataset Statistics")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )


# --------------------------------
# 7. Model Performance Page
# --------------------------------

elif page == "Model Performance":

    st.subheader("Model Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

    col4, col5 = st.columns(2)

    col4.metric(
        "F1 Score",
        f"{f1:.4f}"
    )

    col5.metric(
        "ROC AUC",
        f"{auc:.4f}"
    )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Stay", "Actual Leave"],
        columns=["Predicted Stay", "Predicted Leave"]
    )

    st.dataframe(
        matrix_df,
        use_container_width=True
    )

    st.write(
        "Confusion matrix visualization"
    )

    st.bar_chart(matrix_df)

    # Classification report
    st.subheader("Classification Report")

    report_df = pd.DataFrame(report).T

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    # Actual vs predicted
    st.subheader("Actual vs Predicted")

    comparison = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": y_pred
    })

    st.dataframe(
        comparison.head(20),
        use_container_width=True
    )


# --------------------------------
# 8. Employee Leave Prediction
# --------------------------------

elif page == "Predict Employee Leave":

    st.subheader("Enter Employee Details")

    st.write(
        "Provide employee information to generate a prediction."
    )

    with st.form("employee_prediction_form"):

        input_data = {}

        col1, col2 = st.columns(2)

        # Numerical inputs
        with col1:

            st.write("### Numerical Information")

            for feature in numeric_features:

                minimum = int(X[feature].min())

                maximum = int(X[feature].max())

                median = int(X[feature].median())

                input_data[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=median,
                    step=1
                )

        # Categorical inputs
        with col2:

            st.write("### Categorical Information")

            for feature in categorical_features:

                options = sorted(
                    X[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if options:

                    input_data[feature] = st.selectbox(
                        feature,
                        options
                    )

        submit = st.form_submit_button(
            "Predict Employee Leave",
            use_container_width=True
        )

    # Prediction result
    if submit:

        new_employee = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        prediction = model.predict(
            new_employee
        )[0]

        probabilities = model.predict_proba(
            new_employee
        )[0]

        leave_probability = probabilities[
            list(model.classes_).index(1)
        ]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Leave Probability",
            f"{leave_probability * 100:.2f}%"
        )

        col2.metric(
            "Stay Probability",
            f"{(1 - leave_probability) * 100:.2f}%"
        )

        if prediction == 1:

            st.warning(
                "Model Prediction: Leave Class"
            )

        else:

            st.success(
                "Model Prediction: Stay Class"
            )

        st.progress(
            float(leave_probability)
        )

        st.caption(
            "This is a model estimate, not a certainty "
            "or an assessment of an employee's intentions."
        )


# --------------------------------
# 9. Footer
# --------------------------------

st.divider()

st.caption(
    "Employee Leave Prediction | "
    "Machine Learning Classification Project"
)
