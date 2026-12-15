
import pandas as pd
import joblib
import streamlit as st
import sys

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

FOLDER = Path(__file__).resolve().parent

DATA_FILE = FOLDER / "bank.csv"
MODEL_FILE = FOLDER / "logistic_model.joblib"


# --------------------------------------------------
# 2. Load and verify dataset
# --------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_FILE, sep=";")

    print("\n========== DATASET INFORMATION ==========")

    print("Dataset shape:", df.shape)

    print("\nMissing values in required columns:")

    columns = ["age", "balance", "y"]

    print(df[columns].isna().sum())

    print("\nMissing balance values (Method 1):")
    print(len(df) - df["balance"].count())

    print("\nMissing balance values (Method 2):")
    print(df["balance"].isna().sum())

    print("\nZero balance count (Method 1):")
    print((df["balance"] == 0).sum())

    print("\nZero balance count (Method 2):")
    print(len(df[df["balance"] == 0]))

    # Remove only rows with missing required values
    df = df.dropna(subset=columns)

    print("\nDataset shape after cleaning:", df.shape)

    return df


# --------------------------------------------------
# 3. Train Logistic Regression model
# --------------------------------------------------

def train_model():

    df = load_data()

    # Input features
    X = df[["age", "balance"]]

    # Target variable: no = 0, yes = 1
    y = df["y"].map({"no": 0, "yes": 1})

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    accuracy = model.score(X_test, y_test)

    print("\n========== MODEL RESULTS ==========")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("Test accuracy:", round(accuracy, 3))

    # Save trained pipeline
    joblib.dump(model, MODEL_FILE)

    print("\nModel saved successfully!")
    print("Model location:", MODEL_FILE)


# --------------------------------------------------
# 4. Load saved model
# --------------------------------------------------

@st.cache_resource
def get_model():

    if not MODEL_FILE.exists():

        st.info("No saved model found. Training a new model...")

        train_model()

    model = joblib.load(MODEL_FILE)

    return model


# --------------------------------------------------
# 5. Streamlit web application
# --------------------------------------------------

def run_app():

    st.title("Bank Subscription Predictor")

    st.write(
        "Enter customer information to predict "
        "whether the customer will subscribe to a term deposit."
    )

    # Load trained model
    model = get_model()

    st.subheader("Customer Information")

    # Customer age
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    # Customer bank balance
    balance = st.number_input(
        "Balance (EUR)",
        value=1000,
        step=100
    )

    # Prediction button
    if st.button("Predict"):

        # Prepare customer information
        customer = pd.DataFrame(
            [[age, balance]],
            columns=["age", "balance"]
        )

        # Predict subscription
        prediction = model.predict(customer)[0]

        # Calculate probability of subscription
        probability = model.predict_proba(customer)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:

            st.success("Prediction: Yes")

        else:

            st.warning("Prediction: No")

        st.write(
            "Probability of subscription:",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    if "--train" in sys.argv:

        train_model()

    else:

        run_app()
