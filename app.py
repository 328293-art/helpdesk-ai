from pathlib import Path
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="centered"
)

st.title("🎧 HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! This app uses machine learning "
    "to classify support requests into Technology, Billing, "
    "or Account Access."
)

st.divider()


# -----------------------------
# Load Dataset
# -----------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):
    from io import StringIO
    return pd.read_csv(StringIO(csv_contents))


if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place it in the same folder as app.py."
    )
    st.stop()


try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_data(csv_contents)

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that the file is a valid CSV."
    )
    st.stop()


# -----------------------------
# Validate Dataset
# -----------------------------

required_columns = ["request", "category"]

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset: The CSV must contain "
        "the columns 'request' and 'category'."
    )
    st.stop()

if df[required_columns].isna().any().any():
    st.error(
        "Invalid dataset: Requests and categories "
        "cannot contain missing values."
    )
    st.stop()

if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):
    st.error(
        "Invalid dataset: Requests and categories "
        "cannot contain blank values."
    )
    st.stop()


expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset: The CSV must contain exactly "
        "90 requests: 30 Technology, 30 Billing, "
        "and 30 Account Access."
    )
    st.stop()


# -----------------------------
# Train and Evaluate Model
# -----------------------------

@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# -----------------------------
# Dataset Information
# -----------------------------

st.header("📊 Dataset Overview")

st.write("The model was trained using 90 fictional support requests.")

col1, col2, col3 = st.columns(3)

col1.metric("Technology", 30)
col2.metric("Billing", 30)
col3.metric("Account Access", 30)

st.subheader("Model Evaluation")

col4, col5 = st.columns(2)

col4.metric("Test Accuracy", f"{accuracy:.1%}")
col5.metric("Test Examples", test_examples)

st.info(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)

st.divider()


# -----------------------------
# Request Classification
# -----------------------------

st.header("🔎 Classify a Support Request")

st.write(
    "Enter a support request below and let the AI "
    "predict which category it belongs to."
)

request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder="Example: My computer keeps freezing when I open applications."
)

if st.button("Classify Request", use_container_width=True):

    if not request.strip():
        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:
        prediction = model.predict([request.strip()])[0]

        st.subheader("Prediction")

        if prediction == "Technology":
            st.success(f"💻 Predicted Category: {prediction}")

        elif prediction == "Billing":
            st.success(f"💳 Predicted Category: {prediction}")

        elif prediction == "Account Access":
            st.success(f"🔐 Predicted Category: {prediction}")


st.divider()


# -----------------------------
# Example Requests
# -----------------------------

st.header("💡 Example Requests")

st.write("Try entering one of these examples:")

examples = [
    "My laptop keeps freezing whenever I open an application.",
    "I was charged twice for my monthly subscription.",
    "I forgot my password and cannot sign in."
]

for example in examples:
    st.info(example)


# -----------------------------
# How It Works
# -----------------------------

st.divider()

st.header("⚙️ How It Works")

st.write("""
1. **Dataset:** The app loads 90 fictional support requests
   from tickets.csv.

2. **Training:** The dataset is divided into 80% training
   data and 20% testing data.

3. **TF-IDF:** The text is converted into numerical
   information that the model can understand.

4. **Machine Learning:** Logistic Regression learns
   patterns from the training requests.

5. **Prediction:** When a user enters a request, the model
   predicts whether it belongs to Technology, Billing,
   or Account Access.
""")

st.divider()


# -----------------------------
# Privacy and Disclaimer
# -----------------------------

st.caption(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)

st.caption(
    "User requests are not saved or sent to external services."
)
