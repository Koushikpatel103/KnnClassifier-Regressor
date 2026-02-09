import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, make_regression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="KNN ML Platform",
    page_icon="📊",
    layout="wide"
)

st.title("📊 KNN End-to-End Machine Learning Platform")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Model Configuration")

task = st.sidebar.selectbox(
    "Select Task",
    ["KNN Classification", "KNN Regression"]
)

k = st.sidebar.slider("Choose number of neighbors (K)", 1, 15, 5)

# ---------------- CLASSIFICATION ----------------
if task == "KNN Classification":

    st.subheader("🌸 Iris Flower Prediction using KNN")

    iris = load_iris()
    X = iris.data
    y = iris.target
    df = pd.DataFrame(X, columns=iris.feature_names)
    df["target"] = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    st.metric("Model Accuracy", f"{acc * 100:.2f}%")

    st.markdown("### 🔍 Input Flower Measurements")
    col1, col2 = st.columns(2)

    with col1:
        sl = st.number_input("Sepal Length (cm)", value=5.8)
        sw = st.number_input("Sepal Width (cm)", value=3.0)

    with col2:
        pl = st.number_input("Petal Length (cm)", value=4.3)
        pw = st.number_input("Petal Width (cm)", value=1.3)

    if st.button("🌼 Predict Species"):
        prediction = model.predict([[sl, sw, pl, pw]])
        species = iris.target_names[prediction[0]]
        st.success(f"Predicted Species: **{species}**")

    st.markdown("### 📄 Dataset Preview")
    st.dataframe(df.head())

# ---------------- REGRESSION ----------------
else:

    st.subheader("📈 KNN Based Regression Demo")

    X, y = make_regression(
        n_samples=100,
        n_features=1,
        noise=15,
        random_state=42
    )

    df = pd.DataFrame(X, columns=["Feature"])
    df["Target"] = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)

    st.metric("R² Performance", f"{r2:.2f}")

    st.markdown("### 🔢 Make Prediction")
    input_value = st.number_input("Input Feature Value", value=5.0)

    if st.button("📌 Predict Output"):
        output = model.predict([[input_value]])
        st.success(f"Estimated Output: **{output[0]:.2f}**")

    st.markdown("### 📊 Visualization")
    fig, ax = plt.subplots()
    ax.scatter(X, y, label="Actual Data")
    ax.scatter(X_test, y_pred, color="red", label="Predicted")
    ax.legend()
    st.pyplot(fig)

    st.markdown("### 📄 Generated Dataset")
    st.dataframe(df.head())
