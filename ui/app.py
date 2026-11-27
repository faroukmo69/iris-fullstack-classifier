import os
import requests
import streamlit as st

st.set_page_config(page_title="Iris Full-Stack Classifier", page_icon="🌸")

st.title("Iris Flower Classifier")
st.write("Enter the four measurements in centimetres to predict the Iris species.")

API_URL = os.getenv("API_URL", "http://api:8000")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, max_value=20.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, max_value=20.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, max_value=20.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, max_value=20.0, value=0.2, step=0.1)

if st.button("Predict"):
    payload = {
        "feature_array": [
            float(sepal_length),
            float(sepal_width),
            float(petal_length),
            float(petal_width),
        ]
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        data = response.json()
        prediction = data.get("prediction", {})
        species = prediction.get("class_name", "Unknown")
        st.success(f"Predicted species: **{species}**")
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to API: {e}")