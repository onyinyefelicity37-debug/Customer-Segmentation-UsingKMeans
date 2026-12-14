import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="centered"
)

# Application title
st.title("Customer Segmentation Using K-Means")
st.write(
    "Enter customer details below to discover their "
    "customer segment."
)

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("models/customer_segmentation_model.pkl")

bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]
segment_names = bundle["segment_names"]
segment_descriptions = bundle["segment_descriptions"]

# Customer input section
st.subheader("Enter Customer Information")

age = st.slider("Customer Age", 18, 100, 30)

income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)

spending = st.slider(
    "Spending Score (1-100)",
    1, 100, 50
)

# Prediction button
if st.button("Identify Customer Segment"):

    customer_data = pd.DataFrame(
        [[age, income, spending]],
        columns=features
    )

    scaled_data = scaler.transform(customer_data)

    prediction = int(model.predict(scaled_data)[0])

    # Get segment name and explanation
    segment_name = segment_names[prediction]
    description = segment_descriptions[prediction]

    st.success("Customer segment identified!")

    st.subheader(f"Segment: {segment_name}")
    st.write(description)

    st.info(
        f"Customer assigned to Cluster {prediction}"
    )

