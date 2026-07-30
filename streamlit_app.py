import streamlit as st
import joblib
import numpy as np

# ===============================
# Page Configuration
# ===============================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ===============================
# Load Model
# ===============================

@st.cache_resource
def load_model():
    return joblib.load("heart_disease_model.pkl")

model = load_model()

# ===============================
# Mapping Dictionaries
# ===============================

sex_map = {
    "Female": 0,
    "Male": 1
}

cp_map = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3
}

fbs_map = {
    "No": 0,
    "Yes": 1
}

restecg_map = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2
}

exang_map = {
    "No": 0,
    "Yes": 1
}

slope_map = {
    "Upsloping": 0,
    "Flat": 1,
    "Downsloping": 2
}

ca_map = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4
}

thal_map = {
    "Normal": 1,
    "Fixed Defect": 2,
    "Reversible Defect": 3
}

# ===============================
# Title
# ===============================

st.title("❤️ Heart Disease Prediction Using AI")

st.write(
    "Enter patient details below to estimate the risk of heart disease using a machine learning model."
)
# ===============================
# Prediction Function
# ===============================

def predict(
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
):

    sample = np.array([[
        age,
        sex_map[sex],
        cp_map[cp],
        trestbps,
        chol,
        fbs_map[fbs],
        restecg_map[restecg],
        thalach,
        exang_map[exang],
        oldpeak,
        slope_map[slope],
        ca_map[ca],
        thal_map[thal]
    ]])

    prediction = model.predict(sample)[0]

    confidence = None
    try:
        confidence = np.max(model.predict_proba(sample)) * 100
    except AttributeError:
        pass

    return prediction, confidence
# ===============================
# User Inputs
# ===============================

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=50,
    step=1
)

sex = st.selectbox(
    "Gender",
    list(sex_map.keys())
)

cp = st.selectbox(
    "Chest Pain Type",
    list(cp_map.keys())
)

trestbps = st.number_input(
    "Resting Blood Pressure (mmHg)",
    min_value=50,
    max_value=250,
    value=120,
    step=1
)

chol = st.number_input(
    "Serum Cholesterol (mg/dl)",
    min_value=50,
    max_value=700,
    value=200,
    step=1
)

fbs = st.radio(
    "Fasting Blood Sugar > 120 mg/dl",
    list(fbs_map.keys())
)

restecg = st.selectbox(
    "Resting ECG",
    list(restecg_map.keys())
)

thalach = st.number_input(
    "Maximum Heart Rate Achieved",
    min_value=50,
    max_value=250,
    value=150,
    step=1
)

exang = st.radio(
    "Exercise Induced Angina",
    list(exang_map.keys())
)

oldpeak = st.number_input(
    "Old Peak",
    min_value=0.0,
    max_value=10.0,
    value=1.0,
    step=0.1
)

slope = st.selectbox(
    "Slope of ST Segment",
    list(slope_map.keys())
)

ca = st.selectbox(
    "Number of Major Vessels",
    list(ca_map.keys())
)

thal = st.selectbox(
    "Thalassemia",
    list(thal_map.keys())
)
# ===============================
# Prediction Button
# ===============================

if st.button("🔍 Predict Heart Disease Risk", use_container_width=True):

    prediction, confidence = predict(
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    )

    st.divider()

    if prediction == 0:

        st.error("❤️ High Risk of Heart Disease")

        if confidence is not None:
            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

        st.warning(
            "⚠️ The model predicts a high likelihood of heart disease."
        )

        st.info(
            "Please consult a qualified healthcare professional for further evaluation."
        )

    else:

        st.success("✅ Low Risk of Heart Disease")

        if confidence is not None:
            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

        st.success(
            "The model predicts a low likelihood of heart disease."
        )

        st.info(
            "Maintain a healthy lifestyle, regular exercise, and routine health check-ups."
        )

# ===============================
# Footer
# ===============================

st.markdown("---")
st.caption(
    "Developed using Streamlit, Scikit-learn and Machine Learning."
)