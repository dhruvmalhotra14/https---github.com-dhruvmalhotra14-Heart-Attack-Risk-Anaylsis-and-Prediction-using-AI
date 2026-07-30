import gradio as gr
import joblib
import numpy as np

# ===============================
# Load Model
# ===============================

try:
    model = joblib.load("heart_disease_model.pkl")
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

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

    try:
        confidence = np.max(model.predict_proba(sample)) * 100
    except AttributeError:
        confidence = None

    if prediction == 0:

        if confidence is not None:
            return f"""
# ❤️ High Risk of Heart Disease

### Prediction Confidence

**{confidence:.2f}%**

⚠️ The model predicts a **high likelihood of heart disease.**

Please consult a qualified healthcare professional.
"""
        else:
            return """
# ❤️ High Risk of Heart Disease

⚠️ The model predicts a **high likelihood of heart disease.**

Please consult a qualified healthcare professional.
"""

    else:

        if confidence is not None:
            return f"""
# ✅ Low Risk of Heart Disease

### Prediction Confidence

**{confidence:.2f}%**

The model predicts a **low likelihood of heart disease.**

Maintain a healthy lifestyle, regular exercise and routine health check-ups.
"""
        else:
            return """
# ✅ Low Risk of Heart Disease

The model predicts a **low likelihood of heart disease.**

Maintain a healthy lifestyle, regular exercise and routine health check-ups.
"""

# ===============================
# Gradio Interface
# ===============================

demo = gr.Interface(

    fn=predict,

        inputs=[

    gr.Number(
        value=50,
        precision=0,
        label="Age"
    ),

    gr.Dropdown(
        choices=list(sex_map.keys()),
        value="Male",
        label="Gender"
    ),

    gr.Dropdown(
        choices=list(cp_map.keys()),
        value="Typical Angina",
        label="Chest Pain Type"
    ),

    gr.Number(
        value=120,
        precision=0,
        label="Resting Blood Pressure (mmHg)"
    ),

    gr.Number(
        value=200,
        precision=0,
        label="Serum Cholesterol (mg/dl)"
    ),

    gr.Radio(
        choices=list(fbs_map.keys()),
        value="No",
        label="Fasting Blood Sugar >120 mg/dl"
    ),

    gr.Dropdown(
        choices=list(restecg_map.keys()),
        value="Normal",
        label="Resting ECG"
    ),

    gr.Number(
        value=150,
        precision=0,
        label="Maximum Heart Rate Achieved"
    ),

    gr.Radio(
        choices=list(exang_map.keys()),
        value="No",
        label="Exercise Induced Angina"
    ),

    gr.Number(
        value=1.0,
        precision=1,
        label="Old Peak"
    ),

    gr.Dropdown(
        choices=list(slope_map.keys()),
        value="Flat",
        label="Slope of ST Segment"
    ),

    gr.Dropdown(
        choices=list(ca_map.keys()),
        value="0",
        label="Number of Major Vessels"
    ),

    gr.Dropdown(
        choices=list(thal_map.keys()),
        value="Normal",
        label="Thalassemia"
    )

],
    outputs=gr.Markdown(label="Prediction Result"),

    title="❤️ Heart Disease Prediction Using AI",

    description="Enter patient details to estimate the risk of heart disease using a machine learning model.",

    examples=[

        [
            52,
            "Male",
            "Typical Angina",
            125,
            212,
            "No",
            "ST-T Wave Abnormality",
            168,
            "No",
            1.0,
            "Downsloping",
            "2",
            "Reversible Defect"
        ],

        [
            63,
            "Male",
            "Asymptomatic",
            145,
            233,
            "Yes",
            "Normal",
            150,
            "Yes",
            2.3,
            "Flat",
            "3",
            "Fixed Defect"
        ]

    ],

    theme=gr.themes.Soft(),

    flagging_mode="never"

)

if __name__ == "__main__":
    demo.launch()