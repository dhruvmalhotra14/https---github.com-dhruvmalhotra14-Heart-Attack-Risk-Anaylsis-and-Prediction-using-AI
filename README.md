# ❤️ Heart Risk Prediction Using AI

An AI-powered machine learning application that predicts the likelihood of heart disease based on patient health parameters using a **Random Forest Classifier**.

## 🚀 Key Features

* 🤖 **AI-Based Prediction:** Uses a trained Random Forest Classifier to predict the likelihood of heart disease.
* 📊 **Machine Learning Model:** Trained using patient health and clinical parameters.
* 🩺 **Medical Input Parameters:** Accepts age, gender, chest pain type, blood pressure, cholesterol, blood sugar, ECG results, maximum heart rate, and other health-related parameters.
* 🔽 **User-Friendly Inputs:** Uses dropdowns, radio buttons, and sliders instead of requiring users to enter encoded values such as `0`, `1`, `2`, and `3`.
* 📈 **Prediction Confidence:** Displays the model's confidence for the prediction.
* ⚡ **Fast Prediction:** Provides results quickly after submitting patient information.
* 💻 **Interactive Web Interface:** Built using **Streamlit** for an easy-to-use interface.
* 🚀 **Streamlit Deployment:** The application can be deployed and accessed through a web browser using Streamlit.

## 🛠️ Technologies Used

* **Python**
* **NumPy**
* **Pandas**
* **Scikit-learn**
* **Random Forest Classifier**
* **Joblib**
* **Streamlit**

## 🧠 Machine Learning Model

This project uses a **Random Forest Classifier** trained on a heart disease dataset.

The model learns patterns from various patient health parameters and predicts the target value:

* `0` → Low Risk of Heart Disease
* `1` → High Risk of Heart Disease

The trained model is saved using Joblib as:

```text
heart_disease_model.pkl
```

## 📊 Model Performance

The Random Forest Classifier achieved an accuracy of approximately:

**99.02%**

The model was evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### Classification Results

```text
              precision    recall  f1-score   support

           0       1.00      0.98      0.99       100
           1       0.98      1.00      0.99       105

    accuracy                           0.99       205
```

## 📋 Dataset

The dataset contains **1025 records and 14 columns**.

### Features

| Feature    | Description                 |
| ---------- | --------------------------- |
| `age`      | Age of the patient          |
| `sex`      | Gender                      |
| `cp`       | Chest pain type             |
| `trestbps` | Resting blood pressure      |
| `chol`     | Serum cholesterol           |
| `fbs`      | Fasting blood sugar         |
| `restecg`  | Resting ECG results         |
| `thalach`  | Maximum heart rate achieved |
| `exang`    | Exercise-induced angina     |
| `oldpeak`  | ST depression               |
| `slope`    | Slope of the ST segment     |
| `ca`       | Number of major vessels     |
| `thal`     | Thalassemia                 |
| `target`   | Heart disease prediction    |

## 🔄 How It Works

```text
User enters patient details
        ↓
Input validation
        ↓
Convert categorical values
        ↓
Create feature array
        ↓
Load trained Random Forest model
        ↓
Generate prediction
        ↓
Calculate prediction confidence
        ↓
Display result in Streamlit
```

## 🖥️ Application Interface

The application provides user-friendly inputs such as:

* Gender → Male / Female
* Chest Pain Type → Typical Angina / Atypical Angina / Non-anginal Pain / Asymptomatic
* Fasting Blood Sugar → Yes / No
* Resting ECG → Normal / ST-T Wave Abnormality / Left Ventricular Hypertrophy
* Exercise-Induced Angina → Yes / No
* Slope → Upsloping / Flat / Downsloping
* Thalassemia → Normal / Fixed Defect / Reversible Defect

This makes the application easier to use than entering encoded numerical values directly.

## 📁 Project Structure

```text
Heart-Risk-Prediction-Using-AI/
│
├── app.py
├── train_model.py
├── heart.csv
├── heart_disease_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/dhruvmalhotra14/Heart-Risk-Prediction-Using-AI.git
```

Move into the project directory:

```bash
cd Heart-Risk-Prediction-Using-AI
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Run the Streamlit application using:

```bash
streamlit run app.py
```

The application will start locally and can usually be accessed at:

```text
http://localhost:8501
```

or:

```text
http://127.0.0.1:8501
```

## 🚀 Streamlit Deployment

The application is deployed using **Streamlit**, allowing users to access the heart disease prediction system through a web browser.

The deployment requires the following main files:

```text
app.py
heart_disease_model.pkl
requirements.txt
```

Once deployed, users can enter patient health parameters through the Streamlit interface and receive a machine learning-based prediction.

## ⚠️ Disclaimer

This project is developed for **educational and demonstration purposes only**.

The prediction generated by this application should **not** be considered a medical diagnosis or a replacement for professional medical advice. Always consult a qualified healthcare professional for medical decisions.

## 👨‍💻 Author

**Dhruv Malhotra**

GitHub: [@dhruvmalhotra14](https://github.com/dhruvmalhotra14)

---

⭐ If you find this project useful, consider giving it a star!
