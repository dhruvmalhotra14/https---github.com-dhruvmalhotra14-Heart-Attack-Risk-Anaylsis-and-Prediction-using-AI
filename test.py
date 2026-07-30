import joblib
import numpy as np

model = joblib.load("heart_disease_model.pkl")

sample = np.array([[
30,
0,
2,
110,
170,
0,
0,
180,
0,
0,
0,
0,
1
]])

print("Prediction:", model.predict(sample))
print("Probability:", model.predict_proba(sample))