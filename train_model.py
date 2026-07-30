import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("heart.csv")

print("=" * 60)
print("HEART DISEASE MODEL TRAINING")
print("=" * 60)

print("\nOriginal Dataset Shape :", df.shape)

# Remove Duplicate Records
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates :", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

print("\nTarget Distribution")
print(df["target"].value_counts())

# =====================================
# Features & Target
# =====================================

X = df.drop("target", axis=1)
y = df["target"]

# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# Hyperparameter Tuning
# =====================================

param_grid = {

    "n_estimators": [100, 200, 300],

    "max_depth": [5, 8, 10, None],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 4]

}

rf = RandomForestClassifier(random_state=42)

grid = GridSearchCV(

    estimator=rf,

    param_grid=param_grid,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

print("\nTraining Model...")

grid.fit(X_train, y_train)

model = grid.best_estimator_

print("\nTraining Completed Successfully!")

# =====================================
# Best Parameters
# =====================================

print("\nBest Parameters Found")

print(grid.best_params_)

# =====================================
# Cross Validation
# =====================================

cv_scores = cross_val_score(

    model,

    X,

    y,

    cv=5,

    scoring="accuracy"

)

print("\nCross Validation Accuracy")

print(cv_scores)

print("Average CV Accuracy : {:.2f}%".format(cv_scores.mean() * 100))

# =====================================
# Prediction
# =====================================

y_pred = model.predict(X_test)

# =====================================
# Evaluation
# =====================================

accuracy = accuracy_score(y_test, y_pred)

roc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

print("\n" + "=" * 60)

print("MODEL PERFORMANCE")

print("=" * 60)

print("\nAccuracy : {:.2f}%".format(accuracy * 100))

print("ROC-AUC  : {:.2f}%".format(roc * 100))

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, y_pred))

# =====================================
# Feature Importance
# =====================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("\nFeature Importance\n")

print(importance)

# =====================================
# Save Model
# =====================================

joblib.dump(model, "heart_disease_model.pkl")

print("\nModel Saved Successfully!")

print("Saved File : heart_disease_model.pkl")