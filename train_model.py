# ================================
# KNN Regressor Training Script
# ================================

# Import Libraries
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ================================
# Load Dataset
# ================================

df = pd.read_csv("data/diabetes.csv")

print(df.head())

# ================================
# Features and Target
# ================================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ================================
# Train Test Split
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ================================
# Feature Scaling
# ================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================================
# Hyperparameter Tuning
# ================================

param_grid = {
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

grid_search = GridSearchCV(
    KNeighborsRegressor(),
    param_grid,
    cv=5,
    scoring='r2'
)

grid_search.fit(X_train_scaled, y_train)

# Best Model
best_model = grid_search.best_estimator_

print("Best Parameters:")
print(grid_search.best_params_)

# ================================
# Predictions
# ================================

y_pred = best_model.predict(X_test_scaled)

# ================================
# Model Evaluation
# ================================

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# ================================
# Save Model and Scaler
# ================================

joblib.dump(best_model, "models/knn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Model Saved Successfully!")