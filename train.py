# train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import joblib

# Generate synthetic dataset
np.random.seed(42)
data_size = 1000

data = pd.DataFrame({
    "age": np.random.randint(18, 60, data_size),
    "weight": np.random.randint(50, 100, data_size),
    "duration": np.random.randint(5, 60, data_size),
    "heart_rate": np.random.randint(70, 180, data_size)
})

# Simple calorie formula (synthetic)
data["calories"] = (
    0.04 * data["heart_rate"] * data["duration"] +
    0.1 * data["weight"]
)

X = data.drop("calories", axis=1)
y = data["calories"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = XGBRegressor()
model.fit(X_train, y_train)

pred = model.predict(X_test)
mse = mean_squared_error(y_test, pred)

print("Model trained. MSE:", mse)

joblib.dump(model, "model.pkl")
