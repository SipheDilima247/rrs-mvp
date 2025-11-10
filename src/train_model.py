# src/train_model.py
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import os

print("Loading processed data...")
df = pd.read_parquet("data/processed_race.parquet")

# Features (using available columns)
X = df[['tire_wear_%', 'lap', 'speed_avg', 'throttle_avg', 'brake']].fillna(0)
y = df['delta_lap'].fillna(0)

print(f"Training on {len(X)} samples...")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42)
model.fit(X_train, y_train)

r2 = model.score(X_test, y_test)
print(f"Model R²: {r2:.3f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/tire_deg_model.pkl")
print("Model saved to models/tire_deg_model.pkl")