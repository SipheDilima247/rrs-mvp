# src/pit_optimizer.py
import joblib
import pandas as pd
import numpy as np

model = joblib.load("models/tire_deg_model.pkl")

def predict_pit_gain(current_lap, tire_age_laps, current_lap_time, total_laps=28):
    wear_per_lap = 3.2
    current_wear = tire_age_laps * wear_per_lap
    pit_loss = 23.0

    gains = []
    for pit_lap in range(current_lap + 3, min(current_lap + 12, total_laps + 1)):
        laps_left = total_laps - pit_lap
        if laps_left <= 0: continue

        # Project degradation if stay out
        worn_time = 0
        for i in range(laps_left):
            wear = min(100, current_wear + i * wear_per_lap)
            delta = model.predict([[wear, pit_lap + i, 180, 85, 0.5]])[0]
            worn_time += current_lap_time + delta

        # Fresh tire scenario
        fresh_time = current_lap_time * 0.955
        fresh_total = fresh_time * laps_left + pit_loss

        gain = worn_time - fresh_total
        gains.append((pit_lap, round(gain, 2)))

    if not gains:
        return {"lap": current_lap + 5, "gain_sec": 0.0, "action": "Stay out"}

    best_lap, best_gain = max(gains, key=lambda x: x[1])
    action = f"Pit on Lap {best_lap}"
    if best_gain > 0:
        action += f" → +{best_gain}s gain"
    return {"lap": best_lap, "gain_sec": best_gain, "action": action}