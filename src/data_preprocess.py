# src/data_preprocess.py
import pandas as pd
import numpy as np
import os
import time

def load_and_clean():
    print("STARTING PREPROCESSING (FINAL MVP MODE)...")
    start_time = time.time()

    # === 1. LOAD ===
    print("1. Loading data...")
    tele_raw = pd.read_csv("data/telemetry_2024_cota.csv", nrows=500000)
    laps_raw = pd.read_csv("data/lap_times_2024_cota.csv")

    print(f"   Telemetry: {tele_raw.shape}")
    print(f"   Lap times: {laps_raw.shape}")

    # === 2. PIVOT TELEMETRY (LONG → WIDE) ===
    print("\n2. Pivoting telemetry_name...")
    pivot = tele_raw[['timestamp', 'vehicle_id', 'lap', 'telemetry_name', 'telemetry_value']].copy()
    pivot['timestamp'] = pd.to_datetime(pivot['timestamp'], errors='coerce')
    pivot = pivot.dropna(subset=['timestamp', 'telemetry_value'])

    df = pivot.pivot_table(
        index=['timestamp', 'vehicle_id', 'lap'],
        columns='telemetry_name',
        values='telemetry_value',
        aggfunc='mean'
    ).reset_index()

    # Add vehicle_number
    mapping = tele_raw[['vehicle_id', 'vehicle_number']].drop_duplicates()
    df = df.merge(mapping, on='vehicle_id', how='left')

    # === 3. RENAME ===
    rename_map = {
        'speed': 'speed_kph',
        'pbrake_f': 'brake_front',
        'pbrake_r': 'brake_rear',
        'nmot': 'rpm',
        'Steering_Angle': 'steering',
        'gear': 'gear',
        'ath': 'throttle'
    }
    df = df.rename(columns=rename_map)

    # === 4. SIMULATE TIRE WEAR ===
    df['brake'] = df[['brake_front', 'brake_rear']].mean(axis=1).fillna(0)
    df['throttle'] = df.get('throttle', 0.5)
    df['tire_wear_%'] = (df['lap'] * 3.2 + df['brake'] * 8).clip(0, 100)

    # === 5. CLEAN ===
    df = df.dropna(subset=['lap', 'timestamp'])
    df['lap'] = df['lap'].astype(int)
    print(f"   Clean telemetry: {len(df)} rows")

    # === 6. EXTRACT REAL LAP TIMES ===
    print("\n6. Extracting real lap times...")
    lap_times = laps_raw[laps_raw['meta_source'] == 'lap_time'].copy()
    if lap_times.empty:
        print("   No 'lap_time' in meta_source. Using dummy...")
        dummy = []
        for vid in df['vehicle_id'].unique():
            for lap in range(1, 29):
                dummy.append({'vehicle_id': vid, 'lap': lap, 'lap_time': 95.0 + np.random.randn() * 1.5})
        laps_clean = pd.DataFrame(dummy)
    else:
        laps_clean = lap_times[['vehicle_id', 'lap', 'value']].copy()
        laps_clean = laps_clean.rename(columns={'value': 'lap_time'})
        laps_clean['lap'] = laps_clean['lap'].astype(int)
        print(f"   Found {len(laps_clean)} real lap times")

    # === 7. MERGE ===
    df = df.merge(laps_clean, on=['vehicle_id', 'lap'], how='left')
    df = df.dropna(subset=['lap_time']).copy()
    print(f"   After merge: {len(df)} rows")

    if len(df) == 0:
        print("ERROR: No data after merge!")
        return None

    # === 8. BEST LAP ===
    best = df.groupby('vehicle_id')['lap_time'].min().reset_index()
    best = best.rename(columns={'lap_time': 'best_lap_time'})
    df = df.merge(best, on='vehicle_id', how='left')
    df['delta_lap'] = df['lap_time'] - df['best_lap_time']

    # === 9. FEATURES ===
    df['speed_avg'] = df.get('speed_kph', 180)
    df['throttle_avg'] = df.get('throttle', 0.7)

    # === 10. SAVE ===
    os.makedirs("data", exist_ok=True)
    df.to_parquet("data/processed_race.parquet", index=False)
    print(f"\nSUCCESS in {time.time() - start_time:.1f}s!")
    print(f"Saved {len(df)} rows to data/processed_race.parquet")
    return df

if __name__ == "__main__":
    df = load_and_clean()
    if df is not None:
        print("RUN: python src\\train_model.py")