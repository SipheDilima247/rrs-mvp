# data_check.py
import pandas as pd
import os

print("STEP 1: Checking data folder...")
if not os.path.exists("data"):
    print("ERROR: 'data' folder not found! Create it and put your files inside.")
    input("Press Enter to exit...")
    exit()

print("STEP 2: Looking for files...")
tele_file = "data/telemetry_2024_cota.csv"
lap_file = "data/lap_times_2024_cota.csv"

if not os.path.exists(tele_file):
    print(f"ERROR: {tele_file} NOT FOUND!")
    print("Download from: https://trddev.com/hackathon-2025/")
    input("Press Enter to exit...")
    exit()

if not os.path.exists(lap_file):
    print(f"ERROR: {lap_file} NOT FOUND!")
    input("Press Enter to exit...")
    exit()

print("STEP 3: Reading telemetry CSV...")
df1 = pd.read_csv(tele_file)  # ← CSV, NOT EXCEL
print("Telemetry Columns:")
print(df1.columns.tolist())
print(f"Rows: {len(df1)}")

print("\nSTEP 4: Reading lap times CSV...")
df2 = pd.read_csv(lap_file)  # ← CSV, NOT EXCEL
print("Lap Times Columns:")
print(df2.columns.tolist())
print(f"Rows: {len(df2)}")

print("\nSUCCESS: CSV DATA LOADED. READY FOR MVP!")
input("\nPress Enter to exit...")