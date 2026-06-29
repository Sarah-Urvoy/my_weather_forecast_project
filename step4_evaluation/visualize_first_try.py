import pandas as pd
import numpy as np
import boto3
import io
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# AWS CREDENTIALS (REPLACE WITH YOUR OWN CAMPUS/LAB CREDENTIALS)
ACCESS_KEY = "YOUR_AWS_ACCESS_KEY"
SECRET_KEY = "YOUR_AWS_SECRET_KEY"
SESSION_TOKEN = "YOUR_AWS_SESSION_TOKEN"

s3 = boto3.client(
    's3',
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=SECRET_KEY,
    aws_session_token=SESSION_TOKEN,
    region_name="us-east-1"
)

BUCKET_NAME = "mon-studio-emr-meteo-2026"

print("Searching for results file on S3 (First experiment)...")
response = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix="predictions_result/")

parquet_file_key = None
for obj in response.get('Contents', []):
    if obj['Key'].endswith('.parquet'):
        parquet_file_key = obj['Key']
        break

if not parquet_file_key:
    print("Error: No Parquet file found in predictions_result/")
    exit()

print(f"Downloading file: {parquet_file_key}")
file_obj = s3.get_object(Bucket=BUCKET_NAME, Key=parquet_file_key)
df = pd.read_parquet(io.BytesIO(file_obj['Body'].read()))

# Chronological sorting is essential for time series data
df = df.sort_values(by="date_heure").reset_index(drop=True)

# Detecting existing columns dynamically
col_ia = [c for c in df.columns if 'prediction' in c or 'predite' in c or 'IA' in c][0]
col_reel = [c for c in df.columns if 'reelle' in c or 'temperature' in c and c != col_ia][0]

# 🛠️ CORRECTION: If the baseline does not exist, compute it locally on the fly (Moving average of t-1 and t-2)
if not any('baseline' in c or 'Baseline' in c for c in df.columns):
    print("Baseline not found in the file. Computing moving average locally...")
    df['temperature_predite_Baseline'] = (df[col_reel].shift(1) + df[col_reel].shift(2)) / 2
    col_base = 'temperature_predite_Baseline'
else:
    col_base = [c for c in df.columns if 'Baseline' in c or 'baseline' in c][0]

# Drop missing values created by the local baseline shift window mechanism
df = df.dropna().reset_index(drop=True)

# Only keep the last 24 rows for chart visualization (One-day preview)
df_plot = df.tail(24)

print("Generating the chart...")
plt.figure(figsize=(14, 6))

plt.plot(df_plot[col_reel].values, label="Actual Temperature", color='black', linewidth=2)
plt.plot(df_plot[col_base].values, label="Baseline (Moving Average)", color='orange', linestyle='--')
plt.plot(df_plot[col_ia].values, label="First AI Model (Linear Regression)", color='green', alpha=0.8)

plt.title("Quality of First Forecast Experiment (Small Dataset - Linear Model)", fontsize=14)
plt.xlabel("Time (Successive Hours)", fontsize=12)
plt.ylabel("Temperature (°C)", fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)

plt.savefig("forecast_quality_first_try.png", dpi=300)
print("Chart successfully saved as 'forecast_quality_first_try.png'!")
plt.show()

# Calculating error metrics across the complete dataset
mae_ia = mean_absolute_error(df[col_reel], df[col_ia])
rmse_ia = np.sqrt(mean_squared_error(df[col_reel], df[col_ia]))

mae_base = mean_absolute_error(df[col_reel], df[col_base])
rmse_base = np.sqrt(mean_squared_error(df[col_reel], df[col_base]))

print("\n=========================================")
print("===     FIRST EXPERIMENT RESULTS      ===")
print("=========================================")
print(f"BASELINE (Moving Average) -> RMSE : {rmse_base:.2f} °C | MAE : {mae_base:.2f} °C")
print(f"FIRST AI MODEL           -> RMSE : {rmse_ia:.2f} °C | MAE : {mae_ia:.2f} °C")
print("=========================================\n")