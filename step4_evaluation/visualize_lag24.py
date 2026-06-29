import pandas as pd
import numpy as np
import boto3
import io
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# AWS CREDENTIALS (REPLACE WITH YOUR OWN CAMPUS/LAB CREDENTIALS)
ACCESS_KEY = "YOUR_AWS_ACCESS_KEY"
SECRET_KEY = "YOUR_AWS_SECRET_KEY"
SESSION_TOKEN = "YOUR_AWS_SESSION_TOKEN"

s3 = boto3.client('s3', aws_access_key_id=ACCESS_KEY, aws_secret_access_key=SECRET_KEY, aws_session_token=SESSION_TOKEN, region_name="us-east-1")
BUCKET_NAME = "mon-studio-emr-meteo-2026"

# Find and download the clean Parquet file
response = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix="processed_data_large/")
parquet_file_key = next(obj['Key'] for obj in response.get('Contents', []) if obj['Key'].endswith('.parquet'))

print(f"Downloading: {parquet_file_key}")
file_obj = s3.get_object(Bucket=BUCKET_NAME, Key=parquet_file_key)

# Load the Parquet file into a DataFrame
df = pd.read_parquet(io.BytesIO(file_obj['Body'].read()))

# Chronological sorting is essential for time series data
df = df.sort_values(by="date_heure").reset_index(drop=True)

# Feature engineering: Adding lag features for 1h, 2h, and 24h
print("Creating temporal lag features (1h, 2h, and 24h)...")
df['heure_jour'] = pd.to_datetime(df['date_heure']).dt.hour
df['temp_passee_1'] = df['temperature'].shift(1)
df['temp_passee_2'] = df['temperature'].shift(2)
df['temp_passee_24'] = df['temperature'].shift(24)

# Drop rows with NaN values due to lagging
df = df.dropna().reset_index(drop=True)

# Baseline prediction using the average of the last two hours
df['pred_baseline'] = (df['temp_passee_1'] + df['temp_passee_2']) / 2

# Chronological split configuration (80% / 20%)
features = ["heure_jour", "temp_passee_1", "temp_passee_2", "temp_passee_24", "humidite", "pression", "vitesse_vent", "couverture_nuageuse"]
X = df[features]
y = df['temperature']

# Split the dataset into training and testing sets (chronological split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Random Forest model training with Lag 24h
print("Training Random Forest model with Lag 24h...")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# Baseline predictions for comparison
baseline_test = df['pred_baseline'].iloc[X_test.index].values

# MAE and RMSE calculations
mae_ia = mean_absolute_error(y_test, pred_rf)
rmse_ia = np.sqrt(mean_squared_error(y_test, pred_rf))

mae_base = mean_absolute_error(y_test, baseline_test)
rmse_base = np.sqrt(mean_squared_error(y_test, baseline_test))

print("\n=========================================")
print("===   NEW RESULTS (WITH LAG 24H)      ===")
print("=========================================")
print(f"BASELINE (Moving Avg) -> RMSE : {rmse_base:.2f} °C | MAE : {mae_base:.2f} °C")
print(f"RANDOM FOREST (AI)    -> RMSE : {rmse_ia:.2f} °C | MAE : {mae_ia:.2f} °C")
print("=========================================\n")

# New plot to visualize the impact of Lag 24h on forecast quality
plt.figure(figsize=(14, 6))
plt.plot(y_test.values[-48:], label="Actual Temperature", color='black', linewidth=2)
plt.plot(baseline_test[-48:], label="Baseline (Moving Average)", color='orange', linestyle='--')
plt.plot(pred_rf[-48:], label="Random Forest Prediction + Lag 24h", color='green', alpha=0.8)

plt.title("Impact of Lag 24h on Forecast Quality", fontsize=13)
plt.xlabel("Time (Successive Hours)", fontsize=11)
plt.ylabel("Temperature (°C)", fontsize=11)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig("forecast_quality_lag24h.png", dpi=300)
plt.show()