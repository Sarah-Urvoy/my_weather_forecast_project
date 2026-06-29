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

# Find and download the clean Parquet file
print("Recherche du fichier de résultats sur S3...")
response = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix="predictions_result_large/")

parquet_file_key = None
for obj in response.get('Contents', []):
    if obj['Key'].endswith('.parquet'):
        parquet_file_key = obj['Key']
        break

if not parquet_file_key:
    print("Erreur : Aucun fichier Parquet trouvé dans predictions_result_large/")
    exit()

print(f"Téléchargement du fichier : {parquet_file_key}")
file_obj = s3.get_object(Bucket=BUCKET_NAME, Key=parquet_file_key)

# Load the Parquet file into a DataFrame
df = pd.read_parquet(io.BytesIO(file_obj['Body'].read()))

# Chronogical sorting is essential for time series data
df = df.sort_values(by="date_heure").reset_index(drop=True)

# Only keep the last 24 rows for visualization
df_plot = df.tail(24)

# Plot to visualize the actual temperature, baseline predictions, and Random Forest predictions
print("Génération du graphique...")
plt.figure(figsize=(14, 6))

plt.plot(df_plot['temperature_reelle'].values, label="Actual Temperature", color='black', linewidth=2)
plt.plot(df_plot['temperature_predite_Baseline'].values, label="Baseline (Moving Average)", color='orange', linestyle='--')
plt.plot(df_plot['temperature_predite_IA'].values, label="Random Forest Prediction (IA)", color='green', alpha=0.8)

plt.title("Weather Forecast Quality", fontsize=14)
plt.xlabel("Time (Successive Hours)", fontsize=12)
plt.ylabel("Temperature (°C)", fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)

plt.savefig("forecast_quality_large.png", dpi=300)
print("Graphique sauvegardé avec succès sous le nom 'forecast_quality_large.png' !")

plt.show()

# Calculating MAE and RMSE for both Baseline and Random Forest predictions
mae_ia = mean_absolute_error(df['temperature_reelle'], df['temperature_predite_IA'])
rmse_ia = np.sqrt(mean_squared_error(df['temperature_reelle'], df['temperature_predite_IA']))

mae_base = mean_absolute_error(df_plot['temperature_reelle'], df_plot['temperature_predite_Baseline'])
rmse_base = np.sqrt(mean_squared_error(df_plot['temperature_reelle'], df_plot['temperature_predite_Baseline']))

print("\n=========================================")
# Erreurs calculées sur ton ordinateur :
print(f"BASELINE (Moving Average) -> RMSE : {rmse_base:.2f} °C | MAE : {mae_base:.2f} °C")
print(f"RANDOM FOREST (IA)        -> RMSE : {rmse_ia:.2f} °C | MAE : {mae_ia:.2f} °C")
print("=========================================\n")