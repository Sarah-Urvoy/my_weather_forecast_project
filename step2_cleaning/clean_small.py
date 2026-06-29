import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_timestamp, explode

def main():
    # 1. Spark Session Initialization
    spark = SparkSession.builder \
        .appName("NettoyageDonneesMeteo") \
        .getOrCreate()

    print("Spark Session initialized successfully.")

    # ⚠️ COPY YOUR S3 BUCKET NAME HERE
    BUCKET_NAME = "mon-studio-emr-meteo-2026"
    
    input_path = f"s3://{BUCKET_NAME}/raw_weather_batch_1.json"
    output_path = f"s3://{BUCKET_NAME}/processed_data/"

    print(f"Reading raw file from: {input_path}")

    # 2. Reading the JSON file (in multiline mode)
    df_raw = spark.read.option("multiline", "True").json(input_path)

    print("Flattening the JSON structure (Exploding the 'records' array)...")
    
    # 3. Extracting objects from the 'records' list into distinct Spark rows
    df_exploded = df_raw.select(explode(col("records")).alias("measurement"))

    # 4. Now fields inside the 'measurement' object can be selected and extracted
    print("Extracting and casting columns for the AI model...")
    df_cleaned = df_exploded.select(
        col("measurement.station_id").alias("station"),
        to_timestamp(col("measurement.timestamp")).alias("date_heure"),
        col("measurement.temperature").cast("float").alias("temperature"),
        col("measurement.humidity").cast("float").alias("humidite"),
        col("measurement.pressure").cast("float").alias("pression"),
        col("measurement.wind_speed").cast("float").alias("vitesse_vent"),
        col("measurement.rain_mm").cast("float").alias("pluie_mm"),
        col("measurement.cloud_cover").cast("int").alias("couverture_nuageuse")
    )

    # 5. Filtering out invalid values (safety measure for the AI)
    df_cleaned = df_cleaned.filter(col("temperature").isNotNull())

    print("Preview of the extracted and cleaned data:")
    df_cleaned.show(5, truncate=False)

    # 6. Final save in Parquet format
    print(f"Writing in Parquet format to: {output_path}")
    df_cleaned.write \
        .mode("overwrite") \
        .parquet(output_path)

    print("Step 2 completed successfully! The 'processed_data' folder has been created.")
    
    spark.stop()

if __name__ == "__main__":
    main()