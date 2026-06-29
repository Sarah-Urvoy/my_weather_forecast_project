import sys
from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import col, hour, lag, round
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressionModel

def main():
    # 1. Spark Session Initialization
    spark = SparkSession.builder \
        .appName("Inference_Meteo_Large") \
        .getOrCreate()

    print("Spark Session initialized.")

    BUCKET_NAME = "mon-studio-emr-meteo-2026"
    
    input_path = f"s3://{BUCKET_NAME}/processed_data_large/"
    model_path = f"s3://{BUCKET_NAME}/meteo_model_large/"
    output_predictions_path = f"s3://{BUCKET_NAME}/predictions_result_large/"

    # 2. Loading data and RF model
    df = spark.read.parquet(input_path)
    model = RandomForestRegressionModel.load(model_path)

    # 3. Same temporal features as during the training
    df_features = df.withColumn("hour_of_day", hour(col("date_heure")))
    
    window_spec = Window.orderBy("date_heure")
    df_features = df_features.withColumn("past_temp_1", lag(col("temperature"), 1).over(window_spec))
    df_features = df_features.withColumn("past_temp_2", lag(col("temperature"), 2).over(window_spec))
    
    df_features = df_features.filter(col("past_temp_1").isNotNull() & col("past_temp_2").isNotNull())

    # Baseline (Moving Average)
    df_features = df_features.withColumn("pred_baseline", (col("past_temp_1") + col("past_temp_2")) / 2)

    # 4. Vector Assembly for the AI
    features_cols = ["hour_of_day", "past_temp_1", "past_temp_2", "humidite", "pression", "vitesse_vent", "couverture_nuageuse"]
    assembler = VectorAssembler(inputCols=features_cols, outputCol="features")
    df_vector = assembler.transform(df_features)

    # 5. Computing Predictions
    print("Computing predictions...")
    predictions = model.transform(df_vector)

    # 6. Cleaning and Formatting Final Results (Gold Zone)
    result_df = predictions.select(
        col("station"),
        col("date_heure"),
        col("temperature").alias("actual_temperature"),
        round(col("pred_baseline"), 2).alias("predicted_temperature_Baseline"),
        round(col("prediction"), 2).alias("predicted_temperature_AI")
    )

    print("Preview of the final predictions:")
    result_df.show(5, truncate=False)

    # 7. Saving to S3
    print(f"Saving results to: {output_predictions_path}")
    result_df.write.mode("overwrite").parquet(output_predictions_path)

    print("Predict_large completed successfully!")
    spark.stop()

if __name__ == "__main__":
    main()