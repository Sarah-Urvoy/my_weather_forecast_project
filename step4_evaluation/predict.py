import sys
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegressionModel
from pyspark.sql.functions import col, round

def main():
    # 1. Spark Session Initialization
    spark = SparkSession.builder \
        .appName("InferenceMeteo") \
        .getOrCreate()

    BUCKET_NAME = "mon-studio-emr-meteo-2026"
    
    data_path = f"s3://{BUCKET_NAME}/processed_data/"
    model_path = f"s3://{BUCKET_NAME}/meteo_model/"
    output_predictions_path = f"s3://{BUCKET_NAME}/predictions_result/"

    print("Loading data and AI model from S3...")
    df = spark.read.parquet(data_path)
    
    # Loading the trained model from Step 3
    model = LinearRegressionModel.load(model_path)

    # 2. Variable Preparation (Features) identical to training
    features_cols = ["humidite", "pression", "couverture_nuageuse"]
    assembler = VectorAssembler(inputCols=features_cols, outputCol="features")
    df_vector = assembler.transform(df)

    # 3. Applying the model to obtain predictions
    print("Computing weather predictions...")
    predictions = model.transform(df_vector)

    # 4. Selecting and formatting results for display
    result_df = predictions.select(
        col("station"),
        col("date_heure"),
        col("temperature").alias("temperature_reelle"),
        round(col("prediction"), 2).alias("temperature_predite_IA")
    )

    # Displaying the first 10 predictions in the logs
    print("=== AI PREDICTIONS PREVIEW ===")
    result_df.show(10, truncate=False)

    # 5. Saving results to S3 (Gold Zone / Analytics of your Data Lake)
    print(f"Saving predictions to: {output_predictions_path}")
    result_df.write.mode("overwrite").parquet(output_predictions_path)

    # Note: Keep column aliases exactly as they are so your 'visualize.py' 
    # auto-detection doesn't break when looking for 'temperature_reelle' and 'IA'
    print("Step 4 completed successfully!")
    spark.stop()

if __name__ == "__main__":
    main()