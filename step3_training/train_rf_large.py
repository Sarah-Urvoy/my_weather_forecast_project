import sys
from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import col, hour, lag, row_number
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

def main():
    # 1. Spark Session Initialization
    spark = SparkSession.builder \
        .appName("EntrainementIA_Meteo_Avance") \
        .getOrCreate()

    BUCKET_NAME = "mon-studio-emr-meteo-2026"
    
    input_path = f"s3://{BUCKET_NAME}/processed_data_large/"
    model_output_path = f"s3://{BUCKET_NAME}/meteo_model_large/"

    print(f"Reading cleaned data from: {input_path}")
    df = spark.read.parquet(input_path)

    # 2. TEMPORAL FEATURE ENGINEERING
    print("Computing temporal features (Hour and Lag values)...")
    df_features = df.withColumn("hour_of_day", hour(col("date_heure")))
    
    window_spec = Window.orderBy("date_heure")
    df_features = df_features.withColumn("past_temp_1", lag(col("temperature"), 1).over(window_spec))
    df_features = df_features.withColumn("past_temp_2", lag(col("temperature"), 2).over(window_spec))
    
    df_features = df_features.filter(col("past_temp_1").isNotNull() & col("past_temp_2").isNotNull())

    # 3. BASELINE MODEL: Moving Average
    df_features = df_features.withColumn(
        "pred_baseline", 
        (col("past_temp_1") + col("past_temp_2")) / 2
    )

    # 4. VECTOR ASSEMBLY FOR THE AI
    features_cols = ["hour_of_day", "past_temp_1", "past_temp_2", "humidite", "pression", "vitesse_vent", "couverture_nuageuse"]
    
    assembler = VectorAssembler(inputCols=features_cols, outputCol="features")
    df_vector = assembler.transform(df_features)
    
    df_data = df_vector.select("features", col("temperature").alias("label"), "pred_baseline", "date_heure")

    # 5. ULTRA-ROBUST CHRONOLOGICAL DATA SPLIT
    print("Performing chronological Train/Test split (80/20) without RDD...")
    
    # Stably index each row from 1 to N
    df_indexed = df_data.withColumn("idx", row_number().over(Window.orderBy("date_heure")))
    
    total_rows = df_indexed.count()
    train_limit = int(total_rows * 0.8)
    
    # Clean split
    train_data = df_indexed.filter(col("idx") <= train_limit).drop("idx")
    test_data = df_indexed.filter(col("idx") > train_limit).drop("idx")

    print(f"Training on {train_data.count()} rows. Testing on {test_data.count()} rows.")

    # 6. MODEL TRAINING (Random Forest Regression)
    print("Training Random Forest Regression model...")
    rf = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=50, seed=42)
    rf_model = rf.fit(train_data)

    # 7. ERROR EVALUATION VS BASELINE
    predictions = rf_model.transform(test_data)
    
    evaluator_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    evaluator_mae = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="mae")
    
    rmse_rf = evaluator_rmse.evaluate(predictions)
    mae_rf = evaluator_mae.evaluate(predictions)
    
    evaluator_baseline_rmse = RegressionEvaluator(labelCol="label", predictionCol="pred_baseline", metricName="rmse")
    rmse_base = evaluator_baseline_rmse.evaluate(predictions)

    print("\n=========================================")
    print("=== EXPECTED OUTPUT (RÉSULTATS DE L'IA) ===")
    print("=========================================")
    print(f"MOVING AVERAGE BASELINE -> RMSE : {rmse_base:.2f} °C")
    print(f"RANDOM FOREST MODEL     -> RMSE : {rmse_rf:.2f} °C")
    print(f"RANDOM FOREST MODEL     -> MAE  : {mae_rf:.2f} °C")
    print("=========================================\n")

    # 8. SAVING THE MODEL TO S3
    print(f"Saving model to: {model_output_path}")
    rf_model.write().overwrite().save(model_output_path)

    print("Step 3 completed successfully!")
    spark.stop()

if __name__ == "__main__":
    main()