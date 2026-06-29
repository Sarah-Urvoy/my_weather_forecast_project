import sys
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

def main():
    # 1. Spark Session Initialization
    spark = SparkSession.builder \
        .appName("EntrainementModeleMeteo") \
        .getOrCreate()

    BUCKET_NAME = "mon-studio-emr-meteo-2026"
    
    input_path = f"s3://{BUCKET_NAME}/processed_data/"
    model_output_path = f"s3://{BUCKET_NAME}/meteo_model/"

    print(f"Reading cleaned data from: {input_path}")
    # Reading the Parquet format generated during Step 2
    df = spark.read.parquet(input_path)

    # 2. Variable Preparation (Features)
    # PySpark requires all input columns to be packed into a single vector for the AI model.
    # We use humidity, pressure, and cloud cover to guess the temperature.
    features_cols = ["humidite", "pression", "couverture_nuageuse"]
    
    assembler = VectorAssembler(inputCols=features_cols, outputCol="features")
    df_vector = assembler.transform(df)

    # Selecting features and the target variable ("label" -> what we want to predict: temperature)
    df_data = df_vector.select("features", col("temperature").alias("label"))

    # 3. Data Splitting (80% for training, 20% for testing)
    train_data, test_data = df_data.randomSplit([0.8, 0.2], seed=42)

    print(f"Training on {train_data.count()} rows. Testing on {test_data.count()} rows.")

    # 4. Model Creation and Training (Linear Regression)
    lr = LinearRegression(featuresCol="features", labelCol="label")
    print("Training the AI model...")
    lr_model = lr.fit(train_data)

    # 5. Model Evaluation on Test Data
    predictions = lr_model.transform(test_data)
    
    evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    rmse = evaluator.evaluate(predictions)
    
    print(f"--- MODEL EVALUATION RESULTS ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} degrees")
    print(f"Intercept (Constant): {lr_model.intercept:.2f}")
    print(f"Coefficients: {lr_model.coefficients}")

    # 6. Saving the trained model to S3 for later use
    print(f"Saving model to: {model_output_path}")
    lr_model.write().overwrite().save(model_output_path)

    print("Step 3 completed successfully!")
    spark.stop()

if __name__ == "__main__":
    from pyspark.sql.functions import col # Local import to prevent execution errors
    main()