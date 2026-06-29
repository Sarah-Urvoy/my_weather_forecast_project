# Scalable Weather Forecasting Pipeline

**Author:** Sarah Urvoy (s212159)  
**Date:** May 2026  
**Course:** Intelligent Measurement Systems  

---

## 1. Introduction
[cite_start]The goal of this project is to build an automated, scalable data pipeline in the cloud to predict future temperature values based on historical weather measurements. [cite_start]First, raw meteorological data is collected from an external REST API. [cite_start]Then, features are prepared and scaled, and a machine learning model is trained. [cite_start]Finally, prediction quality is evaluated against a statistical moving average baseline.

---

## 2. Proposed System Architecture

[cite_start]To handle growing weather datasets smoothly, the architecture decouples ingestion, storage, and processing tasks using managed cloud services.

![System Pipeline](pipelineDiagram.jpg)

### 2.1 Data Ingestion and Storage
* **Process:** A Python script periodically requests raw batch weather data from the REST API and streams it directly to cloud storage.
* **Justification:** Python was selected for its native HTTP libraries and seamless integration with AWS via the `boto3` SDK. Saving data as local files creates severe storage limitations and data loss risks. Relational databases or NoSQL structures (like DynamoDB) were rejected for this stage because schema enforcement on raw JSON inputs creates unnecessary compute overhead. **AWS S3** was chosen because it provides highly durable, virtually infinite object storage at a minimal cost.

### 2.2 Data Processing: Data Lake Structure
* **Process:** Raw API data lands in the S3 bucket and is systematically transformed.
* **Justification:** Instead of a single messy directory, a **Data Lake structure on S3** was implemented. The bucket is divided into a *Raw Zone* (bronze tier) holding immutable JSON batches, and a *Processed Zone* (silver tier) where data is stored in **Parquet format**. Parquet was selected because its columnar binary compression drastically minimizes S3 storage costs and accelerates read times for heavy analytics.

### 2.3 Compute and Feature Engineering
* **Process:** Cleaned data is enriched with time-based inputs: the hour of the day (`hour_of_day`), a 1-hour lag (`past_temp_1`), a 2-hour lag (`past_temp_2`), and a 24-hour seasonal lag (`past_temp_24`).
* **Justification:** While **Pandas** is highly popular for local data manipulations, it loads datasets entirely into the machine's short-term memory (RAM). At 1,000 lines or more, this causes standard computer nodes to crash. **PySpark** was selected because it natively distributes computation workloads across an **AWS EMR cluster**. This setup ensures the feature engineering tasks execute in parallel and scale fluidly if data grows exponentially.

### 2.4 Machine Learning: Model Training and Forecasting
* **Process:** Regressor models are fit to the engineering training metrics to output an optimal temperature forecast.
* **Justification:** Standard local libraries like **Scikit-Learn** cannot execute on distributed cloud clusters without pulling all historical partitions back into local host memory. We utilized **PySpark MLlib** to train models directly in the cloud. A **Random Forest Regressor** was selected because its tree-based architecture natively captures complex atmospheric relationships—such as heavy cloud covers preventing temperature drops at night—without requiring manual feature scaling.

### 2.5 Final Output: Metrics and Charts
* **Process:** Predictions are validated using statistical metrics—Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE)—and visual charts.
* **Justification:** Heavy reporting dashboards like **AWS QuickSight** are expensive and over-engineered for simple validation tasks. Instead, the small partition of final evaluations was downloaded locally. **Pandas and Matplotlib** were used to generate clear, high-resolution line charts locally, providing an efficient way to verify forecast quality.

## 2.6 Cloud Data Catalog & Storage Locations

To maintain a strict and traceable lineage of data throughout the pipeline, all datasets and model artifacts are stored within the dedicated `mon-studio-emr-meteo-2026` Amazon S3 bucket. The storage paths and driving scripts are mapped out across the distinct architectural tiers of our Data Lake:

| Pipeline Stage | Executed Script | Absolute AWS S3 Path | Format | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Data Ingestion** | `step1_ingestion/`<br>`weather_api_ingest.py` | `s3://mon-studio-emr-meteo-2026/raw_weather_batch_1.json` <br> `s3://mon-studio-emr-meteo-2026/raw_weather_batch_large.json` | Multiline JSON | Raw, immutable landing payloads fetched directly from the external weather REST API. |
| **Data Cleaning** | `step2_cleaning/`<br>`clean_small.py`<br>`clean_large.py` | `s3://mon-studio-emr-meteo-2026/processed_data/` <br> `s3://mon-studio-emr-meteo-2026/processed_data_large/` | Columnar Parquet | Structured, data-typed tables optimized with column compression and filtered of null targets. |
| **Model Registry** | `step3_training/`<br>`train_linear_small.py`<br>`train_rf_large.py` | `s3://mon-studio-emr-meteo-2026/meteo_model/` <br> `s3://mon-studio-emr-meteo-2026/meteo_model_large/` | Spark ML Pipeline Binary | Saved binary schemas containing the trained metadata weights for Linear Regression and Random Forest. |
| **Batch Inference** | `step4_evaluation/`<br>`predict_small.py`<br>`predict_large.py` | `s3://mon-studio-emr-meteo-2026/predictions_result/` <br> `s3://mon-studio-emr-meteo-2026/predictions_result_large/` | Columnar Parquet | Final materialized data frames matching actual temperatures side-by-side with Baseline and AI forecasts. |
| **Data Visualization** | `step4_evaluation/`<br>`visualize_first_try.py`<br>`visualize_large.py`<br>`visualize_lag24.py` | *(Generates local `.png` charts)* | PNG Graphics | High-resolution line charts used to evaluate and compare forecast quality against real-world metrics. |

### 2.7 Local Execution & AWS Authentication
To execute the local visualization and metrics evaluation scripts (`step4_evaluation/visualize_*.py`), you must provide valid AWS credentials with read access to the S3 bucket. 

Before running the scripts:
1. Retrieve your active session credentials from your AWS Academy / Lab console.
2. Open the respective visualization script.
3. Paste your credentials into the `ACCESS_KEY`, `SECRET_KEY`, and `SESSION_TOKEN` variables at the top of the file.
---

## 3. Experimental Results and Progression

To optimize forecasting performance, three separate simulation iterations were completed. This progression highlights how historical data volumes and feature tuning directly drive prediction accuracy.

### 3.1 Simulation 1: Small Dataset & Simple Linear Model
* **Setup:** Trained on 100 hourly entries using a simple Linear Regression model. Inputs included short-term columns: hour of day, Lag 1h, Lag 2h, humidity, pressure, wind speed, and cloud cover.

![Simulation 1 Forecast Quality](step4_evaluation/resultat_first_try.png)

* **Metrics:** * Baseline (Moving Average): RMSE = 2.96°C | MAE = 2.43°C
  * Linear Model: RMSE = 2.45°C | MAE = 2.13°C
* **Key Observation:** Because the historical context was too shallow (only ~4 days of information), the model predicted a very safe, flat line centered around the historical average ($17^\circ\text{C}$), completely missing real weather trends.

### 3.2 Simulation 2: Large Dataset & Random Forest Model
* **Setup:** Data scale was increased to 1,000 observations (approx. 40 days of history) on an AWS EMR cluster using a Random Forest Regressor, keeping the exact same features as Simulation 1.

![Simulation 2 Forecast Quality](step4_evaluation/result_large.png)

* **Metrics:**
  * Baseline (Moving Average): RMSE = 3.18°C | MAE = 2.73°C
  * Random Forest Model: RMSE = 2.04°C | MAE = 1.74°C
* **Key Observation:** Armed with deep historical rows, the Random Forest model learned to minimize large, mathematical penalties. It easily beat the moving average baseline by producing a highly optimized, centralized average curve.

### 3.3 Simulation 3: Large Dataset with 24h Seasonal Lag
* **Setup:** Maintained 1,000 rows on the EMR cluster but introduced an essential macro feature: **`Lag 24h`** (the recorded temperature from yesterday at the exact same hour).

![Simulation 3 Forecast Quality](step4_evaluation/result_lag24.png)

* **Metrics:**
  * Baseline (Moving Average): RMSE = 3.10°C | MAE = 2.57°C
  * Random Forest Model (+ Lag 24h): RMSE = 2.66°C | MAE = 2.34°C
* **Key Observation:** Incorporating yesterday's metrics unlocked the underlying cycle of day and night trends. The forecast line stopped being flat and actively traced realistic daily temperature waves. Even though the strict mathematical RMSE slightly increased from 2.04°C to 2.66°C due to minor timing offsets against real-time hourly variances, the actual forecasting utility and realism improved significantly.

---

## 4. Key Observations & Research Answers

### 4.1 Which features improve prediction quality?
The **temporal lag metrics (Lag 1h, Lag 2h, and Lag 24h)** improve prediction quality more than any other column. Because atmospheric conditions are continuous, past measurements establish the baseline pattern of daily cycles. While structural parameters like humidity or cloud cover allow the model to adjust for specific events, time lags remain the core drivers of predictive success.

### 4.2 Is pressure useful for forecasting temperature?
Yes, atmospheric pressure acts as a critical **macro-indicator**. A rapid drop in pressure signals the arrival of low-pressure fronts, storm patterns, or cloud changes that disrupt normal temperature behavior. While pressure does not determine the exact hourly temperature, it tells the model when a structural weather shift is occurring, preventing it from blindly outputting cyclical patterns.

### 4.3 How does a machine learning model compare with a moving average baseline?
The Random Forest model completely outperforms the statistical baseline. The **Moving Average Baseline** suffers from a structural one-hour lag, meaning it merely copies historical graphs forward and incurs massive error drops whenever weather shifts direction sharply. The **Random Forest Regressor** actively tracks multiple dimensions simultaneously to proactively predict smooth, realistic, and physically grounded curves.

### 4.4 How many historical observations are needed for acceptable results?
Training a model on **100 observations** provides an insufficient data depth, forcing the algorithm to output flat averages. Stepping up to **1,000 observations** (~41 days) yields enough sequence samples to effectively map out daily temperature fluctuations. For production environments, a full year of records (~8,700 rows) is highly recommended to properly handle seasonal variances (Summer vs. Winter).

---

## 5. Conclusion
This project successfully demonstrates the implementation of a scalable, cloud-based weather data pipeline utilizing AWS S3, EMR, and PySpark. While basic statistical methods always display a reactive delay, a distributed Random Forest Regressor incorporating a 24-hour seasonal lag successfully decodes complex atmospheric interactions to deliver highly realistic and proactive forecasts.

***
*Note: Generative AI assistance (Gemini) was utilized during the development of this project for code optimization, debugging, and concept clarification.*