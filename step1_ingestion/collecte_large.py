import requests
import json
import boto3

# 1. API configuration
url = "https://e6uw49pbah.execute-api.us-east-1.amazonaws.com/dev/weather/batch?station_id=GDN_01&limit=1000"
headers = {"Authorization": "Bearer STUDENT_TOKEN_2026"}

try:
    print("Test local : Appel de l'API REST...")
    response = requests.get(url, headers=headers)
    data = response.json()
    
    # 2. AWS CREDENTIALS (REPLACE WITH YOUR OWN CAMPUS/LAB CREDENTIALS)
    ACCESS_KEY = "YOUR_AWS_ACCESS_KEY"
    SECRET_KEY = "YOUR_AWS_SECRET_KEY"
    SESSION_TOKEN = "YOUR_AWS_SESSION_TOKEN"

    # 3. Direct upload to S3 from local VS Code
    s3 = boto3.client(
        's3',
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        aws_session_token=SESSION_TOKEN,
        region_name="us-east-1"
    )
    
    bucket_name = "mon-studio-emr-meteo-2026"
    file_name = "raw_weather_batch_large.json"
    
    print("Uploading JSON file to Amazon S3...")
    s3.put_object(
        Bucket=bucket_name,
        Key=file_name,
        Body=json.dumps(data, indent=4)
    )
    print("File uploaded successfully to S3!")

except Exception as e:
    print(f"Erreur : {e}")