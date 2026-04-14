"""Deploy MLflow Production model to SageMaker endpoint."""
import boto3, mlflow.sagemaker, os

def deploy():
    model_name = os.environ.get("MLFLOW_MODEL_NAME", "churn-model")
    endpoint_name = os.environ.get("SAGEMAKER_ENDPOINT", "mlflow-pro-endpoint")
    region = os.environ.get("AWS_REGION", "us-east-1")
    role_arn = os.environ.get("SAGEMAKER_ROLE_ARN")
    image_uri = os.environ.get("SAGEMAKER_IMAGE_URI")

    mlflow.sagemaker.deploy(
        app_name=endpoint_name,
        model_uri=f"models:/{model_name}/Production",
        region_name=region,
        mode=mlflow.sagemaker.REPLACE_EXISTING,
        execution_role_arn=role_arn,
        image_url=image_uri,
        instance_type="ml.m5.xlarge",
        instance_count=2,
    )
    print(f"✅ Deployed to SageMaker endpoint: {endpoint_name}")

if __name__ == "__main__":
    deploy()
