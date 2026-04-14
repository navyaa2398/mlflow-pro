"""SNS alerting for drift events."""
import boto3, json, os

def send_drift_alert(drifted_features: list, results: dict):
    sns = boto3.client("sns", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    topic_arn = os.environ.get("SNS_TOPIC_ARN")
    if not topic_arn:
        print("SNS_TOPIC_ARN not set — skipping alert")
        return
    message = {
        "subject": "MLFlow Pro: Feature Drift Detected",
        "drifted_features": drifted_features,
        "details": results,
    }
    sns.publish(TopicArn=topic_arn, Message=json.dumps(message, indent=2),
                Subject="MLFlow Pro Drift Alert")
    print(f"Alert sent to SNS topic {topic_arn}")
