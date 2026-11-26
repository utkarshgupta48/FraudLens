import os
from pathlib import Path
import boto3
from botocore.exceptions import ClientError

S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")


def _local_dir() -> Path:
    data_dir = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
    upload_dir = data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def _s3_client():
    # No AWS keys here: on EC2, boto3 automatically uses the attached IAM Role.
    return boto3.client("s3", region_name=AWS_REGION)


def save_file(key: str, data: bytes) -> str:
    """Save file bytes to S3 if S3_BUCKET is set, otherwise save locally."""
    if S3_BUCKET:
        _s3_client().put_object(Bucket=S3_BUCKET, Key=key, Body=data)
        return f"s3://{S3_BUCKET}/{key}"
    path = _local_dir() / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def get_file(key: str) -> bytes | None:
    """Read file bytes from S3 or local storage."""
    if S3_BUCKET:
        try:
            obj = _s3_client().get_object(Bucket=S3_BUCKET, Key=key)
            return obj["Body"].read()
        except ClientError:
            return None
    path = _local_dir() / key
    return path.read_bytes() if path.exists() else None


def delete_file(key: str) -> None:
    """Delete file from S3 or local storage."""
    if S3_BUCKET:
        try:
            _s3_client().delete_object(Bucket=S3_BUCKET, Key=key)
        except ClientError:
            pass
    else:
        (_local_dir() / key).unlink(missing_ok=True)