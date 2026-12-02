import os
import time

import boto3

import shared.config  # noqa: F401 — load backend/.env


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip().strip('"').strip("'")


class S3Manager:
    def __init__(self):
        self.client = None
        self.bucket = ""
        self._connect()

    def _connect(self):
        """Read bucket and credentials from the environment on every connect."""
        self.client = boto3.client(
            "s3",
            region_name=_env("AWS_S3_REGION", "ap-south-1"),
            aws_access_key_id=_env("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=_env("AWS_SECRET_ACCESS_KEY"),
        )
        self.bucket = (
            _env("S3_BUCKET")
            or _env("S3_BUCKET_NAME")
            or "bank-ai-agent"
        )

    SUPPORTED_EXTENSIONS = (".csv", ".pdf", ".docx")

    def list_csv_files(self) -> list[str]:
        """List only CSV files (kept for backward compatibility)."""
        return [f for f in self.list_all_files() if f.lower().endswith(".csv")]

    def _list_once(self) -> list[str]:
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.lower().endswith(self.SUPPORTED_EXTENSIONS):
                    keys.append(key)
        return sorted(keys)

    def list_all_files(self) -> list[str]:
        """List all supported files: CSV, PDF, DOCX.

        A failed first call used to return [] and startup then reported 0 documents.
        Retry once with a fresh client before giving up.
        """
        last_error = None
        for attempt in range(2):
            try:
                return self._list_once()
            except Exception as e:
                last_error = e
                print(f"[S3] Error listing files (attempt {attempt + 1}/2): {e}")
                self._connect()
                if attempt == 0:
                    time.sleep(2)
        print(f"[S3] Could not list files: {last_error}")
        return []

    def download_file(self, key: str, local_path: str):
        self.client.download_file(self.bucket, key, local_path)

    def upload_file(self, local_path: str, key: str):
        self.client.upload_file(local_path, self.bucket, key)

    def get_s3_uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"
