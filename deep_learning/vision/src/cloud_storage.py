"""
Cloud storage integration for saving checkpoints and outputs.
Supports Google Cloud Storage with fallback to local storage.
"""

import os
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Optional GCS dependency
try:
    from google.cloud import storage
    GCS_AVAILABLE = True
except ImportError:
    GCS_AVAILABLE = False
    logger.warning("google-cloud-storage not installed. Using local storage only.")


class CloudStorage:
    """Cloud storage abstraction for saving checkpoints."""

    def __init__(
        self,
        use_gcs: bool = False,
        gcs_bucket: Optional[str] = None,
        gcs_prefix: str = "lora-checkpoints",
        gcs_credentials_path: Optional[str] = None
    ):
        """
        Initialize cloud storage.

        Args:
            use_gcs: Enable GCS upload
            gcs_bucket: GCS bucket name (e.g., 'my-ml-models')
            gcs_prefix: Prefix/folder in bucket (e.g., 'lora-checkpoints')
            gcs_credentials_path: Path to GCS credentials JSON (optional, uses default auth)
        """
        self.use_gcs = use_gcs and GCS_AVAILABLE
        self.gcs_bucket_name = gcs_bucket
        self.gcs_prefix = gcs_prefix
        self.client = None
        self.bucket = None

        if self.use_gcs:
            self._setup_gcs(gcs_credentials_path)

    def _setup_gcs(self, credentials_path: Optional[str] = None):
        """Setup GCS client."""
        if not GCS_AVAILABLE:
            logger.error("google-cloud-storage not installed. Cannot use GCS.")
            self.use_gcs = False
            return

        if not self.gcs_bucket_name:
            logger.error("GCS bucket name not provided. Cannot use GCS.")
            self.use_gcs = False
            return

        try:
            # Set credentials if provided
            if credentials_path and os.path.exists(credentials_path):
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path
                logger.info(f"Using GCS credentials from: {credentials_path}")

            # Initialize client
            self.client = storage.Client()
            self.bucket = self.client.bucket(self.gcs_bucket_name)

            # Test access
            if not self.bucket.exists():
                logger.error(f"GCS bucket '{self.gcs_bucket_name}' does not exist")
                self.use_gcs = False
            else:
                logger.info(f"✓ Connected to GCS bucket: {self.gcs_bucket_name}")

        except Exception as e:
            logger.error(f"Failed to setup GCS: {e}")
            self.use_gcs = False

    def upload_directory(
        self,
        local_dir: str,
        remote_path: Optional[str] = None,
        include_patterns: Optional[list[str]] = None
    ) -> bool:
        """
        Upload entire directory to cloud storage.

        Args:
            local_dir: Local directory to upload
            remote_path: Remote path (if None, uses basename of local_dir)
            include_patterns: File patterns to include (e.g., ['*.safetensors', '*.yaml'])

        Returns:
            Success status
        """
        if not self.use_gcs:
            logger.info(f"GCS disabled. Files remain at: {local_dir}")
            return True

        local_path = Path(local_dir)
        if not local_path.exists():
            logger.error(f"Local directory not found: {local_dir}")
            return False

        # Determine remote path
        if remote_path is None:
            remote_path = local_path.name

        full_remote_path = f"{self.gcs_prefix}/{remote_path}".strip("/")

        try:
            uploaded_count = 0

            # Collect files to upload
            files_to_upload = []
            for file_path in local_path.rglob("*"):
                if file_path.is_file():
                    # Check include patterns if provided
                    if include_patterns:
                        if not any(file_path.match(pattern) for pattern in include_patterns):
                            continue
                    files_to_upload.append(file_path)

            logger.info(f"Uploading {len(files_to_upload)} files to gs://{self.gcs_bucket_name}/{full_remote_path}/")

            # Upload files
            for file_path in files_to_upload:
                relative_path = file_path.relative_to(local_path)
                blob_name = f"{full_remote_path}/{relative_path}".replace("\\", "/")

                blob = self.bucket.blob(blob_name)
                blob.upload_from_filename(str(file_path))
                uploaded_count += 1

                logger.info(f"  ✓ Uploaded: {relative_path}")

            logger.info(f"✓ Uploaded {uploaded_count} files to GCS")
            logger.info(f"  Location: gs://{self.gcs_bucket_name}/{full_remote_path}/")

            return True

        except Exception as e:
            logger.error(f"Failed to upload to GCS: {e}")
            return False

    def upload_file(self, local_file: str, remote_path: Optional[str] = None) -> bool:
        """
        Upload single file to cloud storage.

        Args:
            local_file: Local file path
            remote_path: Remote path (if None, uses basename)

        Returns:
            Success status
        """
        if not self.use_gcs:
            logger.info(f"GCS disabled. File remains at: {local_file}")
            return True

        local_path = Path(local_file)
        if not local_path.exists():
            logger.error(f"Local file not found: {local_file}")
            return False

        # Determine remote path
        if remote_path is None:
            remote_path = local_path.name

        blob_name = f"{self.gcs_prefix}/{remote_path}".strip("/")

        try:
            blob = self.bucket.blob(blob_name)
            blob.upload_from_filename(str(local_path))

            logger.info(f"✓ Uploaded file to: gs://{self.gcs_bucket_name}/{blob_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to upload file to GCS: {e}")
            return False

    def get_gcs_url(self, remote_path: str) -> str:
        """Get GCS URL for a path."""
        blob_name = f"{self.gcs_prefix}/{remote_path}".strip("/")
        return f"gs://{self.gcs_bucket_name}/{blob_name}"


def create_cloud_storage_from_config(config) -> CloudStorage:
    """Create CloudStorage instance from config."""
    use_gcs = getattr(config, 'use_gcs', False)
    gcs_bucket = getattr(config, 'gcs_bucket', None)
    gcs_prefix = getattr(config, 'gcs_prefix', 'lora-checkpoints')
    gcs_credentials = getattr(config, 'gcs_credentials_path', None)

    return CloudStorage(
        use_gcs=use_gcs,
        gcs_bucket=gcs_bucket,
        gcs_prefix=gcs_prefix,
        gcs_credentials_path=gcs_credentials
    )
