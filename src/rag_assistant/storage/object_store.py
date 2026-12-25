"""S3 / MinIO object store adapter and upload validation helpers."""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import tempfile
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from rag_assistant.config import Settings, get_settings
from rag_assistant.ingestion.extractors import SUPPORTED_EXTENSIONS

logger = logging.getLogger("rag_assistant.storage")

MAX_FILENAME_LENGTH = 180
_SAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}

DEFAULT_CONTENT_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}

ALLOWED_CONTENT_TYPES_BY_EXT: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf", "application/octet-stream"}),
    ".docx": frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/octet-stream",
        }
    ),
    ".txt": frozenset({"text/plain", "application/octet-stream"}),
    ".md": frozenset({"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"}),
}


class StorageError(Exception):
    """Raised when an object storage operation fails unexpectedly."""


class InvalidUploadError(ValueError):
    """Raised when upload metadata violates filename, extension, or MIME rules."""


class UploadTooLargeError(ValueError):
    """Raised when upload size exceeds the configured maximum."""


@dataclass(frozen=True)
class ObjectMetadata:
    """Metadata returned from an object store HEAD check."""

    content_length: int
    content_type: str | None = None
    etag: str | None = None


class ObjectStore(Protocol):
    """Protocol implemented by S3/MinIO and test fake object stores."""

    bucket: str

    def create_presigned_upload_url(
        self,
        *,
        object_key: str,
        content_type: str,
        content_length: int,
        expires_in: int,
    ) -> str: ...

    def create_presigned_download_url(
        self,
        *,
        object_key: str,
        filename: str,
        expires_in: int,
    ) -> str: ...

    def head_object(self, object_key: str) -> ObjectMetadata | None: ...

    def download_to_temp(self, object_key: str, *, suffix: str = "") -> Path: ...

    def delete_object(self, object_key: str) -> None: ...


def sanitize_filename(filename: str) -> str:
    """Validate and sanitize a user-supplied filename to prevent path traversal."""
    if not filename or not filename.strip():
        raise InvalidUploadError("Filename must not be empty.")
    if "\x00" in filename:
        raise InvalidUploadError("Filename contains invalid null byte.")

    # Reject explicit path separators or traversal segments rather than silently stripping them.
    if "/" in filename or "\\" in filename:
        raise InvalidUploadError("Filename must not contain path separators.")
    stripped = filename.strip()
    if stripped in {".", ".."} or stripped.startswith("."):
        raise InvalidUploadError("Filename is not allowed.")

    path = Path(stripped)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise InvalidUploadError(f"Unsupported file type {ext or '<none>'!r}; allowed: {allowed}.")

    stem = _SAFE_FILENAME_CHARS.sub("_", path.stem).strip("._-")
    if not stem:
        stem = "document"
    max_stem = MAX_FILENAME_LENGTH - len(ext)
    sanitized = f"{stem[:max_stem]}{ext}"
    if ".." in sanitized:
        sanitized = sanitized.replace("..", "_")
    return sanitized


def validate_upload_metadata(
    *,
    filename: str,
    file_size_bytes: int,
    content_type: str | None = None,
    max_upload_mb: int | None = None,
) -> tuple[str, str]:
    """Validate filename, extension, size, and MIME type; return (sanitized_name, content_type)."""
    sanitized = sanitize_filename(filename)
    ext = Path(sanitized).suffix.lower()

    if file_size_bytes <= 0:
        raise InvalidUploadError("File size must be greater than 0 bytes.")
    limit_mb = get_settings().max_upload_mb if max_upload_mb is None else max_upload_mb
    max_bytes = limit_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise UploadTooLargeError(
            f"File size ({file_size_bytes} bytes) exceeds the maximum allowed size of {limit_mb} MB."
        )

    if content_type is None or not content_type.strip():
        resolved_type = DEFAULT_CONTENT_TYPES[ext]
    else:
        normalized_type = content_type.split(";", 1)[0].strip().lower()
        allowed_types = ALLOWED_CONTENT_TYPES_BY_EXT[ext]
        if normalized_type not in allowed_types:
            raise InvalidUploadError(
                f"Content-Type {normalized_type!r} is not allowed for {ext} files."
            )
        resolved_type = (
            DEFAULT_CONTENT_TYPES[ext]
            if normalized_type == "application/octet-stream"
            else normalized_type
        )
    return sanitized, resolved_type


def build_object_key(tenant_id: str, document_uuid: str, sanitized_filename: str) -> str:
    """Build a strictly tenant-scoped object key: {tenant_id}/{document_uuid}/{filename}."""
    tenant = tenant_id.strip()
    if not tenant or "/" in tenant or "\\" in tenant or ".." in tenant:
        raise InvalidUploadError("Invalid tenant_id for object key.")
    return f"{tenant}/{document_uuid}/{sanitized_filename}"


def _is_not_found(exc: ClientError) -> bool:
    error = exc.response.get("Error", {})
    code = str(error.get("Code", ""))
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in _NOT_FOUND_CODES or status == 404


class S3ObjectStore:
    """boto3-backed ObjectStore compatible with AWS S3 and MinIO."""

    def __init__(
        self,
        *,
        bucket: str,
        client: Any,
        presign_client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self._client = client
        self._presign_client = presign_client if presign_client is not None else client

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "S3ObjectStore":
        cfg = settings or get_settings()
        boto_cfg = BotoConfig(
            signature_version="s3v4",
            s3={"addressing_style": cfg.s3_addressing_style},
        )
        base_kwargs: dict[str, Any] = {
            "region_name": cfg.s3_region,
            "config": boto_cfg,
        }
        if cfg.s3_access_key_id and cfg.s3_secret_access_key:
            base_kwargs["aws_access_key_id"] = cfg.s3_access_key_id
            base_kwargs["aws_secret_access_key"] = cfg.s3_secret_access_key

        client_kwargs = dict(base_kwargs)
        if cfg.s3_endpoint_url:
            client_kwargs["endpoint_url"] = cfg.s3_endpoint_url
        client = boto3.client("s3", **client_kwargs)

        presign_client: Any | None = None
        if cfg.s3_public_endpoint_url and cfg.s3_public_endpoint_url != cfg.s3_endpoint_url:
            presign_kwargs = dict(base_kwargs)
            presign_kwargs["endpoint_url"] = cfg.s3_public_endpoint_url
            presign_client = boto3.client("s3", **presign_kwargs)

        return cls(bucket=cfg.s3_bucket, client=client, presign_client=presign_client)

    def create_presigned_upload_url(
        self,
        *,
        object_key: str,
        content_type: str,
        content_length: int,
        expires_in: int,
    ) -> str:
        try:
            return str(
                self._presign_client.generate_presigned_url(
                    ClientMethod="put_object",
                    Params={
                        "Bucket": self.bucket,
                        "Key": object_key,
                        "ContentType": content_type,
                        "ContentLength": content_length,
                    },
                    ExpiresIn=expires_in,
                )
            )
        except (BotoCoreError, ClientError) as exc:
            raise StorageError(f"Failed to generate upload URL: {exc}") from exc

    def create_presigned_download_url(
        self,
        *,
        object_key: str,
        filename: str,
        expires_in: int,
    ) -> str:
        safe_name = Path(filename).name.replace("\r", "").replace("\n", "").replace("\\", "").replace('"', "")
        if not safe_name:
            safe_name = "document"
        try:
            return str(
                self._presign_client.generate_presigned_url(
                    ClientMethod="get_object",
                    Params={
                        "Bucket": self.bucket,
                        "Key": object_key,
                        "ResponseContentDisposition": f'attachment; filename="{safe_name}"',
                    },
                    ExpiresIn=expires_in,
                )
            )
        except (BotoCoreError, ClientError) as exc:
            raise StorageError(f"Failed to generate download URL: {exc}") from exc

    def head_object(self, object_key: str) -> ObjectMetadata | None:
        try:
            resp = self._client.head_object(Bucket=self.bucket, Key=object_key)
        except ClientError as exc:
            if _is_not_found(exc):
                return None
            raise StorageError(f"Failed to inspect object '{object_key}': {exc}") from exc
        except BotoCoreError as exc:
            raise StorageError(f"Failed to inspect object '{object_key}': {exc}") from exc
        return ObjectMetadata(
            content_length=int(resp.get("ContentLength", 0)),
            content_type=resp.get("ContentType"),
            etag=resp.get("ETag"),
        )

    def download_to_temp(self, object_key: str, *, suffix: str = "") -> Path:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            self._client.download_file(self.bucket, object_key, str(tmp_path))
            return tmp_path
        except (BotoCoreError, ClientError) as exc:
            tmp_path.unlink(missing_ok=True)
            raise StorageError(f"Failed to download object '{object_key}': {exc}") from exc

    def delete_object(self, object_key: str) -> None:
        try:
            self._client.delete_object(Bucket=self.bucket, Key=object_key)
        except ClientError as exc:
            if _is_not_found(exc):
                return
            raise StorageError(f"Failed to delete object '{object_key}': {exc}") from exc
        except BotoCoreError as exc:
            raise StorageError(f"Failed to delete object '{object_key}': {exc}") from exc
