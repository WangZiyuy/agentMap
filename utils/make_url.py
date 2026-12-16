import os, io, time, base64, mimetypes, uuid
from typing import Optional
from datetime import timedelta

def _guess_mime(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    return mime or "application/octet-stream"


def ensure_timedelta(expires) -> timedelta:
    if isinstance(expires, timedelta):
        return expires
    if isinstance(expires, (int, float)):
        return timedelta(seconds=int(expires))
    raise TypeError("expires 需要是 datetime.timedelta 或 秒数(int/float)")


def _to_data_uri(path: str, max_bytes: int = 2_000_000) -> str:
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) > max_bytes:
        return ""
    b64 = base64.b64encode(blob).decode("ascii")
    return f"data:{_guess_mime(path)};base64,{b64}"


def _s3_presign(
    file_path: str,
    key_prefix: str = "uploads/rs/",
    expires_seconds: int = 3600,
    *,
    endpoint: Optional[str] = None,
    region: Optional[str] = None,
    bucket: Optional[str] = None,
    access_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    force_path_style: Optional[bool] = None,
) -> str:

    """Upload a file with boto3 and return a signed URL for S3 or a compatible service."""
    import boto3
    from botocore.config import Config

    endpoint = endpoint or os.getenv("S3_ENDPOINT")
    region = region or os.getenv("S3_REGION", "us-east-1")
    bucket = bucket or os.getenv("S3_BUCKET")
    access_key = access_key or os.getenv("S3_ACCESS_KEY")
    secret_key = secret_key or os.getenv("S3_SECRET_KEY")
    fps = os.getenv("S3_FORCE_PATH_STYLE", "").lower()
    force_path_style = force_path_style if force_path_style is not None else (fps == "true")

    if not (endpoint and bucket and access_key and secret_key):
        return ""

    session = boto3.session.Session()
    s3 = session.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(s3={"addressing_style": "path" if force_path_style else "virtual"})
    )

    ext = os.path.splitext(file_path)[1].lower() or ".png"
    key = f"{key_prefix}{time.strftime('%Y/%m/%d/')}{uuid.uuid4().hex}{ext}"

    extra = {"ContentType": _guess_mime(file_path)}
    s3.upload_file(file_path, bucket, key, ExtraArgs=extra)

    # Sign read access after upload.
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expires_seconds,
    )
    return url


def minio_presign(file_path, expires_seconds, key_prefix="images/", *,
                  endpoint=None, bucket=None, access_key=None, secret_key=None, secure=True):
    from minio import Minio
    endpoint = endpoint or os.environ["MINIO_ENDPOINT"]
    bucket = bucket or os.environ["MINIO_BUCKET"]
    client = Minio(endpoint, access_key=access_key or os.environ["MINIO_ACCESS_KEY"],
                   secret_key=secret_key or os.environ["MINIO_SECRET_KEY"], secure=secure)
    key = key_prefix + uuid.uuid4().hex + os.path.splitext(file_path)[1]
    client.fput_object(bucket, key, file_path, content_type=_guess_mime(file_path))
    return client.get_presigned_url("GET", bucket, key, expires=ensure_timedelta(expires_seconds))


def tos_presign(file_path, *, region=None, key_prefix="images/", expires_seconds=3600):
    import tos
    client = tos.TosClientV2(os.environ["TOS_ACCESS_KEY"], os.environ["TOS_SECRET_KEY"],
                             os.environ["TOS_ENDPOINT"], region or os.environ["TOS_REGION"])
    bucket = os.environ["TOS_BUCKET"]
    key = key_prefix + uuid.uuid4().hex + os.path.splitext(file_path)[1]
    client.put_object_from_file(bucket, key, file_path, content_type=_guess_mime(file_path))
    return client.pre_signed_url(http_method=tos.HttpMethodType.Http_Method_Get,
                                 bucket=bucket, key=key, expires=int(expires_seconds)).signed_url


def make_image_url(image_path, presign_expires, *, prefer=None, datauri_max_bytes=20_971_520):
    """Encode a local image inline, unless the operator opts into object storage."""
    if not image_path:
        return ""
    if image_path.startswith(("http://", "https://", "data:")):
        return image_path
    backend = os.environ.get("TOPOMAP_IMAGE_BACKEND", "datauri").strip().lower()
    if prefer and backend not in [item.strip().lower() for item in prefer.split("|")]:
        raise ValueError("Configured image transport is outside the requested options")
    if backend == "datauri":
        uri = _to_data_uri(image_path, max_bytes=datauri_max_bytes)
        if not uri or len(uri) > datauri_max_bytes:
            raise ValueError("Image exceeds the inline size limit. Configure an approved storage backend.")
        return uri
    providers = {"tos": tos_presign, "minio": minio_presign, "s3": _s3_presign}
    if backend not in providers:
        raise ValueError("Unknown TOPOMAP_IMAGE_BACKEND")
    seconds = int(ensure_timedelta(presign_expires).total_seconds())
    url = providers[backend](image_path, expires_seconds=seconds)
    if not url:
        raise RuntimeError("Missing object storage settings")
    return url
