"""Vercel Blob REST storage helper with seamless local filesystem fallback."""

import mimetypes
import os
import requests


VERCEL_BLOB_API_URL = "https://blob.vercel-storage.com"


def is_blob_configured():
    """Return True when Vercel Blob credentials are present."""
    return bool(os.environ.get("BLOB_READ_WRITE_TOKEN"))


def is_remote_url(path_or_url):
    """Check whether a stored path is already an HTTP(S) cloud URL."""
    return bool(path_or_url and str(path_or_url).startswith(("http://", "https://")))


def upload_file_to_blob(local_path, blob_pathname, content_type=None):
    """
    Upload a local file to Vercel Blob and return its permanent URL.
    If BLOB_READ_WRITE_TOKEN is not configured, returns the original local_path.
    """
    token = os.environ.get("BLOB_READ_WRITE_TOKEN")
    if not token or not local_path or not os.path.isfile(local_path):
        return local_path

    guessed_type = content_type or mimetypes.guess_type(local_path)[0] or "application/octet-stream"
    clean_pathname = blob_pathname.lstrip("/")
    headers = {
        "Authorization": f"Bearer {token}",
        "x-api-version": "7",
        "x-content-type": guessed_type,
        "x-add-random-suffix": "0",
    }

    with open(local_path, "rb") as fh:
        payload_bytes = fh.read()
    resp = requests.put(
        f"{VERCEL_BLOB_API_URL}/{clean_pathname}",
        headers=headers,
        data=payload_bytes,
        timeout=20,
    )
    if not resp.ok:
        raise RuntimeError(f"Vercel Blob upload failed ({resp.status_code}): {resp.text}")

    payload = resp.json()
    return payload.get("url") or local_path


def fetch_blob_bytes(url):
    """Download bytes from a stored Blob URL."""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.content


def ensure_local_copy(path_or_url, temp_dir="/tmp"):
    """
    Given a local file path or HTTPS Blob URL, ensure a readable local file exists
    and return its local path (used when regenerating PDFs after serverless cold starts).
    """
    if not path_or_url:
        return None
    if not is_remote_url(path_or_url):
        return path_or_url if os.path.isfile(path_or_url) else None

    os.makedirs(temp_dir, exist_ok=True)
    fname = os.path.basename(path_or_url.split("?")[0]) or "blob_asset"
    local_target = os.path.join(temp_dir, fname)
    if not os.path.isfile(local_target):
        data = fetch_blob_bytes(path_or_url)
        with open(local_target, "wb") as fh:
            fh.write(data)
    return local_target
