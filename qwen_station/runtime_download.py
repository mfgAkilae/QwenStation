"""Fetch a pinned runtime archive into the caller's temporary directory."""
import hashlib
import urllib.request


def download_verified(url, archive, expected_sha256, progress, cancelled):
    if cancelled():
        raise InterruptedError("Cancelled")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        progress(0, total)
        while chunk := response.read(1 << 20):
            if cancelled():
                raise InterruptedError("Cancelled")
            digest.update(chunk)
            out.write(chunk)
            progress(out.tell(), total)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {archive.name}")
