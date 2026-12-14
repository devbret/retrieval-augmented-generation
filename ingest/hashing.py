import hashlib
import os


def file_id(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:20]


def legacy_file_id(path: str) -> str:
    h = hashlib.sha256()
    h.update(os.path.abspath(path).encode())
    h.update(str(os.path.getmtime(path)).encode())
    return h.hexdigest()[:20]