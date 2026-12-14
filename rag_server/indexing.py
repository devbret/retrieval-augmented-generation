import queue
import threading
from typing import List

from ingest import file_id, legacy_file_id
from util_text import load_any, split_text

from rag_server.config import CHUNK_OVERLAP, CHUNK_SIZE
from rag_server.retrieval import rebuild_bm25
from rag_server.store import collection, embedder


def ingest_single_file(path: str) -> int:
    raw = load_any(path)
    chunks = split_text(raw, CHUNK_SIZE, CHUNK_OVERLAP)

    existing = collection.get(where={"source": path}, include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    if not chunks:
        return 0

    base_id = file_id(path)
    ids = [f"{base_id}-{idx:05d}" for idx in range(len(chunks))]
    metadatas = [{"source": path, "chunk": idx} for idx in range(len(chunks))]
    embeddings = embedder.encode(chunks, batch_size=64)

    collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    return len(chunks)


_ingest_queue = queue.Queue()
_ingest_lock = threading.Lock()
_ingest_state = {
    "active": False,
    "total": 0,
    "current": None,
    "pending": [],
    "results": [],
}


def _ingest_worker():
    while True:
        path = _ingest_queue.get()
        with _ingest_lock:
            _ingest_state["current"] = path
            if path in _ingest_state["pending"]:
                _ingest_state["pending"].remove(path)
        try:
            n = ingest_single_file(path)
            if n > 0:
                result = {"source": path, "ok": True, "chunks": n}
            else:
                result = {"source": path, "ok": False, "error": "no extractable text"}
        except Exception as e:
            result = {"source": path, "ok": False, "error": str(e)}
        rebuild_bm25()
        with _ingest_lock:
            _ingest_state["results"].append(result)
            _ingest_state["current"] = None
            if _ingest_queue.empty() and not _ingest_state["pending"]:
                _ingest_state["active"] = False
        _ingest_queue.task_done()


threading.Thread(target=_ingest_worker, daemon=True, name="ingest-worker").start()


def enqueue_ingest(paths: List[str]):
    if not paths:
        return
    with _ingest_lock:
        if not _ingest_state["active"]:
            _ingest_state["results"] = []
            _ingest_state["total"] = 0
            _ingest_state["active"] = True
        _ingest_state["total"] += len(paths)
        _ingest_state["pending"].extend(paths)
    for p in paths:
        _ingest_queue.put(p)


def _needs_ingest(fpath: str) -> bool:
    existing = collection.get(where={"source": fpath}, include=[])
    if existing["ids"]:
        prefix = existing["ids"][0][:20]
        if prefix == file_id(fpath) or prefix == legacy_file_id(fpath):
            return False
    return True