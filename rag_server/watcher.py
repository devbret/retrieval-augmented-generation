import os
import threading
import time

from util_text import yield_files

from rag_server.config import DOCS_DIR, WATCH_DOCS_INTERVAL
from rag_server.indexing import (
    _ingest_lock,
    _ingest_state,
    _needs_ingest,
    enqueue_ingest,
)

_watch_handled = {}


def _watch_docs():
    prev = {}
    handled = _watch_handled
    while True:
        try:
            current = {}
            for fpath in yield_files(DOCS_DIR):
                try:
                    st = os.stat(fpath)
                except OSError:
                    continue
                current[fpath] = (st.st_mtime, st.st_size)

            with _ingest_lock:
                inflight = set(_ingest_state["pending"])
                if _ingest_state["current"]:
                    inflight.add(_ingest_state["current"])

            to_add = []
            for p, sig in current.items():
                if prev.get(p) != sig:
                    continue
                if handled.get(p) == sig or p in inflight:
                    continue
                if _needs_ingest(p):
                    to_add.append(p)
                handled[p] = sig
            if to_add:
                print(f"[watch] auto-indexing {len(to_add)} new/changed file(s)")
                enqueue_ingest(to_add)
            prev = current
        except Exception as e:
            print(f"[watch] error: {e}")
        time.sleep(WATCH_DOCS_INTERVAL)


if WATCH_DOCS_INTERVAL > 0:
    threading.Thread(target=_watch_docs, daemon=True, name="docs-watcher").start()