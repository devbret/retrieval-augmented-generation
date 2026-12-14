import json
import os
import queue
import re
from typing import List

import requests
from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from ingest import file_id, legacy_file_id
from util_text import yield_files

from rag_server.config import (
    ALLOWED_EXTS,
    COLLECTION_NAME,
    DOCS_DIR,
    LLM_BACKEND,
    OLLAMA_MODEL,
    OPENAI_MODEL,
    STATIC_DIR,
)
from rag_server.indexing import _ingest_lock, _ingest_queue, _ingest_state, enqueue_ingest
from rag_server.llm import call_openai_like, llm_answer, llm_status, stream_ollama
from rag_server.models import AskReq, AskResp, SummarizeReq
from rag_server.prompts import (
    NO_CONTEXT_MSG,
    SUMMARY_SYSTEM,
    WEAK_MATCH_MSG,
    build_messages,
    build_prompt,
)
from rag_server.retrieval import build_sources, rebuild_bm25, retrieve
from rag_server.store import collection
from rag_server.watcher import _watch_handled

router = APIRouter()


@router.get("/")
def ui():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@router.get("/health")
def health():
    res = collection.get(include=["metadatas"])
    sources = {m.get("source", "unknown") for m in res["metadatas"]}
    model = OLLAMA_MODEL if LLM_BACKEND == "ollama" else OPENAI_MODEL
    return {
        "ok": True,
        "collection": COLLECTION_NAME,
        "backend": LLM_BACKEND,
        "model": model,
        "documents": len(sources),
        "chunks": len(res["metadatas"]),
        "llm": llm_status(),
        "indexing": _ingest_state["active"],
    }


@router.post("/upload")
def upload(files: List[UploadFile] = File(...)):
    os.makedirs(DOCS_DIR, exist_ok=True)
    queued = []
    rejected = []
    for uf in files:
        name = os.path.basename(uf.filename or "")
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip()
        if not name:
            rejected.append({"filename": uf.filename, "error": "invalid filename"})
            continue

        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED_EXTS:
            rejected.append({"filename": name, "error": f"unsupported file type '{ext}'"})
            continue

        dest = os.path.join(DOCS_DIR, name)
        try:
            with open(dest, "wb") as f:
                f.write(uf.file.read())
        except Exception as e:
            rejected.append({"filename": name, "error": str(e)})
            continue
        queued.append(dest)

    enqueue_ingest(queued)
    return {"queued": [{"filename": os.path.basename(p), "source": p} for p in queued],
            "rejected": rejected}


@router.post("/rescan")
def rescan():
    os.makedirs(DOCS_DIR, exist_ok=True)
    to_ingest = []
    unchanged = 0
    for fpath in yield_files(DOCS_DIR):
        existing = collection.get(where={"source": fpath}, include=[])
        if existing["ids"]:
            prefix = existing["ids"][0][:20]
            if prefix == file_id(fpath) or prefix == legacy_file_id(fpath):
                unchanged += 1
                continue
        to_ingest.append(fpath)
    enqueue_ingest(to_ingest)
    return {"queued": len(to_ingest), "unchanged": unchanged}


@router.post("/ingest-cancel")
def ingest_cancel():
    drained = []
    with _ingest_lock:
        while True:
            try:
                drained.append(_ingest_queue.get_nowait())
                _ingest_queue.task_done()
            except queue.Empty:
                break
        _ingest_state["pending"].clear()
        _ingest_state["total"] = len(_ingest_state["results"]) + (1 if _ingest_state["current"] else 0)
        if not _ingest_state["current"]:
            _ingest_state["active"] = False
    for p in drained:
        try:
            st = os.stat(p)
            _watch_handled[p] = (st.st_mtime, st.st_size)
        except OSError:
            pass
    return {"cancelled": len(drained)}


@router.get("/ingest-status")
def ingest_status():
    with _ingest_lock:
        return {
            "active": _ingest_state["active"],
            "total": _ingest_state["total"],
            "completed": len(_ingest_state["results"]),
            "current": _ingest_state["current"],
            "results": list(_ingest_state["results"]),
        }


@router.get("/documents")
def list_documents():
    res = collection.get(include=["metadatas"])
    counts = {}
    for m in res["metadatas"]:
        src = m.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    docs = [{"source": s, "chunks": c} for s, c in sorted(counts.items())]
    return {"documents": docs, "total_chunks": sum(counts.values())}


@router.get("/document-text")
def document_text(source: str, max_chars: int = 20000):
    res = collection.get(where={"source": source}, include=["documents", "metadatas"])
    if not res["ids"]:
        raise HTTPException(status_code=404, detail=f"No chunks found for source '{source}'")
    items = sorted(
        zip(res["documents"], res["metadatas"]),
        key=lambda x: x[1].get("chunk", 0),
    )
    text = "\n\n".join(d for d, _ in items)
    truncated = len(text) > max_chars
    return {
        "source": source,
        "chunks": len(items),
        "text": text[:max_chars],
        "truncated": truncated,
    }


@router.delete("/documents/all")
def delete_all_documents():
    res = collection.get(include=["metadatas"])
    ids = res["ids"]
    sources = {m.get("source", "") for m in res["metadatas"]}
    if ids:
        collection.delete(ids=ids)
    rebuild_bm25()

    files_deleted = 0
    real_docs = os.path.realpath(DOCS_DIR)
    for src in sources:
        real_src = os.path.realpath(src)
        if real_src.startswith(real_docs + os.sep) and os.path.isfile(real_src):
            os.remove(real_src)
            files_deleted += 1

    return {
        "documents_removed": len(sources),
        "chunks_removed": len(ids),
        "files_deleted": files_deleted,
    }


@router.delete("/documents")
def delete_document(source: str):
    existing = collection.get(where={"source": source}, include=[])
    if not existing["ids"]:
        raise HTTPException(status_code=404, detail=f"No chunks found for source '{source}'")
    collection.delete(ids=existing["ids"])
    rebuild_bm25()

    real_docs = os.path.realpath(DOCS_DIR)
    real_src = os.path.realpath(source)
    if real_src.startswith(real_docs + os.sep) and os.path.isfile(real_src):
        os.remove(real_src)

    return {"deleted": source, "chunks_removed": len(existing["ids"])}


@router.post("/ask", response_model=AskResp)
def ask(req: AskReq = Body(...)):
    retrieved = retrieve(req)
    if retrieved is None:
        return AskResp(answer=NO_CONTEXT_MSG, sources=[])
    if retrieved == []:
        return AskResp(answer=WEAK_MATCH_MSG, sources=[])

    docs, metas, dists, rrs = retrieved
    prompt = build_prompt(req.question, docs, style=req.answer_style)
    messages = build_messages(prompt, req.history)
    try:
        answer = llm_answer(messages, max_tokens=req.max_tokens, temperature=req.temperature)
    except requests.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the {LLM_BACKEND} LLM backend: {e}",
        )

    return AskResp(answer=answer, sources=build_sources(docs, metas, dists, rrs))


@router.post("/summarize")
def summarize(req: SummarizeReq = Body(...)):
    res = collection.get(where={"source": req.source}, include=["documents", "metadatas"])
    if not res["ids"]:
        raise HTTPException(status_code=404, detail=f"No chunks found for source '{req.source}'")
    items = sorted(zip(res["documents"], res["metadatas"]), key=lambda x: x[1].get("chunk", 0))
    full_text = "\n\n".join(d for d, _ in items)
    name = os.path.basename(req.source)

    def event(obj):
        return json.dumps(obj) + "\n"

    def gen():
        try:
            text = full_text
            words = text.split()
            if len(words) > 24000:
                partials = []
                for i in range(0, len(words), 8000):
                    seg = " ".join(words[i : i + 8000])
                    msgs = [
                        {"role": "system", "content": SUMMARY_SYSTEM},
                        {"role": "user", "content": f'Summarize the key points of this part of the document "{name}":\n\n{seg}'},
                    ]
                    partials.append(llm_answer(msgs, 600, req.temperature))
                text = "\n\n".join(partials)

            msgs = [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": (
                    f'Write a clear, well-structured summary of the document "{name}". '
                    "Use short sections or bullet points.\n\n"
                    f"Document content:\n\n{text}"
                )},
            ]
            if LLM_BACKEND == "ollama":
                for kind, text in stream_ollama(msgs, req.max_tokens, req.temperature, think=req.think):
                    yield event({"type": kind, "text": text})
            else:
                yield event({"type": "token", "text": call_openai_like(msgs, req.max_tokens, req.temperature)})
            yield event({"type": "done"})
        except requests.RequestException as e:
            yield event({
                "type": "error",
                "message": f"Could not reach the {LLM_BACKEND} LLM backend: {e}",
            })

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@router.post("/ask-stream")
def ask_stream(req: AskReq = Body(...)):
    def event(obj):
        return json.dumps(obj) + "\n"

    def gen():
        try:
            retrieved = retrieve(req)
        except Exception as e:
            yield event({"type": "error", "message": str(e)})
            return

        if retrieved is None or retrieved == []:
            msg = NO_CONTEXT_MSG if retrieved is None else WEAK_MATCH_MSG
            yield event({"type": "sources", "sources": []})
            yield event({"type": "token", "text": msg})
            yield event({"type": "done"})
            return

        docs, metas, dists, rrs = retrieved
        yield event({"type": "sources", "sources": build_sources(docs, metas, dists, rrs)})

        prompt = build_prompt(req.question, docs, style=req.answer_style)
        messages = build_messages(prompt, req.history)
        try:
            if LLM_BACKEND == "ollama":
                for kind, text in stream_ollama(messages, req.max_tokens, req.temperature, think=req.think):
                    yield event({"type": kind, "text": text})
            else:
                answer = call_openai_like(messages, req.max_tokens, req.temperature)
                yield event({"type": "token", "text": answer})
            yield event({"type": "done"})
        except requests.RequestException as e:
            yield event({
                "type": "error",
                "message": f"Could not reach the {LLM_BACKEND} LLM backend: {e}",
            })

    return StreamingResponse(gen(), media_type="application/x-ndjson")