import os
import re
import threading
from typing import List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from rag_server.config import CHUNK_SIZE, CTX_FILL, OLLAMA_NUM_CTX, OVERVIEW_MAX_DOCS
from rag_server.models import AskReq
from rag_server.store import collection, embedder, reranker


def _cosine_scores(q_emb, doc_embs) -> List[float]:
    q = np.asarray(q_emb, dtype=float)
    D = np.asarray(doc_embs, dtype=float)
    qn = q / (np.linalg.norm(q) + 1e-9)
    Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    return (Dn @ qn).tolist()


_bm25 = {"index": None, "ids": [], "docs": [], "metas": []}
_bm25_lock = threading.Lock()


def _bm25_tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9][a-z0-9.\-/]*", text.lower())


def rebuild_bm25():
    res = collection.get(include=["documents", "metadatas"])
    ids, docs, metas = res["ids"], res["documents"], res["metadatas"]
    index = BM25Okapi([_bm25_tokenize(d) for d in docs]) if docs else None
    sources = sorted({m.get("source", "unknown") for m in metas})
    avg_chunk_words = (sum(len(d.split()) for d in docs) / len(docs)) if docs else 0.0
    with _bm25_lock:
        _bm25["index"] = index
        _bm25["ids"] = ids
        _bm25["docs"] = docs
        _bm25["metas"] = metas
        _bm25["sources"] = sources
        _bm25["avg_chunk_words"] = avg_chunk_words


def library_overview() -> str:
    with _bm25_lock:
        sources = list(_bm25.get("sources") or [])
    if not sources:
        return "The knowledge base is currently empty."
    names = [os.path.basename(s) for s in sources]
    shown = "; ".join(names[:OVERVIEW_MAX_DOCS])
    more = f" (and {len(names) - OVERVIEW_MAX_DOCS} more)" if len(names) > OVERVIEW_MAX_DOCS else ""
    return (
        f"The knowledge base contains {len(names)} documents: {shown}{more}. "
        "Only the excerpts most relevant to the current question are provided "
        "as context; the other documents exist and are searchable, they just "
        "were not retrieved for this question."
    )


def bm25_candidates(q_text: str, sources_filter: Optional[set], limit: int) -> List[tuple]:
    with _bm25_lock:
        index = _bm25["index"]
        ids, docs, metas = _bm25["ids"], _bm25["docs"], _bm25["metas"]
    if index is None:
        return []
    scores = index.get_scores(_bm25_tokenize(q_text))
    out = []
    for i in np.argsort(scores)[::-1]:
        if scores[i] <= 0:
            break
        if sources_filter and metas[i].get("source") not in sources_filter:
            continue
        out.append((ids[i], docs[i], metas[i]))
        if len(out) >= limit:
            break
    return out


rebuild_bm25()


def _query_with_fallback(q_emb, n_results: int, where: Optional[dict]):
    n = max(1, n_results)
    while True:
        try:
            return collection.query(
                query_embeddings=[q_emb],
                n_results=n,
                include=["documents", "metadatas", "distances"],
                where=where,
            )
        except RuntimeError as e:
            msg = str(e).lower()
            if ("contigious" in msg or "contiguous" in msg) and n > 1:
                n = n // 2
            else:
                raise


def retrieve(req: AskReq):
    q_text = req.question
    if req.history:
        prev_user = [m.get("content", "") for m in req.history if m.get("role") == "user"]
        if prev_user:
            q_text = f"{prev_user[-1]}\n{req.question}"
    q_emb = embedder.encode([q_text])[0].tolist()

    where = {"source": {"$in": req.sources}} if req.sources else None

    if req.k:
        n_fetch = max(req.k * 4, 20) if reranker is not None else max(req.k * 2, 10)
        budget = None
    else:
        budget = int(OLLAMA_NUM_CTX * CTX_FILL)
        with _bm25_lock:
            avg_w = _bm25.get("avg_chunk_words") or 0.0
        avg_w = avg_w or (CHUNK_SIZE * 0.75)
        n_fetch = int(budget / avg_w * 1.5) + 10
    n_fetch = max(1, min(n_fetch, collection.count()))
    res = _query_with_fallback(q_emb, n_fetch, where)

    vec_ids = res["ids"][0] if res["ids"] else []
    info = {}
    for i, cid in enumerate(vec_ids):
        info[cid] = (res["documents"][0][i], res["metadatas"][0][i], res["distances"][0][i])

    bm_hits = bm25_candidates(
        q_text, set(req.sources) if req.sources else None, limit=n_fetch
    )
    for cid, d, m in bm_hits:
        if cid not in info:
            info[cid] = (d, m, None)

    RRF_K = 60
    rrf = {}
    for rank, cid in enumerate(vec_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, (cid, _, _) in enumerate(bm_hits):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

    fused_ids = [cid for cid, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)][:n_fetch]

    docs = [info[cid][0] for cid in fused_ids]
    metas = [info[cid][1] for cid in fused_ids]
    dists = [info[cid][2] for cid in fused_ids]

    missing = [i for i, d in enumerate(dists) if d is None]
    if missing:
        sims = _cosine_scores(q_emb, embedder.encode([docs[i] for i in missing]))
        for i, sim in zip(missing, sims):
            dists[i] = 1.0 - sim

    if not docs:
        return None

    if reranker is not None:
        pairs = [(q_text, d) for d in docs]
        scores = reranker.predict(pairs).tolist()
        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    else:
        scores = None
        order = sorted(range(len(docs)), key=lambda i: dists[i])

    if req.k:
        order = order[: req.k]
    docs = [docs[i] for i in order]
    metas = [metas[i] for i in order]
    dists = [dists[i] for i in order]
    rerank_scores = [scores[i] for i in order] if scores else [None] * len(docs)

    ranked = list(zip(docs, metas, dists, rerank_scores))
    if budget is not None:
        seen_src, first_per_doc, remainder = set(), [], []
        for item in ranked:
            src = item[1].get("source")
            if src in seen_src:
                remainder.append(item)
            else:
                seen_src.add(src)
                first_per_doc.append(item)
        ranked = first_per_doc + remainder

    f_docs, f_metas, f_dists, f_rr = [], [], [], []
    used = 0
    for d, m, dist, rr in ranked:
        if 1.0 - float(dist) < req.min_score:
            continue
        if budget is not None:
            w = len(d.split())
            if f_docs and used + w > budget:
                continue
            used += w
        f_docs.append(d)
        f_metas.append(m)
        f_dists.append(dist)
        f_rr.append(rr)

    if not f_docs:
        return []
    return f_docs, f_metas, f_dists, f_rr


def build_sources(docs, metas, dists, rrs) -> List[dict]:
    out = []
    for i, (d, m, dist, rr) in enumerate(zip(docs, metas, dists, rrs), 1):
        out.append({
            "id": i,
            "source": m.get("source", "unknown"),
            "chunk": m.get("chunk"),
            "score": 1.0 - float(dist),
            "rerank_score": rr,
            "text": d,
        })
    return out