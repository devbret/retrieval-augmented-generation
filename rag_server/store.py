from rag_server.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    RERANK_MODEL_NAME,
)

import chromadb
from chromadb.config import Settings
from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=Settings(allow_reset=False, anonymized_telemetry=False),
)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space":"cosine"}
)
try:
    collection.modify(metadata={"hnsw:search_ef": 512})
except Exception as e:
    print(f"[chroma] note: could not raise search_ef ({e})")
embedder = SentenceTransformer(EMBED_MODEL)

reranker = None
if RERANK_MODEL_NAME:
    try:
        print(f"[reranker] Loading CrossEncoder: {RERANK_MODEL_NAME}")
        reranker = CrossEncoder(RERANK_MODEL_NAME)
    except Exception as e:
        print(f"[reranker] Could not load reranker '{RERANK_MODEL_NAME}': {e}")
        reranker = None