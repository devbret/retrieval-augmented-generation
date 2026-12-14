from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from rag_server.config import STATIC_DIR
from rag_server.routes import router

app = FastAPI(title="Local RAG (Mistral)")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.include_router(router)