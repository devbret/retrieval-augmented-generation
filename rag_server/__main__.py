import uvicorn

from rag_server import app

uvicorn.run(app, host="0.0.0.0", port=47821)