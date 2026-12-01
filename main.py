from fastapi import FastAPI
from fastapi.responses import JSONResponse

from database.connection import client as chroma_client

app = FastAPI(title="Service Request Fulfillment Agent")


@app.get("/health")
def health():
    try:
        chroma_client.heartbeat()
        return {"status": "ok", "chromadb": "ok"}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "degraded", "chromadb": f"error: {e}"})
