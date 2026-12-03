from fastapi import FastAPI
from fastapi.responses import JSONResponse

from database.connection import client as chroma_client

__version__ = "0.0.1"

app = FastAPI(title="Service Request Fulfillment Agent", version=__version__)


@app.get("/health")
def health():
    try:
        chroma_client.heartbeat()
        return {"status": "ok", "chromadb": "ok", "version": __version__}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "degraded", "chromadb": f"error: {e}"})


def build_service():
    """Wires the whole pipeline: guard -> classification -> policy matching -> reply."""
    from AI.clasification import AIClassification
    from AI.openaiclient import AIClient
    from AI.openaiservice import AIService
    from AI.policymatcher import PolicyMatcher
    from AI.promptguard import PromptGuard
    from database.pgdb import Database

    client = AIClient()
    return AIService(client, PromptGuard(client), AIClassification(client), PolicyMatcher(client, Database()))


if __name__ == "__main__":
    # Console mode: type a request, see the pipeline input and output. Empty line ends.
    print(f"Service Request Fulfillment Agent v{__version__} - console mode (empty line to quit)")
    service = build_service()
    while True:
        text = input("\nINPUT> ").strip()
        if not text:
            break
        print("\nOUTPUT:")
        print(service.handle_request(text).model_dump_json(indent=2))
