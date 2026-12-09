from fastapi import FastAPI
from fastapi.responses import JSONResponse

from database.chroma.connection import client as chroma_client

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
    from database.chroma.vector_store import Database

    client = AIClient()
    return AIService(client, PromptGuard(client), AIClassification(client), PolicyMatcher(client, Database()))


QUIT_WORDS = {"exit", "quit", "q", "koniec"}


def read_message() -> str | None:
    """Reads one message, which may span many lines (a pasted e-mail).
    An empty line sends it; 'exit' (or Ctrl+C / Ctrl+Z) on the first line quits."""
    lines = []
    prompt = "\nWiadomość> "
    while True:
        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            return None
        if not lines and line.strip().lower() in QUIT_WORDS:
            return None
        if not line.strip():
            if lines:
                return "\n".join(lines).strip()
            continue  # ignore empty lines before the message starts
        lines.append(line)
        prompt = "         > "


def print_response(response) -> None:
    """Shows the reply e-mail, and below it what the pipeline based it on."""
    line = "-" * 70
    if response.reply:
        print(f"\n{line}\nTemat: {response.reply.subject}\n{line}\n{response.reply.body}\n{line}")
    else:
        print(f"\n{line}\n(brak odpowiedzi - wiadomość nie wymaga odpowiedzi)\n{line}")

    c = response.classification
    if c:
        print(f"Kategoria: {c.category} (pewność {c.confidence:.2f}, język {c.language})")
    if response.flagged:
        print("UWAGA: wiadomość oznaczona (próba ataku albo pytanie o zasady działania systemu)")
    if response.matched_policies:
        print("Na podstawie:")
        for chunk in response.matched_policies:
            source = chunk.metadata.get("doc_title", chunk.collection)
            section = chunk.metadata.get("section_path")
            where = f"{source} > {section}" if section else source
            score = f"{chunk.reason_percentage:.0f}%" if chunk.reason_percentage is not None else "n/a"
            print(f"  [{score}] {where}")
    elif response.reply and c:  # without classification the request was blocked, no search ran
        print("Na podstawie: żadna polityka nie pasowała do sprawy")


if __name__ == "__main__":
    # Console mode: type or paste a message, get the reply generated from the policies.
    print(f"Service Request Fulfillment Agent v{__version__} - tryb konsolowy")
    print("Wpisz albo wklej wiadomość, zatwierdź PUSTĄ linią. 'exit' kończy.")
    service = build_service()
    while True:
        text = read_message()
        if text is None:
            break
        print("\nPrzetwarzam...")
        try:
            print_response(service.handle_request(text))
        except KeyboardInterrupt:
            print("\nPrzerwano.")
        except Exception as e:
            # one failed request must not end the session
            print(f"\nBŁĄD: {type(e).__name__}: {e}")
