"""Exercise the opt-in citation recovery path with the real local models."""

from fastapi.testclient import TestClient

from rag_system.api import app

if __name__ == "__main__":
    with TestClient(app) as client:
        assert client.get("/health").json()["ready"]
        body = {
            "question": "What are the two bodies that make up the European Union's legislature?",
            "align_uncited": True,
        }
        response = client.post("/ask", json=body)
        response.raise_for_status()
        result = response.json()
        print(result)
        if not result["abstained"]:
            citation = result["citation"]
            assert result["answer"].rstrip(".").casefold() in citation["text"].casefold()
