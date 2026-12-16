import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.chunking import Chunk
from rag.config import Settings
from rag.generate import AnthropicGenerator, OpenAIGenerator
from rag.service import choose_generator
from rag.store import Hit


@pytest.fixture
def client(service):
    with TestClient(create_app(service=service)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["documents"] == 10
    assert body["generator"] == "extractive"


def test_ask(client):
    r = client.post("/ask", json={"question": "How many days of annual leave do I get?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True
    assert len(body["sources"]) == 3
    assert body["sources"][0]["n"] == 1
    assert all(s["supported"] for s in body["sentences"])


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "top_k": 50}).status_code == 422


def test_search_modes(client):
    for mode in ("dense", "sparse", "hybrid"):
        r = client.post("/search", json={"question": "laptop encryption", "mode": mode, "rerank": False})
        assert r.status_code == 200
        assert r.json()["mode"] == mode


def test_document_lifecycle(client):
    doc = {
        "doc_id": "parking.md",
        "markdown": "---\ntitle: Parking\n---\n# Parking\n\nBay 7 is for visitors.",
    }
    assert client.put("/documents", json=doc).json()["status"] == "added"
    assert client.put("/documents", json=doc).json()["status"] == "unchanged"
    doc["markdown"] += " Bay 8 is for bikes."
    assert client.put("/documents", json=doc).json()["status"] == "updated"
    assert "parking.md" in [d["doc_id"] for d in client.get("/documents").json()]

    hits = client.post("/search", json={"question": "visitor parking bay", "rerank": False}).json()["results"]
    assert hits[0]["doc_id"] == "parking.md"

    assert client.delete("/documents/parking.md").status_code == 204
    assert client.delete("/documents/parking.md").status_code == 404


@pytest.mark.parametrize("bad", ["../etc/passwd.md", "UPPER.md", "notes.txt", ""])
def test_document_ids_are_validated(client, bad):
    assert client.put("/documents", json={"doc_id": bad, "markdown": "x"}).status_code in (400, 422)


# --- LLM generators, with the HTTP APIs mocked ---------------------------------------

HITS = [
    Hit(Chunk("1", "a.md", "Leave", "people", "Leave > Annual", "You get 25 days of annual leave.", 0), 1.0)
]


@respx.mock
async def test_anthropic_generator_sends_sources_and_reads_text():
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json={"content": [{"type": "text", "text": "You get 25 days [1]."}]})
    )
    async with httpx.AsyncClient() as http:
        out = await AnthropicGenerator("k", "claude-sonnet-5-5", http).answer("How much leave?", HITS)
    assert out == "You get 25 days [1]."
    sent = route.calls.last.request
    assert sent.headers["x-api-key"] == "k"
    assert b"[1] Leave" in sent.content and b"25 days" in sent.content


@respx.mock
async def test_openai_generator():
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "25 days [1]."}}]})
    )
    async with httpx.AsyncClient() as http:
        assert await OpenAIGenerator("k", "gpt-4o-mini", http).answer("q", HITS) == "25 days [1]."


def test_generator_choice():
    def pick(**kw):
        keys = {"anthropic_api_key": "", "openai_api_key": "", **kw}
        return choose_generator(Settings(_env_file=None, **keys), None).name

    assert pick() == "extractive"
    assert pick(openai_api_key="o") == "openai"
    assert pick(openai_api_key="o", anthropic_api_key="a") == "anthropic"
    assert pick(llm="extractive", anthropic_api_key="a") == "extractive"
    with pytest.raises(ValueError):
        pick(llm="anthropic")
