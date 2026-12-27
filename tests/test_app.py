import asyncio
import threading

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.api import chat as chat_api
from app.core.config import settings
from app.main import app
from app.models.response import ChatResponse
from app.services import rag_pipeline, vector_store

VOCABULARY = ["dataset", "optimizer", "limitations"]


class FakeEmbeddings(Embeddings):
    """Unit vectors built from word counts, so cosine similarity is predictable."""

    def embed_query(self, text: str) -> list[float]:
        counts = [float(text.lower().count(word)) for word in VOCABULARY]
        norm = sum(c * c for c in counts) ** 0.5
        return [c / norm for c in counts] if norm else [0.0, 0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class FakeLLM:
    def generate(self, prompt: str) -> str:
        return "fake answer"


@pytest.fixture
def client(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "data" / "pdfs"
    pdf_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "pdf_storage_dir", pdf_dir)
    monkeypatch.setattr(settings, "chroma_persist_dir", tmp_path / "chroma")
    monkeypatch.setattr(vector_store, "get_embedding_model", FakeEmbeddings)
    monkeypatch.setattr(rag_pipeline, "LLMService", FakeLLM)
    vector_store._open_vector_store.cache_clear()
    yield TestClient(app)
    vector_store._open_vector_store.cache_clear()


def make_pdf(*pages: str) -> bytes:
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((50, 50), text)
    return doc.tobytes()


def upload(client, name: str, content: bytes):
    return client.post("/upload", files={"file": (name, content, "application/pdf")})


def ask(client, question: str) -> list[dict]:
    response = client.post("/chat", json={"question": question})
    assert response.status_code == 200
    return response.json()["sources"]


def test_upload_then_chat_cites_the_right_page(client):
    response = upload(client, "paper.pdf", make_pdf("The dataset", "The optimizer"))
    assert response.status_code == 200
    assert response.json()["pages_extracted"] == 2

    top = ask(client, "Which optimizer?")[0]
    assert (top["filename"], top["page_number"]) == ("paper.pdf", 2)


def test_scores_are_cosine_similarity(client):
    upload(client, "paper.pdf", make_pdf("dataset", "dataset optimizer", "optimizer"))
    scores = [source["similarity_score"] for source in ask(client, "dataset")]
    assert scores == pytest.approx([1.0, 0.7071, 0.0], abs=1e-3)


def test_uploading_again_replaces_the_earlier_version(client):
    upload(client, "other.pdf", make_pdf("limitations"))
    for _ in range(3):
        upload(client, "paper.pdf", make_pdf("dataset one", "optimizer"))
    assert len(ask(client, "dataset")) == 3

    upload(client, "paper.pdf", make_pdf("dataset two"))
    texts = {source["chunk_text"] for source in ask(client, "dataset")}
    assert texts == {"dataset two", "limitations"}


@pytest.mark.parametrize("name", ["../../escaped.pdf", "..\\..\\escaped.pdf", "/tmp/x/escaped.pdf"])
def test_upload_stays_inside_the_pdf_folder(client, tmp_path, name):
    response = upload(client, name, make_pdf("dataset"))
    assert response.status_code == 200
    assert response.json()["filename"] == "escaped.pdf"
    assert list(tmp_path.rglob("*.pdf")) == [settings.pdf_storage_dir / "escaped.pdf"]


def test_upload_rejects_a_name_with_no_file_part(client):
    assert upload(client, "..", make_pdf("dataset")).status_code == 400


def test_corrupted_pdf_is_a_clear_error(client):
    response = upload(client, "bad.pdf", b"not a pdf")
    assert response.status_code == 422
    assert "corrupted" in response.json()["detail"]


def test_a_slow_chat_does_not_block_other_requests(monkeypatch):
    started, release = threading.Event(), threading.Event()
    released_in_time = []

    def slow_ask(question: str) -> ChatResponse:
        started.set()
        released_in_time.append(release.wait(timeout=5))
        return ChatResponse(answer="done", sources=[])

    monkeypatch.setattr(chat_api, "ask", slow_ask)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            chat = asyncio.create_task(http.post("/chat", json={"question": "hi"}))
            await asyncio.to_thread(started.wait, 5)
            assert (await http.get("/health")).status_code == 200
            release.set()
            assert (await chat).status_code == 200

    asyncio.run(scenario())
    assert released_in_time == [True]
