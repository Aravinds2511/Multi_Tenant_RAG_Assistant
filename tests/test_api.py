"""Tests for Step 2.11 FastAPI endpoints (/health, /ingest, /ask)."""

from pathlib import Path
import uuid

from fastapi.testclient import TestClient

from rag_assistant.api.app import create_app
from rag_assistant.db import get_connection
from rag_assistant.generation.llm_client import LLMError
from rag_assistant.generation.prompts import ABSTENTION_ANSWER


class _FakeLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_health_endpoint() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "database": "ok"}


def test_ingest_and_ask_endpoints(tmp_path: Path) -> None:
    tenant = f"test_api_{uuid.uuid4().hex[:8]}"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "policy.txt").write_text(
        "Access Policy\n\nAll administrative SSH sessions require FIDO2 hardware tokens.",
        encoding="utf-8",
    )

    try:
        with TestClient(create_app()) as client:
            bad_ingest = client.post(
                "/ingest",
                json={"tenant_id": tenant, "path": str(tmp_path / "missing")},
            )
            assert bad_ingest.status_code == 400

            ingest_resp = client.post(
                "/ingest",
                json={"tenant_id": tenant, "path": str(corpus_dir)},
            )
            assert ingest_resp.status_code == 200
            ingest_data = ingest_resp.json()
            assert ingest_data["tenant_id"] == tenant
            assert ingest_data["done"] == 1
            assert ingest_data["failed"] == 0

        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant,))
            cid = cur.fetchone()[0]

        fake_llm = _FakeLLM(
            f"Administrative SSH sessions require FIDO2 hardware tokens [chunk:{cid}]."
        )
        with TestClient(create_app(llm_client=fake_llm)) as client:
            ask_resp = client.post(
                "/ask",
                json={
                    "question": "What do administrative SSH sessions require?",
                    "tenant_id": tenant,
                    "abstention_threshold": 0.4,
                },
            )
            assert ask_resp.status_code == 200
            data = ask_resp.json()
            assert data["abstained"] is False
            assert len(data["citations"]) == 1
            assert data["citations"][0]["chunk_id"] == cid
            assert data["citations"][0]["filename"] == "policy.txt"
            assert "page" in data["citations"][0]
            assert "snippet" in data["citations"][0]

            abstain_resp = client.post(
                "/ask",
                json={
                    "question": "What is the cafeteria pizza schedule?",
                    "tenant_id": tenant,
                    "abstention_threshold": 0.55,
                },
            )
            assert abstain_resp.status_code == 200
            abstain_data = abstain_resp.json()
            assert abstain_data["abstained"] is True
            assert abstain_data["answer"] == ABSTENTION_ANSWER
            assert abstain_data["citations"] == []

        failing_llm = _FakeLLM(LLMError("upstream unavailable"))
        with TestClient(create_app(llm_client=failing_llm)) as client:
            err_resp = client.post(
                "/ask",
                json={
                    "question": "What do administrative SSH sessions require?",
                    "tenant_id": tenant,
                    "abstention_threshold": 0.4,
                },
            )
            assert err_resp.status_code == 502
    finally:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
            conn.commit()