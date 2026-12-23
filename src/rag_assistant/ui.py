"""Streamlit UI for the permission-aware grounded RAG assistant."""

import psycopg
import streamlit as st

from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.generation.llm_client import LLMError
from rag_assistant.generation.qa import answer_question


def _fetch_tenants() -> list[str]:
    """Return available tenant IDs from Postgres, falling back to defaults."""
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT DISTINCT tenant_id FROM documents ORDER BY tenant_id")
            rows = [str(row[0]) for row in cur.fetchall() if row[0]]
            return rows or ["alpha", "beta"]
    except psycopg.Error:
        return ["alpha", "beta"]


def _format_page(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return "unknown"
    if page_end is None or page_start == page_end:
        return str(page_start)
    return f"{page_start}-{page_end}"


def main() -> None:
    """Render the Streamlit RAG Assistant interface."""
    st.set_page_config(page_title="RAG Assistant", layout="wide")
    st.title("RAG Assistant")
    st.caption("Permission-aware, grounded Q&A with inline citations and abstention.")

    apply_migrations()
    settings = get_settings()
    tenants = _fetch_tenants()

    with st.sidebar:
        st.header("Query Settings")
        tenant_id = st.selectbox("Tenant", options=tenants, index=0)
        mode = st.selectbox("Retrieval Mode", options=["hybrid", "vector", "keyword"], index=0)
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=15, value=8)
        roles_raw = st.text_input("User Roles (comma-separated)", value="")
        class_raw = st.text_input("Allowed Classifications (comma-separated)", value="")
        rewrite = st.checkbox("Query Rewriter", value=settings.use_query_rewriter)
        rerank = st.checkbox("Cross-Encoder Reranker", value=settings.use_reranker)

    question = st.text_area(
        "Ask a question",
        placeholder="e.g. What does MITRE ATT&CK T1110 cover regarding password guessing?",
        height=90,
    )

    if st.button("Ask", type="primary") and question.strip():
        user_roles = [r.strip() for r in roles_raw.split(",") if r.strip()] or None
        allowed_classifications = [c.strip() for c in class_raw.split(",") if c.strip()] or None

        with st.spinner("Retrieving evidence and generating grounded answer..."):
            try:
                response = answer_question(
                    question=question.strip(),
                    tenant_id=tenant_id,
                    top_k=top_k,
                    mode=mode,
                    user_roles=user_roles,
                    allowed_classifications=allowed_classifications,
                    rewrite=rewrite,
                    rerank=rerank,
                )
            except (LLMError, ValueError, psycopg.Error) as exc:
                st.error(f"Request failed: {exc}")
                return

        chunks_by_id = {c.chunk_id: c for c in response.retrieved_chunks}
        answer_col, cite_col = st.columns([3, 2])

        with answer_col:
            st.subheader("Answer")
            if response.abstained:
                st.warning(response.answer)
            else:
                st.markdown(response.answer)
            st.caption(
                f"Mode: `{response.retrieval_mode}` | "
                f"Retrieved: `{response.retrieved_count}` | "
                f"Abstained: `{response.abstained}`"
            )

        with cite_col:
            st.subheader(f"Citations ({len(response.citations)})")
            if not response.citations:
                st.info("No citations returned.")
            for citation in response.citations:
                pages = _format_page(citation.page_start, citation.page_end)
                label = (
                    f"[chunk:{citation.chunk_id}] {citation.filename} "
                    f"(p.{pages}, score={citation.score:.4f})"
                )
                with st.expander(label, expanded=False):
                    full_chunk = chunks_by_id.get(citation.chunk_id)
                    if full_chunk is not None:
                        if full_chunk.section_heading:
                            st.caption(f"Section: {full_chunk.section_heading}")
                        st.write(full_chunk.content)
                    else:
                        st.write(citation.snippet)


if __name__ == "__main__":
    main()
