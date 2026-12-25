"""CLI entry point for rag-assistant."""

import argparse
import getpass
import logging
from pathlib import Path
import sys

import psycopg

from rag_assistant.api.auth import DEFAULT_USER_CLASSIFICATIONS, create_user
from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations
from rag_assistant.evaluation.runner import run_ablation, run_answer_evaluation, run_evaluation
from rag_assistant.generation.llm_client import LLMError
from rag_assistant.generation.qa import answer_question
from rag_assistant.ingestion.chunking import ChunkingConfig, chunk_document
from rag_assistant.ingestion.extractors import extract_document
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.retrieval.hybrid import search_hybrid
from rag_assistant.retrieval.keyword_search import search_keywords
from rag_assistant.retrieval.query_rewriter import rewrite_query
from rag_assistant.retrieval.reranker import get_reranker
from rag_assistant.retrieval.vector_search import search_vectors


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag",
        description="RAG Assistant management CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("migrate", help="Apply pending SQL migrations.")

    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest documents for a tenant."
    )
    ingest_parser.add_argument(
        "--tenant",
        required=True,
        help="Tenant identifier (e.g. alpha, beta).",
    )
    ingest_parser.add_argument(
        "--path",
        required=True,
        type=Path,
        help="Path to a document file or directory.",
    )
    ingest_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process and re-embed files even if already ingested with the same hash.",
    )
    ingest_parser.add_argument(
        "--classification",
        choices=["public", "internal", "confidential", "restricted"],
        default="internal",
        help="Document classification level (default: internal).",
    )
    ingest_parser.add_argument(
        "--role",
        action="append",
        dest="roles",
        default=None,
        help="Allowed role for ingested documents (repeatable, default: employee).",
    )
    ingest_parser.add_argument(
        "--prune",
        action="store_true",
        help="Delete local DB documents under --path whose source files were removed from disk.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect-chunks", help="Extract and inspect chunks for a document."
    )
    inspect_parser.add_argument(
        "--doc",
        required=True,
        type=Path,
        help="Path to a document or filename under corpus/.",
    )
    inspect_parser.add_argument(
        "--strategy",
        choices=["fixed", "structure"],
        default=None,
        help="Chunking strategy (default from settings).",
    )
    inspect_parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Target chunk size in tokens (default from settings).",
    )
    inspect_parser.add_argument(
        "--overlap",
        type=int,
        default=None,
        help="Token overlap for fixed/sub-split chunks (default from settings).",
    )
    inspect_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of chunks to print.",
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Search ingested chunks using hybrid (RRF), vector, or keyword (FTS) search.",
    )
    search_parser.add_argument(
        "--query",
        required=True,
        help="Search query text.",
    )
    search_parser.add_argument(
        "--tenant",
        required=True,
        help="Tenant identifier to scope search results.",
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top matching chunks to return (default: 5).",
    )
    search_parser.add_argument(
        "--mode",
        choices=["vector", "keyword", "hybrid"],
        default="hybrid",
        help="Search mode: vector, keyword (FTS), or hybrid (RRF, default).",
    )
    search_parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Per-retriever candidate count for hybrid RRF fusion (default: 20, or RERANK_CANDIDATE_K when reranking).",
    )
    search_parser.add_argument(
        "--role",
        action="append",
        dest="roles",
        default=None,
        help="Caller role for permission filtering (repeatable, default: employee).",
    )
    search_parser.add_argument(
        "--classification",
        action="append",
        dest="classifications",
        choices=["public", "internal", "confidential", "restricted"],
        default=None,
        help="Allowed document classification filter (repeatable).",
    )
    search_parser.add_argument(
        "--rewrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Rewrite the query with the configured LLM before retrieval.",
    )
    search_parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply cross-encoder reranking over candidate_k results.",
    )

    eval_parser = subparsers.add_parser(
        "eval-retrieval",
        help="Benchmark vector, keyword, and hybrid retrieval on a JSONL eval set.",
    )
    eval_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dev_set.jsonl"),
        help="Path to evaluation JSONL dataset (default: eval/dev_set.jsonl).",
    )
    eval_parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/reports/baseline.json"),
        help="Output path for JSON evaluation report (default: eval/reports/baseline.json).",
    )
    eval_parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Cutoff values for Hit Rate@k, Recall@k, and MRR@k (default: 5 10).",
    )
    eval_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate count per retriever for hybrid RRF (default: 20).",
    )
    eval_parser.add_argument(
        "--match-mode",
        choices=["chunk_id", "source"],
        default="chunk_id",
        help="Ground-truth matching mode: chunk_id (default) or source.",
    )

    ablation_parser = subparsers.add_parser(
        "eval-ablation",
        help="Run Step 2.9 ablation (Hybrid vs. +Reranker vs. +Rewriter+Reranker).",
    )
    ablation_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dev_set.jsonl"),
        help="Path to evaluation JSONL dataset (default: eval/dev_set.jsonl).",
    )
    ablation_parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/reports/ablation.json"),
        help="Output path for JSON ablation report (default: eval/reports/ablation.json).",
    )
    ablation_parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("eval/reports/ablation.md"),
        help="Output path for Markdown ablation summary (default: eval/reports/ablation.md).",
    )
    ablation_parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Cutoff k for Hit@k, Recall@k, and MRR@k (default: 5).",
    )
    ablation_parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Stage-1 candidate count for hybrid RRF (default: 20).",
    )
    ablation_parser.add_argument(
        "--match-mode",
        choices=["chunk_id", "source"],
        default="chunk_id",
        help="Ground-truth matching mode: chunk_id (default) or source.",
    )

    answers_parser = subparsers.add_parser(
        "eval-answers",
        help="Evaluate full QA answers (citations, abstention, and LLM-as-judge).",
    )
    answers_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dev_set.jsonl"),
        help="Path to evaluation JSONL dataset (default: eval/dev_set.jsonl).",
    )
    answers_parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/reports/answers_dev.json"),
        help="Output path for JSON answer evaluation report (default: eval/reports/answers_dev.json).",
    )
    answers_parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of retrieved chunks in QA context (default: 8).",
    )
    answers_parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Candidate count per retriever for hybrid RRF.",
    )
    answers_parser.add_argument(
        "--mode",
        choices=["vector", "keyword", "hybrid"],
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    answers_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override abstention similarity threshold.",
    )
    answers_parser.add_argument(
        "--rewrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Rewrite the query with the configured LLM before retrieval.",
    )
    answers_parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply cross-encoder reranking over candidate_k results.",
    )
    answers_parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip LLM-as-judge scoring and run deterministic checks only.",
    )
    answers_parser.add_argument(
        "--match-mode",
        choices=["chunk_id", "source"],
        default="chunk_id",
        help="Ground-truth matching mode for retrieval hit check (default: chunk_id).",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a grounded question with citations and abstention.",
    )
    ask_parser.add_argument("question", help="User question to answer.")
    ask_parser.add_argument("--tenant", required=True, help="Tenant identifier.")
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of retrieved evidence chunks (default: 8).",
    )
    ask_parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Per-retriever candidate count for hybrid RRF (default: 20, or RERANK_CANDIDATE_K when reranking).",
    )
    ask_parser.add_argument(
        "--mode",
        choices=["hybrid", "vector", "keyword"],
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    ask_parser.add_argument(
        "--role",
        action="append",
        dest="roles",
        default=None,
        help="Caller role for permission filtering (repeatable, default: employee).",
    )
    ask_parser.add_argument(
        "--classification",
        action="append",
        dest="classifications",
        choices=["public", "internal", "confidential", "restricted"],
        default=None,
        help="Allowed document classification filter (repeatable).",
    )
    ask_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override abstention similarity threshold.",
    )
    ask_parser.add_argument(
        "--rewrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Rewrite the query with the configured LLM before retrieval.",
    )
    ask_parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply cross-encoder reranking over candidate_k results.",
    )

    seed_parser = subparsers.add_parser(
        "seed-user",
        help="Create a user account for JWT authentication (prompts securely for password).",
    )
    seed_parser.add_argument("--email", required=True, help="User email address.")
    seed_parser.add_argument("--tenant", required=True, help="Tenant identifier.")
    seed_parser.add_argument(
        "--role",
        action="append",
        dest="roles",
        default=None,
        help="User role (repeatable, default: employee).",
    )
    seed_parser.add_argument(
        "--classification",
        action="append",
        dest="classifications",
        choices=["public", "internal", "confidential", "restricted"],
        default=None,
        help="Allowed document classification (repeatable, default: public internal).",
    )
    seed_parser.add_argument(
        "--admin",
        action="store_true",
        help="Grant tenant admin privileges.",
    )
    seed_parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read password from stdin instead of prompting interactively.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "migrate":
        applied = apply_migrations()
        if applied:
            print(f"Applied migrations: {', '.join(applied)}")
        else:
            print("No pending migrations.")
        return 0

    if args.command == "ingest":
        apply_migrations()
        summary = ingest_directory(
            tenant_id=args.tenant,
            path=args.path,
            force=args.force,
            classification=args.classification,
            allowed_roles=args.roles,
            prune=args.prune,
        )
        prune_suffix = f", pruned={summary.pruned}" if args.prune else ""
        print(
            f"Tenant '{summary.tenant_id}': total={summary.total}, "
            f"done={summary.done}, skipped={summary.skipped}, failed={summary.failed}{prune_suffix}"
        )
        for res in summary.results:
            if res.status == "failed":
                print(f"  [FAILED] {res.path}: {res.error}", file=sys.stderr)
            else:
                print(
                    f"  [{res.status.upper()}] {res.path} "
                    f"(id={res.document_id}, chunks={res.chunk_count})"
                )
        return 1 if summary.failed > 0 else 0

    if args.command == "inspect-chunks":
        doc_path: Path = args.doc
        if not doc_path.exists():
            matches = list(Path("corpus").rglob(doc_path.name))
            if not matches:
                print(f"Document not found: {doc_path}", file=sys.stderr)
                return 1
            doc_path = matches[0]

        settings = get_settings()
        cfg = ChunkingConfig(
            strategy=args.strategy or settings.chunk_strategy,
            chunk_size=args.chunk_size if args.chunk_size is not None else settings.chunk_size,
            overlap=args.overlap if args.overlap is not None else settings.chunk_overlap,
            tokenizer_model=settings.embedding_model,
            version=settings.chunking_version,
        )
        extracted = extract_document(doc_path)
        chunks = chunk_document(extracted, config=cfg)
        display_chunks = chunks[: args.limit] if args.limit else chunks

        print(
            f"Document: {doc_path} | strategy={cfg.strategy} | "
            f"chunk_size={cfg.chunk_size} | overlap={cfg.overlap} | total_chunks={len(chunks)}"
        )
        for chunk in display_chunks:
            if chunk.page_start is None:
                pages = "p.?"
            elif chunk.page_start == chunk.page_end:
                pages = f"p.{chunk.page_start}"
            else:
                pages = f"pp.{chunk.page_start}-{chunk.page_end}"
            heading = chunk.section_heading or "<none>"
            preview = chunk.content.replace("\n", " ")[:140]
            print(
                f"[{chunk.chunk_index}] tokens={chunk.token_count} chars={chunk.char_start}:{chunk.char_end} "
                f"{pages} heading={heading!r}\n    {preview}"
            )
        return 0

    if args.command == "search":
        apply_migrations()
        settings = get_settings()
        use_rewrite = settings.use_query_rewriter if args.rewrite is None else args.rewrite
        use_rerank = settings.use_reranker if args.rerank is None else args.rerank
        candidate_k = (
            (settings.rerank_candidate_k if use_rerank else 20)
            if args.candidate_k is None
            else args.candidate_k
        )
        search_query = rewrite_query(args.query) if use_rewrite else args.query
        fetch_k = max(candidate_k, args.top_k) if use_rerank else args.top_k

        if args.mode == "vector":
            results = search_vectors(
                query=search_query,
                tenant_id=args.tenant,
                top_k=fetch_k,
                user_roles=args.roles,
                allowed_classifications=args.classifications,
            )
        elif args.mode == "keyword":
            results = search_keywords(
                query=search_query,
                tenant_id=args.tenant,
                top_k=fetch_k,
                user_roles=args.roles,
                allowed_classifications=args.classifications,
            )
        else:
            results = search_hybrid(
                query=search_query,
                tenant_id=args.tenant,
                top_k=fetch_k,
                candidate_k=candidate_k,
                user_roles=args.roles,
                allowed_classifications=args.classifications,
            )
        if use_rerank and results:
            results = get_reranker().rerank(args.query, results, top_k=args.top_k)
        if not results:
            print("No matching chunks found.")
            return 0
        for rank, res in enumerate(results, start=1):
            if res.page_start is None:
                pages = "p.?"
            elif res.page_start == res.page_end:
                pages = f"p.{res.page_start}"
            else:
                pages = f"pp.{res.page_start}-{res.page_end}"
            heading = res.section_heading or "<none>"
            preview = res.content.replace("\n", " ")[:160]
            print(
                f"{rank}. score={res.score:.4f} chunk_id={res.chunk_id} "
                f"tenant={res.tenant_id} file={res.filename} {pages} heading={heading!r}\n"
                f"   {preview}"
            )
        return 0

    if args.command == "eval-retrieval":
        apply_migrations()
        report = run_evaluation(
            dataset_path=args.dataset,
            output_path=args.out,
            k_values=args.k,
            candidate_k=args.candidate_k,
            match_mode=args.match_mode,
        )
        print(
            f"Evaluated {report['answerable_questions']} answerable "
            f"({report['unanswerable_questions']} unanswerable) questions from {args.dataset}:"
        )
        for mode, metrics in report["summary"].items():
            formatted = "  ".join(
                f"{name}={val:.2f}" if name.endswith("_ms") else f"{name}={val:.4f}"
                for name, val in metrics.items()
            )
            print(f"  {mode:7s} -> {formatted}")
        print(f"Report saved to {args.out}")
        return 0

    if args.command == "eval-ablation":
        apply_migrations()
        report = run_ablation(
            dataset_path=args.dataset,
            output_path=args.out,
            markdown_path=args.md_out,
            k=args.k,
            candidate_k=args.candidate_k,
            match_mode=args.match_mode,
        )
        print(
            f"Ablation over {report['answerable_questions']} answerable questions "
            f"from {args.dataset}:"
        )
        for variant, metrics in report["summary"].items():
            formatted = "  ".join(
                f"{name}={val:.2f}" if name.endswith("_ms") else f"{name}={val:.4f}"
                for name, val in metrics.items()
            )
            print(f"  {variant:25s} -> {formatted}")
        print(f"JSON report saved to {args.out}")
        print(f"Markdown summary saved to {args.md_out}")
        return 0

    if args.command == "eval-answers":
        apply_migrations()
        report = run_answer_evaluation(
            dataset_path=args.dataset,
            output_path=args.out,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            mode=args.mode,
            abstention_threshold=args.threshold,
            rewrite=args.rewrite,
            rerank=args.rerank,
            use_judge=not args.no_judge,
            match_mode=args.match_mode,
            show_progress=True,
        )
        summary = report["summary"]
        print(
            f"Evaluated {summary['total_questions']} questions "
            f"({summary['answerable_questions']} answerable, "
            f"{summary['unanswerable_questions']} unanswerable) from {args.dataset}:"
        )
        print(
            f"  abstention_acc={summary['abstention_accuracy']:.4f}  "
            f"unanswerable_acc={summary['unanswerable_abstention_accuracy']:.4f}  "
            f"false_abstention={summary['false_abstention_rate']:.4f}"
        )
        print(
            f"  citation_valid={summary['citation_validity_rate']:.4f}  "
            f"answerable_cited={summary['answerable_citation_rate']:.4f}  "
            f"retrieval_failures={summary['retrieval_failures']}  "
            f"generation_failures={summary['generation_failures']}"
        )
        if summary["judged_count"]:
            print(
                f"  groundedness={summary['mean_groundedness']:.4f} "
                f"(pass={summary['groundedness_pass_rate']:.4f})  "
                f"citation_support={summary['mean_citation_support']:.4f} "
                f"(pass={summary['citation_support_pass_rate']:.4f})"
            )
        print(f"Report saved to {args.out}")
        return 0

    if args.command == "ask":
        apply_migrations()
        try:
            response = answer_question(
                question=args.question,
                tenant_id=args.tenant,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                mode=args.mode,
                user_roles=args.roles,
                allowed_classifications=args.classifications,
                abstention_threshold=args.threshold,
                rewrite=args.rewrite,
                rerank=args.rerank,
            )
        except (LLMError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(response.answer)
        if response.abstained:
            print(f"[abstained=True, retrieved={response.retrieved_count}]")
        else:
            print("\nCitations:")
            for cit in response.citations:
                if cit.page_start is None:
                    pages = "p.?"
                elif cit.page_start == cit.page_end:
                    pages = f"p.{cit.page_start}"
                else:
                    pages = f"pp.{cit.page_start}-{cit.page_end}"
                print(
                    f"  [chunk:{cit.chunk_id}] {cit.filename} ({pages}, score={cit.score:.4f}): "
                    f"{cit.snippet}"
                )
        return 0

    if args.command == "seed-user":
        apply_migrations()
        if args.password_stdin:
            password = sys.stdin.readline().rstrip("\r\n")
        else:
            password = getpass.getpass("Password: ")
            confirm = getpass.getpass("Confirm password: ")
            if password != confirm:
                print("Error: Passwords do not match.", file=sys.stderr)
                return 1
        classifications = args.classifications or list(DEFAULT_USER_CLASSIFICATIONS)
        try:
            user = create_user(
                email=args.email,
                password=password,
                tenant_id=args.tenant,
                roles=args.roles,
                allowed_classifications=classifications,
                is_admin=args.admin,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        except psycopg.errors.UniqueViolation:
            print(f"Error: User already exists for email {args.email!r}.", file=sys.stderr)
            return 1
        print(
            f"Created user id={user.user_id} email={user.email} "
            f"tenant={user.tenant_id} roles={list(user.roles)} "
            f"classifications={list(user.allowed_classifications)} admin={user.is_admin}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
