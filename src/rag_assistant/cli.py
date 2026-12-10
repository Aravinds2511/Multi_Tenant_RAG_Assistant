"""CLI entry point for rag-assistant."""

import argparse
import logging
from pathlib import Path
import sys

from rag_assistant.db import apply_migrations
from rag_assistant.ingestion.pipeline import ingest_directory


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
        summary = ingest_directory(tenant_id=args.tenant, path=args.path)
        print(
            f"Tenant '{summary.tenant_id}': total={summary.total}, "
            f"done={summary.done}, skipped={summary.skipped}, failed={summary.failed}"
        )
        for res in summary.results:
            if res.status == "failed":
                print(f"  [FAILED] {res.path}: {res.error}", file=sys.stderr)
            else:
                print(f"  [{res.status.upper()}] {res.path} (id={res.document_id})")
        return 1 if summary.failed > 0 else 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
