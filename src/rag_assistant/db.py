"""Database connection helpers and SQL migration runner."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pgvector.psycopg import register_vector
import psycopg

from rag_assistant.config import get_settings

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def _try_register_vector(conn: psycopg.Connection) -> None:
    """Register pgvector type adapters if the vector extension is installed."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # Happens on a fresh DB before 003_pgvector.sql creates the vector extension.
        conn.rollback()


@contextmanager
def get_connection(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Yield a psycopg connection with pgvector registered and close it on exit."""
    url = database_url or get_settings().database_url
    with psycopg.connect(url) as conn:
        _try_register_vector(conn)
        yield conn


def apply_migrations(
    migrations_dir: Path | None = None,
    database_url: str | None = None,
) -> list[str]:
    """Apply pending *.sql migrations in lexical order and return applied filenames."""
    target_dir = migrations_dir or DEFAULT_MIGRATIONS_DIR
    if not target_dir.exists():
        return []

    sql_files = sorted(target_dir.glob("*.sql"))
    applied: list[str] = []

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute("SELECT filename FROM schema_migrations")
            already_applied = {row[0] for row in cur.fetchall()}

            for sql_file in sql_files:
                if sql_file.name in already_applied:
                    continue
                sql = sql_file.read_text(encoding="utf-8")
                cur.execute(sql)
                cur.execute(
                    "INSERT INTO schema_migrations (filename) VALUES (%s)",
                    (sql_file.name,),
                )
                applied.append(sql_file.name)
        conn.commit()

    return applied
