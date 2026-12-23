"""Database connection pool, helpers, and SQL migration runner."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import re
import threading

from pgvector.psycopg import register_vector
import psycopg
from psycopg.pq import TransactionStatus
from psycopg_pool import ConnectionPool

from rag_assistant.config import get_settings

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
_CONNECT_TIMEOUT_IN_DSN = re.compile(r"(?:^|[?&\s])connect_timeout\s*=")
_MIGRATION_ADVISORY_LOCK_ID = 72491820413

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()


def _connect_kwargs(dsn: str, connect_timeout: int) -> dict[str, int]:
    """Return connect_timeout kwarg unless already configured in the DSN."""
    if _CONNECT_TIMEOUT_IN_DSN.search(dsn):
        return {}
    return {"connect_timeout": connect_timeout}


def _try_register_vector(conn: psycopg.Connection) -> None:
    """Register pgvector type adapters if the vector extension is installed."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # Happens on a fresh DB before 003_pgvector.sql creates the vector extension.
        conn.rollback()


def _configure_pool_connection(conn: psycopg.Connection) -> None:
    """Configure each physical pooled connection once when created."""
    _try_register_vector(conn)
    # psycopg_pool requires configure() to leave the connection in IDLE state.
    if conn.info.transaction_status == TransactionStatus.INTRANS:
        conn.commit()
    elif conn.info.transaction_status == TransactionStatus.INERROR:
        conn.rollback()


def init_pool(
    database_url: str | None = None,
    *,
    min_size: int | None = None,
    max_size: int | None = None,
    timeout: float | None = None,
) -> ConnectionPool:
    """Initialize and open the process-wide psycopg connection pool."""
    settings = get_settings()
    url = database_url or settings.database_url
    pool = ConnectionPool(
        conninfo=url,
        kwargs=_connect_kwargs(url, settings.db_connect_timeout_seconds),
        min_size=settings.db_pool_min_size if min_size is None else min_size,
        max_size=settings.db_pool_max_size if max_size is None else max_size,
        timeout=settings.db_pool_timeout_seconds if timeout is None else timeout,
        max_lifetime=1800.0,
        max_idle=300.0,
        check=ConnectionPool.check_connection,
        configure=_configure_pool_connection,
        open=True,
    )
    with _pool_lock:
        global _pool
        previous = _pool
        _pool = pool
    if previous is not None and not previous.closed:
        previous.close()
    return pool


def close_pool() -> None:
    """Close and clear the process-wide connection pool if active."""
    with _pool_lock:
        global _pool
        active = _pool
        _pool = None
    if active is not None and not active.closed:
        active.close()


def get_pool() -> ConnectionPool | None:
    """Return the active connection pool, or None if not initialized."""
    with _pool_lock:
        return _pool if _pool is not None and not _pool.closed else None


@contextmanager
def get_connection(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Borrow a pooled connection when active, or open a direct connection otherwise."""
    if database_url is None:
        active_pool = get_pool()
        if active_pool is not None:
            with active_pool.connection() as conn:
                yield conn
            return

    settings = get_settings()
    url = database_url or settings.database_url
    with psycopg.connect(
        url,
        **_connect_kwargs(url, settings.db_connect_timeout_seconds),
    ) as conn:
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

    url = database_url or get_settings().database_url
    # Always use a direct connection so migrations run before pooled connections register pgvector.
    with psycopg.connect(url) as conn:
        _try_register_vector(conn)
        with conn.cursor() as cur:
            # Serialize concurrent api/worker startups against a fresh database.
            cur.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_ADVISORY_LOCK_ID,))
            conn.commit()
            try:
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
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_ADVISORY_LOCK_ID,))
                conn.commit()

    return applied
