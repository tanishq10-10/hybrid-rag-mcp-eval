"""Offline FastMCP analytics server exposing hybrid_search, read-only sql_query,
and get_document_chunk tools with strict SQL injection & write protection.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieval.dense import DEFAULT_CORPUS_PATH, load_corpus_documents
from retrieval.hybrid_rrf import get_hybrid_retriever

DEFAULT_DB_PATH = ROOT_DIR / "data" / "structured_metrics.db"
MAX_SQL_ROWS = 200
MAX_TOP_K = 50

FORBIDDEN_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "PRAGMA",
        "ATTACH",
        "DETACH",
        "VACUUM",
        "CREATE",
        "REPLACE",
        "REINDEX",
        "ANALYZE",
        "TRIGGER",
        "SAVEPOINT",
        "RELEASE",
        "ROLLBACK",
        "COMMIT",
        "BEGIN",
        "TRANSACTION",
        "LOAD_EXTENSION",
    }
)

_WORD_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CORPUS_CACHE: dict[str, dict[str, dict[str, Any]]] = {}

mcp = FastMCP("hybrid-rag-mcp-eval")


def _scan_sql_surface(query: str) -> tuple[str, str]:
    """Return (comment_free_sql, comment_and_literal_masked_sql).

    Strips SQL comments (`-- ...` and `/* ... */`) and validates balanced quotes.
    In the masked surface, single-quoted string contents are replaced with spaces
    so safe literal values (e.g. `'delete'`) do not trigger keyword blocks while
    preserving exact statement structure and semicolons.
    """
    n = len(query)
    i = 0
    clean_chars: list[str] = []
    masked_chars: list[str] = []

    while i < n:
        ch = query[i]
        nxt = query[i + 1] if i + 1 < n else ""

        # Line comment: -- ... \n
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and query[i] != "\n":
                i += 1
            clean_chars.append(" ")
            masked_chars.append(" ")
            continue

        # Block comment: /* ... */
        if ch == "/" and nxt == "*":
            end = query.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated SQL block comment.")
            i = end + 2
            clean_chars.append(" ")
            masked_chars.append(" ")
            continue

        # Single-quoted string literal: '...' with '' escape
        if ch == "'":
            start = i
            i += 1
            closed = False
            while i < n:
                if query[i] == "'":
                    if i + 1 < n and query[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError("Unterminated SQL single-quoted string literal.")
            literal = query[start:i]
            clean_chars.append(literal)
            masked_chars.append("''")
            continue

        # Double-quoted or backtick identifier
        if ch in ('"', "`"):
            quote = ch
            start = i
            i += 1
            closed = False
            while i < n:
                if query[i] == quote:
                    if i + 1 < n and query[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError("Unterminated SQL identifier quote.")
            ident = query[start:i]
            clean_chars.append(ident)
            masked_chars.append(ident)
            continue

        clean_chars.append(ch)
        masked_chars.append(ch)
        i += 1

    return "".join(clean_chars), "".join(masked_chars)


def validate_readonly_sql(query: str) -> str:
    """Validate that `query` is a strictly read-only single SELECT/WITH SQL statement.

    Blocks INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA, ATTACH, DETACH, VACUUM,
    DDL/transaction commands, and multi-statement `;` queries.
    Returns the comment-stripped normalized SQL string without a trailing semicolon.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("SQL query must be a non-empty string.")

    clean_sql, masked_sql = _scan_sql_surface(query)
    masked_stripped = masked_sql.strip()
    clean_stripped = clean_sql.strip()

    if not masked_stripped:
        raise ValueError("SQL query contains no executable tokens.")

    # Reject any semicolon except an optional single trailing statement terminator.
    if ";" in masked_stripped:
        if masked_stripped.endswith(";"):
            without_trailing = masked_stripped[:-1].strip()
            if not without_trailing or ";" in without_trailing:
                raise ValueError("Multi-statement SQL queries with ';' are not allowed.")
            clean_stripped = clean_stripped[:-1].strip()
            masked_stripped = without_trailing
        else:
            raise ValueError("Multi-statement SQL queries with ';' are not allowed.")

    tokens = [tok.upper() for tok in _WORD_TOKEN_RE.findall(masked_stripped)]
    if not tokens:
        raise ValueError("SQL query contains no valid SQL keywords.")

    if tokens[0] not in {"SELECT", "WITH"}:
        raise ValueError(
            f"Only read-only SELECT or WITH queries are allowed (got '{tokens[0]}')."
        )

    for tok in tokens:
        if tok in FORBIDDEN_SQL_KEYWORDS:
            raise ValueError(
                f"Forbidden SQL keyword '{tok}' detected in read-only query."
            )

    return clean_stripped


def _readonly_sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """SQLite C-level authorizer permitting strictly read-only SELECT execution."""
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
    if action in allowed_actions:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:
        fn_name = (arg2 or arg1 or "").lower()
        if fn_name in {"load_extension", "fts3_tokenizer"}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _get_corpus_map(corpus_path: Path | str = DEFAULT_CORPUS_PATH) -> dict[str, dict[str, Any]]:
    """Load and cache corpus documents keyed by doc_id."""
    resolved = str(Path(corpus_path).resolve())
    if resolved not in _CORPUS_CACHE:
        docs = load_corpus_documents(corpus_path)
        _CORPUS_CACHE[resolved] = {doc["doc_id"]: doc for doc in docs}
    return _CORPUS_CACHE[resolved]


def hybrid_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search technical/product/DS corpus using BM25 + FAISS Reciprocal Rank Fusion."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must be a non-empty string.")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")

    retriever = get_hybrid_retriever()
    return retriever.search_detailed(query=query, top_k=top_k)


def execute_readonly_sql(
    query: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    max_rows: int = MAX_SQL_ROWS,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query against a SQLite database file."""
    cleaned_sql = validate_readonly_sql(query)
    resolved_db = Path(db_path)
    if not resolved_db.exists():
        raise FileNotFoundError(f"SQLite database not found: {resolved_db}")

    uri = f"file:{resolved_db.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.set_authorizer(_readonly_sqlite_authorizer)
        cursor = conn.execute(cleaned_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [dict(row) for row in fetched[:max_rows]]
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    except sqlite3.Error as exc:
        raise ValueError(f"SQLite read-only execution error: {exc}") from exc
    finally:
        conn.close()


def sql_query(query: str) -> dict[str, Any]:
    """Execute a validated read-only SQL query against structured_metrics.db."""
    return execute_readonly_sql(query=query, db_path=DEFAULT_DB_PATH, max_rows=MAX_SQL_ROWS)


def fetch_document_chunk(
    doc_id: str,
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
) -> dict[str, Any]:
    """Retrieve a full corpus document chunk and metadata by exact doc_id."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string.")

    corpus_map = _get_corpus_map(corpus_path)
    key = doc_id.strip()
    if key not in corpus_map:
        raise ValueError(f"Document '{key}' not found in corpus.")
    return corpus_map[key]


def get_document_chunk(doc_id: str) -> dict[str, Any]:
    """Retrieve a full corpus document chunk and metadata by exact doc_id."""
    return fetch_document_chunk(doc_id=doc_id, corpus_path=DEFAULT_CORPUS_PATH)


# Register tools on FastMCP while preserving direct Python callability for local use/tests.
mcp.tool()(hybrid_search)
mcp.tool()(sql_query)
mcp.tool()(get_document_chunk)


if __name__ == "__main__":
    mcp.run()
