"""Abertura compartilhada de conexoes SQLite dos repositorios."""

import sqlite3
from pathlib import Path


def abrir_conexao_sqlite(caminho_do_banco: Path, *, isolation_level: str | None) -> sqlite3.Connection:
    if not caminho_do_banco.is_file():
        raise sqlite3.OperationalError("Banco de dados SQLite nao encontrado.")
    conexao = sqlite3.connect(
        str(caminho_do_banco),
        timeout=30.0,
        isolation_level=isolation_level,
    )
    try:
        conexao.execute("PRAGMA foreign_keys = ON;")
        conexao.execute("PRAGMA busy_timeout = 30000;")
    except Exception:
        conexao.close()
        raise
    return conexao
