"""Armazenamento local dos pontos de retomada do LangGraph."""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


def criar_checkpointer_local(caminho_do_banco: Path) -> SqliteSaver:
    """Separa os checkpoints do banco consultado pelas ferramentas do agente."""
    arquivo = caminho_do_banco.with_name(f"{caminho_do_banco.stem}.checkpoints.sqlite3")
    return SqliteSaver(sqlite3.connect(arquivo, check_same_thread=False, timeout=10))
