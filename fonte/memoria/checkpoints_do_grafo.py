"""Armazenamento local dos pontos de retomada do LangGraph."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout
from langgraph.checkpoint.sqlite import SqliteSaver
from fonte.agente.coordenacao_documental import serializador_documental


def criar_checkpointer_local(caminho_do_banco: Path) -> SqliteSaver:
    """Separa os checkpoints do banco consultado pelas ferramentas do agente."""
    arquivo = caminho_do_banco.with_name(f"{caminho_do_banco.stem}.checkpoints.sqlite3")
    return SqliteSaver(
        sqlite3.connect(arquivo, check_same_thread=False, timeout=10),
        serde=serializador_documental(),
    )


class ExecucaoEmAndamento(RuntimeError):
    """Uma thread já tem uma execução ativa ou aguardando decisão."""


class AdmissaoDeTurnos:
    """Admite uma execução por thread, usando uma trava entre processos."""

    def __init__(self, caminho_do_banco: Path) -> None:
        self._diretorio = caminho_do_banco.with_name(f"{caminho_do_banco.stem}.checkpoints")
        self._diretorio.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def reservar(self, chave_da_thread: str):
        trava = FileLock(self._diretorio / f"{chave_da_thread}.lock")
        try:
            trava.acquire(timeout=0)
        except Timeout as erro:
            raise ExecucaoEmAndamento("Esta conversa já está processando outra solicitação.") from erro
        try:
            yield
        finally:
            trava.release()
