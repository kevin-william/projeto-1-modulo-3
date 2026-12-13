"""Camada de cache em tres niveis (N1 NLI, N2 manifesto FAISS, N3 analises verificadas)."""

from fonte.cache.cache_decisoes_nli import (
    VERSAO_PREPROCESSAMENTO_NLI,
    RepositorioDeCacheNliSqlite,
    gerar_chave_decisao_nli,
)

__all__ = [
    "VERSAO_PREPROCESSAMENTO_NLI",
    "RepositorioDeCacheNliSqlite",
    "gerar_chave_decisao_nli",
]
