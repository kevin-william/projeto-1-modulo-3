"""Camada de cache em tres niveis (N1 NLI, N2 manifesto FAISS, N3 analises verificadas)."""

from fonte.cache.cache_decisoes_nli import (
    VERSAO_PREPROCESSAMENTO_NLI,
    RepositorioDeCacheNliSqlite,
    gerar_chave_decisao_nli,
)
from fonte.cache.manifesto_indice_faiss import (
    VERSAO_FORMATO_MANIFESTO_FAISS,
    VERSAO_SEGMENTADOR_PADRAO,
    ManifestoDeIndiceFaiss,
    ResultadoDeValidacaoDeManifesto,
    calcular_sha256_arquivo,
    gerar_e_salvar_manifesto_faiss,
    resolver_caminho_do_manifesto,
    validar_manifesto_faiss,
)

__all__ = [
    "ManifestoDeIndiceFaiss",
    "RepositorioDeCacheNliSqlite",
    "ResultadoDeValidacaoDeManifesto",
    "VERSAO_FORMATO_MANIFESTO_FAISS",
    "VERSAO_PREPROCESSAMENTO_NLI",
    "VERSAO_SEGMENTADOR_PADRAO",
    "calcular_sha256_arquivo",
    "gerar_chave_decisao_nli",
    "gerar_e_salvar_manifesto_faiss",
    "resolver_caminho_do_manifesto",
    "validar_manifesto_faiss",
]
