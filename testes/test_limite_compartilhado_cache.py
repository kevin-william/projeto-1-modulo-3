"""Regressoes do limite global das tabelas de cache."""

import sqlite3

from fonte.cache.limite_compartilhado import aplicar_limite_compartilhado


def test_limite_soma_tabelas_e_preserva_tabelas_alheias():
    conexao = sqlite3.connect(":memory:")
    for tabela in ("cache_decisoes_nli", "cache_analises_verificadas"):
        conexao.execute(f"CREATE TABLE {tabela} (chave TEXT, tamanho_bytes INTEGER, "
                        "ultimo_acesso_em_utc TEXT, criado_em_utc TEXT, expira_em_utc TEXT)")
    conexao.execute("CREATE TABLE sessoes (conteudo TEXT)")
    conexao.execute("INSERT INTO sessoes VALUES ('preservado')")
    conexao.execute("INSERT INTO cache_decisoes_nli VALUES ('antiga', 70, '1', '1', NULL)")
    conexao.execute("INSERT INTO cache_analises_verificadas VALUES ('nova', 70, '2', '2', NULL)")
    aplicar_limite_compartilhado(conexao, 100, '0')
    assert conexao.execute("SELECT COUNT(*) FROM cache_decisoes_nli").fetchone()[0] == 0
    assert conexao.execute("SELECT COUNT(*) FROM cache_analises_verificadas").fetchone()[0] == 1
    assert conexao.execute("SELECT conteudo FROM sessoes").fetchone()[0] == 'preservado'
