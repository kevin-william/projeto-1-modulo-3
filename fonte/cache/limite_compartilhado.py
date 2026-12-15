"""Limite logico compartilhado entre as tabelas de cache SQLite."""

import sqlite3


def aplicar_limite_compartilhado(conexao: sqlite3.Connection, limite: int, agora: str) -> None:
    tabelas = [nome for nome in ("cache_decisoes_nli", "cache_analises_verificadas")
               if conexao.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (nome,)).fetchone()]
    for tabela in tabelas:
        conexao.execute(f"DELETE FROM {tabela} WHERE expira_em_utc IS NOT NULL AND expira_em_utc <= ?", (agora,))
    entradas = []
    for tabela in tabelas:
        entradas.extend((acesso, criado, tabela, chave, tamanho) for chave, tamanho, acesso, criado in
                        conexao.execute(f"SELECT chave, tamanho_bytes, ultimo_acesso_em_utc, criado_em_utc FROM {tabela}"))
    total = sum(item[4] for item in entradas)
    for _, _, tabela, chave, tamanho in sorted(entradas):
        if total <= limite:
            break
        conexao.execute(f"DELETE FROM {tabela} WHERE chave = ?", (chave,))
        total -= tamanho
