"""Historico duravel de turnos completos em SQLite."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from collections.abc import Sequence
from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem


class RepositorioDeSessoesSqlite:
    def __init__(self, caminho_do_banco: str | Path) -> None:
        self.caminho_do_banco = str(caminho_do_banco)

    def registrar_turno(self, identificador_do_perfil: str, identificador_da_sessao: str,
                        identificador_do_turno: str, mensagens: Sequence[MensagemDaConversa]) -> None:
        if [m.papel for m in mensagens] != [PapelDaMensagem.USUARIO, PapelDaMensagem.ASSISTENTE]:
            raise ValueError("Um turno confirmado deve conter usuario e assistente.")
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("PRAGMA foreign_keys = ON")
            existentes = conexao.execute(
                "SELECT papel_da_mensagem, conteudo_da_mensagem FROM historico_de_conversas WHERE identificador_do_perfil=? AND identificador_da_sessao=? AND identificador_do_turno=? ORDER BY identificador",
                (identificador_do_perfil, identificador_da_sessao, identificador_do_turno)).fetchall()
            esperado = [(m.papel.value, m.conteudo) for m in mensagens]
            if existentes:
                if existentes != esperado:
                    raise ValueError("Identificador de turno ja utilizado com outro conteudo.")
                return
            conexao.executemany(
                "INSERT INTO historico_de_conversas (identificador_do_perfil, identificador_da_sessao, identificador_do_turno, papel_da_mensagem, conteudo_da_mensagem) VALUES (?, ?, ?, ?, ?)",
                [(identificador_do_perfil, identificador_da_sessao, identificador_do_turno, m.papel.value, m.conteudo) for m in mensagens])

    def listar_mensagens(self, identificador_do_perfil: str, identificador_da_sessao: str) -> list[MensagemDaConversa]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute("SELECT papel_da_mensagem, conteudo_da_mensagem FROM historico_de_conversas WHERE identificador_do_perfil=? AND identificador_da_sessao=? ORDER BY identificador", (identificador_do_perfil, identificador_da_sessao)).fetchall()
        return [MensagemDaConversa(papel=papel, conteudo=conteudo) for papel, conteudo in linhas]

    def buscar_turno(self, perfil: str, sessao: str, turno: str) -> list[MensagemDaConversa]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute("SELECT papel_da_mensagem, conteudo_da_mensagem FROM historico_de_conversas WHERE identificador_do_perfil=? AND identificador_da_sessao=? AND identificador_do_turno=? ORDER BY identificador", (perfil, sessao, turno)).fetchall()
        return [MensagemDaConversa(papel=papel, conteudo=conteudo) for papel, conteudo in linhas]

    def obter_resumo(self, perfil: str, sessao: str) -> tuple[str, int]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("CREATE TABLE IF NOT EXISTS resumos_de_sessao (perfil TEXT NOT NULL, sessao TEXT NOT NULL, resumo TEXT NOT NULL, quantidade INTEGER NOT NULL, PRIMARY KEY (perfil, sessao))")
            linha = conexao.execute("SELECT resumo, quantidade FROM resumos_de_sessao WHERE perfil=? AND sessao=?", (perfil, sessao)).fetchone()
        return (linha[0], linha[1]) if linha else ("", 0)

    def registrar_resumo(self, perfil: str, sessao: str, resumo: str, quantidade: int) -> None:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("CREATE TABLE IF NOT EXISTS resumos_de_sessao (perfil TEXT NOT NULL, sessao TEXT NOT NULL, resumo TEXT NOT NULL, quantidade INTEGER NOT NULL, PRIMARY KEY (perfil, sessao))")
            conexao.execute("INSERT INTO resumos_de_sessao VALUES (?, ?, ?, ?) ON CONFLICT(perfil, sessao) DO UPDATE SET resumo=excluded.resumo, quantidade=excluded.quantidade WHERE excluded.quantidade >= quantidade", (perfil, sessao, resumo, quantidade))
