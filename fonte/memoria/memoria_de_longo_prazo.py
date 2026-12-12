"""Memorias CoALA duraveis, filtradas por perfil antes da comparacao vetorial."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from fonte.adaptadores.vetorizador_compativel import VetorizadorCompativelComBulas
from fonte.configuracao.contratos_de_dominio import RegistroDeMemoria, TipoDeMemoria
from fonte.memoria.fatos_declarados import extrair_fatos_declarados

GRAVAR_MEMORIA = """
    INSERT INTO memorias_coala
        (perfil, identificador, tipo, conteudo, origem, ordem_de_confirmacao)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(perfil, identificador) DO UPDATE SET
        tipo=excluded.tipo, conteudo=excluded.conteudo, origem=excluded.origem,
        ordem_de_confirmacao=excluded.ordem_de_confirmacao
    WHERE excluded.ordem_de_confirmacao >= memorias_coala.ordem_de_confirmacao
"""


def migrar_memorias_legadas(conexao: sqlite3.Connection) -> None:
    """Consolida declaracoes legadas na ordem em que foram registradas."""
    colunas = {coluna[1] for coluna in conexao.execute("PRAGMA table_info(memorias_coala)")}
    if "ordem_de_confirmacao" in colunas:
        return
    conexao.execute(
        "ALTER TABLE memorias_coala ADD COLUMN ordem_de_confirmacao INTEGER NOT NULL DEFAULT 0"
    )
    legadas = conexao.execute(
        "SELECT perfil, conteudo, origem FROM memorias_coala WHERE tipo=? ORDER BY rowid",
        (TipoDeMemoria.SEMANTICA.value,),
    ).fetchall()
    conexao.execute("DELETE FROM memorias_coala WHERE tipo=?", (TipoDeMemoria.SEMANTICA.value,))
    for perfil, conteudo, origem in legadas:
        for identificador, declaracao in extrair_fatos_declarados(conteudo).items():
            conexao.execute(
                GRAVAR_MEMORIA,
                (perfil, identificador, TipoDeMemoria.SEMANTICA.value, declaracao, origem, 0),
            )


class MemoriaDeLongoPrazoSqlite:
    def __init__(self, caminho_do_banco: str | Path, vetorizador=None) -> None:
        self.caminho_do_banco = str(caminho_do_banco)
        self.vetorizador = vetorizador or VetorizadorCompativelComBulas()
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("BEGIN IMMEDIATE")
            conexao.execute("""
                CREATE TABLE IF NOT EXISTS memorias_coala (
                    perfil TEXT NOT NULL,
                    identificador TEXT NOT NULL,
                    tipo TEXT NOT NULL,
                    conteudo TEXT NOT NULL,
                    origem TEXT NOT NULL,
                    ordem_de_confirmacao INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (perfil, identificador)
                )
            """)
            migrar_memorias_legadas(conexao)

    def registrar_memoria(self, registro: RegistroDeMemoria) -> None:
        if registro.tipo == TipoDeMemoria.PROCEDURAL:
            raise ValueError("Regras procedurais pertencem as politicas do agente.")
        if not registro.origem:
            raise ValueError("A memoria deve registrar sua origem ou referencia de verificacao.")
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute(
                GRAVAR_MEMORIA,
                (
                    registro.identificador_do_perfil,
                    registro.identificador,
                    registro.tipo.value,
                    registro.conteudo,
                    registro.origem,
                    registro.ordem_de_confirmacao,
                ),
            )

    def recuperar_memorias(
        self, identificador_do_perfil: str, consulta: str, quantidade_de_resultados: int
    ) -> list[RegistroDeMemoria]:
        if quantidade_de_resultados <= 0:
            return []
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute(
                """SELECT identificador, tipo, conteudo, origem, ordem_de_confirmacao
                   FROM memorias_coala WHERE perfil=?
                   ORDER BY ordem_de_confirmacao DESC, rowid DESC""",
                (identificador_do_perfil,),
            ).fetchall()
        if not linhas:
            return []

        vetores = np.asarray(self.vetorizador.embed_documents([linha[2] for linha in linhas]))
        consulta_vetorial = np.asarray(self.vetorizador.embed_query(consulta))
        denominadores = np.linalg.norm(vetores, axis=1) * np.linalg.norm(consulta_vetorial)
        similaridades = np.divide(
            vetores @ consulta_vetorial, denominadores,
            out=np.zeros(len(linhas)), where=denominadores != 0,
        )
        indices = sorted(range(len(linhas)), key=lambda indice: -similaridades[indice])
        return [
            RegistroDeMemoria(
                identificador=linhas[indice][0],
                identificador_do_perfil=identificador_do_perfil,
                tipo=linhas[indice][1],
                conteudo=linhas[indice][2],
                origem=linhas[indice][3],
                ordem_de_confirmacao=linhas[indice][4],
            )
            for indice in indices[:quantidade_de_resultados]
        ]
