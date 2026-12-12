"""Memorias CoALA duraveis, filtradas por perfil antes da comparacao vetorial."""
from __future__ import annotations
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
from fonte.adaptadores.vetorizador_compativel import VetorizadorCompativelComBulas
from fonte.configuracao.contratos_de_dominio import RegistroDeMemoria, TipoDeMemoria


class MemoriaDeLongoPrazoSqlite:
    def __init__(self, caminho_do_banco: str | Path, vetorizador=None) -> None:
        self.caminho_do_banco = str(caminho_do_banco)
        self.vetorizador = vetorizador or VetorizadorCompativelComBulas()
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("CREATE TABLE IF NOT EXISTS memorias_coala (perfil TEXT NOT NULL, identificador TEXT NOT NULL, tipo TEXT NOT NULL, conteudo TEXT NOT NULL, origem TEXT NOT NULL, PRIMARY KEY (perfil, identificador))")

    def registrar_memoria(self, registro: RegistroDeMemoria) -> None:
        if registro.tipo == TipoDeMemoria.PROCEDURAL:
            raise ValueError("Regras procedurais pertencem as politicas do agente.")
        if not registro.origem:
            raise ValueError("A memoria deve registrar sua origem ou referencia de verificacao.")
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("INSERT INTO memorias_coala VALUES (?, ?, ?, ?, ?) ON CONFLICT(perfil, identificador) DO UPDATE SET tipo=excluded.tipo, conteudo=excluded.conteudo, origem=excluded.origem", (registro.identificador_do_perfil, registro.identificador, registro.tipo.value, registro.conteudo, registro.origem))

    def recuperar_memorias(self, identificador_do_perfil: str, consulta: str, quantidade_de_resultados: int) -> list[RegistroDeMemoria]:
        if quantidade_de_resultados <= 0:
            return []
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute("SELECT identificador, tipo, conteudo, origem FROM memorias_coala WHERE perfil=? ORDER BY rowid DESC", (identificador_do_perfil,)).fetchall()
        if not linhas:
            return []
        vetores = np.asarray(self.vetorizador.embed_documents([linha[2] for linha in linhas]))
        consulta_vetorial = np.asarray(self.vetorizador.embed_query(consulta))
        denominadores = np.linalg.norm(vetores, axis=1) * np.linalg.norm(consulta_vetorial)
        similaridades = np.divide(vetores @ consulta_vetorial, denominadores, out=np.zeros(len(linhas)), where=denominadores != 0)
        indices = sorted(range(len(linhas)), key=lambda indice: -similaridades[indice])[:quantidade_de_resultados]
        return [RegistroDeMemoria(identificador=linhas[i][0], identificador_do_perfil=identificador_do_perfil, tipo=linhas[i][1], conteudo=linhas[i][2], origem=linhas[i][3]) for i in indices]
