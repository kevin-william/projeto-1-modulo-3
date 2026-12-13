"""Historico duravel de turnos completos em SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from fonte.configuracao.contratos_de_dominio import (
    MensagemDaConversa,
    PapelDaMensagem,
    RegistroDeMemoria,
    ResumoDeSessao,
)


class RepositorioDeSessoesSqlite:
    def __init__(self, caminho_do_banco: str | Path) -> None:
        self.caminho_do_banco = str(caminho_do_banco)
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("""
                CREATE TABLE IF NOT EXISTS memorias_pendentes_do_turno (
                    perfil TEXT NOT NULL,
                    sessao TEXT NOT NULL,
                    turno TEXT NOT NULL,
                    identificador TEXT NOT NULL,
                    registro TEXT NOT NULL,
                    PRIMARY KEY (perfil, sessao, turno, identificador)
                )
            """)

    def registrar_turno(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        mensagens: Sequence[MensagemDaConversa],
        memorias_pendentes: Sequence[RegistroDeMemoria] = (),
    ) -> None:
        if [mensagem.papel for mensagem in mensagens] != [
            PapelDaMensagem.USUARIO, PapelDaMensagem.ASSISTENTE
        ]:
            raise ValueError("Um turno confirmado deve conter usuario e assistente.")
        if any(memoria.identificador_do_perfil != identificador_do_perfil
               for memoria in memorias_pendentes):
            raise ValueError("A memoria pendente deve pertencer ao perfil do turno.")

        chave = (identificador_do_perfil, identificador_da_sessao, identificador_do_turno)
        esperado = [(mensagem.papel.value, mensagem.conteudo) for mensagem in mensagens]
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("PRAGMA foreign_keys = ON")
            conexao.execute("BEGIN IMMEDIATE")
            existentes = conexao.execute(
                """SELECT papel_da_mensagem, conteudo_da_mensagem FROM historico_de_conversas
                   WHERE identificador_do_perfil=? AND identificador_da_sessao=?
                     AND identificador_do_turno=? ORDER BY identificador""",
                chave,
            ).fetchall()
            if existentes:
                if existentes != esperado:
                    raise ValueError("Identificador de turno ja utilizado com outro conteudo.")
                return

            conexao.executemany(
                """INSERT INTO historico_de_conversas (
                       identificador_do_perfil, identificador_da_sessao,
                       identificador_do_turno, papel_da_mensagem, conteudo_da_mensagem
                   ) VALUES (?, ?, ?, ?, ?)""",
                [(*chave, papel, conteudo) for papel, conteudo in esperado],
            )
            if memorias_pendentes:
                ordem, = conexao.execute(
                    """SELECT MIN(identificador) FROM historico_de_conversas
                       WHERE identificador_do_perfil=? AND identificador_da_sessao=?
                         AND identificador_do_turno=?""",
                    chave,
                ).fetchone()
                for memoria in memorias_pendentes:
                    registro = memoria.model_copy(update={"ordem_de_confirmacao": ordem})
                    conexao.execute(
                        """INSERT INTO memorias_pendentes_do_turno
                           (perfil, sessao, turno, identificador, registro) VALUES (?, ?, ?, ?, ?)""",
                        (*chave, registro.identificador, registro.model_dump_json()),
                    )

    def listar_mensagens(
        self, identificador_do_perfil: str, identificador_da_sessao: str
    ) -> list[MensagemDaConversa]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute(
                """SELECT papel_da_mensagem, conteudo_da_mensagem FROM historico_de_conversas
                   WHERE identificador_do_perfil=? AND identificador_da_sessao=?
                   ORDER BY identificador""",
                (identificador_do_perfil, identificador_da_sessao),
            ).fetchall()
        return [MensagemDaConversa(papel=papel, conteudo=conteudo) for papel, conteudo in linhas]

    def listar_sessoes(
        self, identificador_do_perfil: str, modo: str
    ) -> list[ResumoDeSessao]:
        """Lista sessoes persistidas para o perfil e modo, ordenadas pela atividade mais recente.

        Sessoes legadas gravadas sem o prefixo `streamlit:<modo>:` sao preservadas no banco,
        mas nao sao expostas por nao possuírem associacao inequivoca de modo.
        """
        if not identificador_do_perfil or not modo:
            return []
        prefixo = f"streamlit:{modo}:"
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute(
                """SELECT
                       identificador_da_sessao,
                       COUNT(*) AS total_mensagens,
                       COUNT(DISTINCT identificador_do_turno) AS total_turnos,
                       MAX(criado_em) AS ultima_atividade,
                       MAX(identificador) AS ultima_ordem
                   FROM historico_de_conversas
                   WHERE identificador_do_perfil = ?
                     AND LENGTH(identificador_da_sessao) > LENGTH(?)
                     AND SUBSTR(identificador_da_sessao, 1, LENGTH(?)) = ?
                   GROUP BY identificador_da_sessao
                   ORDER BY ultima_atividade DESC, ultima_ordem DESC, identificador_da_sessao ASC""",
                (identificador_do_perfil, prefixo, prefixo, prefixo),
            ).fetchall()

        resumos: list[ResumoDeSessao] = []
        for identificador_completo, total_mensagens, total_turnos, ultima_atividade, _ in linhas:
            identificador_curto = identificador_completo[len(prefixo) :]
            if not identificador_curto:
                continue
            resumos.append(
                ResumoDeSessao(
                    identificador_completo=identificador_completo,
                    identificador_da_sessao=identificador_curto,
                    identificador_do_perfil=identificador_do_perfil,
                    modo=modo,
                    quantidade_de_mensagens=int(total_mensagens),
                    quantidade_de_turnos=int(total_turnos),
                    ultima_atividade_em=str(ultima_atividade or ""),
                )
            )
        return resumos

    def buscar_turno(
        self, identificador_do_perfil: str, identificador_da_sessao: str, identificador_do_turno: str
    ) -> list[MensagemDaConversa]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute(
                """SELECT papel_da_mensagem, conteudo_da_mensagem FROM historico_de_conversas
                   WHERE identificador_do_perfil=? AND identificador_da_sessao=?
                     AND identificador_do_turno=? ORDER BY identificador""",
                (identificador_do_perfil, identificador_da_sessao, identificador_do_turno),
            ).fetchall()
        return [MensagemDaConversa(papel=papel, conteudo=conteudo) for papel, conteudo in linhas]

    def listar_memorias_pendentes(
        self, identificador_do_perfil: str, identificador_da_sessao: str, identificador_do_turno: str
    ) -> list[RegistroDeMemoria]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            linhas = conexao.execute(
                """SELECT registro FROM memorias_pendentes_do_turno
                   WHERE perfil=? AND sessao=? AND turno=? ORDER BY identificador""",
                (identificador_do_perfil, identificador_da_sessao, identificador_do_turno),
            ).fetchall()
        return [RegistroDeMemoria.model_validate_json(registro) for registro, in linhas]

    def confirmar_memoria(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        identificador_da_memoria: str,
    ) -> None:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute(
                """DELETE FROM memorias_pendentes_do_turno
                   WHERE perfil=? AND sessao=? AND turno=? AND identificador=?""",
                (identificador_do_perfil, identificador_da_sessao,
                 identificador_do_turno, identificador_da_memoria),
            )

    def obter_resumo(self, perfil: str, sessao: str) -> tuple[str, int]:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("CREATE TABLE IF NOT EXISTS resumos_de_sessao (perfil TEXT NOT NULL, sessao TEXT NOT NULL, resumo TEXT NOT NULL, quantidade INTEGER NOT NULL, PRIMARY KEY (perfil, sessao))")
            linha = conexao.execute("SELECT resumo, quantidade FROM resumos_de_sessao WHERE perfil=? AND sessao=?", (perfil, sessao)).fetchone()
        return (linha[0], linha[1]) if linha else ("", 0)

    def registrar_resumo(self, perfil: str, sessao: str, resumo: str, quantidade: int) -> None:
        with closing(sqlite3.connect(self.caminho_do_banco)) as conexao, conexao:
            conexao.execute("CREATE TABLE IF NOT EXISTS resumos_de_sessao (perfil TEXT NOT NULL, sessao TEXT NOT NULL, resumo TEXT NOT NULL, quantidade INTEGER NOT NULL, PRIMARY KEY (perfil, sessao))")
            conexao.execute("INSERT INTO resumos_de_sessao VALUES (?, ?, ?, ?) ON CONFLICT(perfil, sessao) DO UPDATE SET resumo=excluded.resumo, quantidade=excluded.quantidade WHERE excluded.quantidade >= quantidade", (perfil, sessao, resumo, quantidade))
