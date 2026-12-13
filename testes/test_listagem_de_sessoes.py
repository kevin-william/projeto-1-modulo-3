"""Testes para listagem persistente de sessoes por perfil e modo (T05)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from fonte.configuracao.contratos_de_dominio import (
    MensagemDaConversa,
    PapelDaMensagem,
    ResumoDeSessao,
)
from fonte.configuracao.protocolos_de_dominio import RepositorioDeSessoes
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados
from testes.dubles.dubles_de_dominio import DubleDeRepositorioDeSessoes


def _turno(pergunta: str, resposta: str) -> list[MensagemDaConversa]:
    return [
        MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo=pergunta),
        MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo=resposta),
    ]


@pytest.mark.integracao_local
def test_repositorio_sqlite_cumpre_protocolo_e_retorna_vazio_sem_sessoes(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "vazio.sqlite3")
    repo = RepositorioDeSessoesSqlite(banco)
    assert isinstance(repo, RepositorioDeSessoes)
    assert isinstance(DubleDeRepositorioDeSessoes(), RepositorioDeSessoes)
    assert repo.listar_sessoes("perfil_sintetico_ana", "simulado") == []


@pytest.mark.integracao_local
def test_listagem_isola_perfil_modo_e_preserva_sessoes_legadas_sem_modo(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "isolamento.sqlite3")
    repo = RepositorioDeSessoesSqlite(banco)

    # Sessoes validas em modos e perfis distintos
    repo.registrar_turno(
        "perfil_sintetico_ana", "streamlit:simulado:sessao_a", "t1", _turno("P1", "R1")
    )
    repo.registrar_turno(
        "perfil_sintetico_ana", "streamlit:opencode_go:sessao_real", "t1", _turno("P2", "R2")
    )
    repo.registrar_turno(
        "perfil_sintetico_carlos", "streamlit:simulado:sessao_carlos", "t1", _turno("P3", "R3")
    )
    # Sessao legada sem prefixo streamlit:<modo>: (modo nao identificavel)
    repo.registrar_turno(
        "perfil_sintetico_ana", "sessao_legada_antiga", "t1", _turno("PL", "RL")
    )

    sessoes_ana_simulado = repo.listar_sessoes("perfil_sintetico_ana", "simulado")
    assert [s.identificador_da_sessao for s in sessoes_ana_simulado] == ["sessao_a"]
    assert sessoes_ana_simulado[0].identificador_completo == "streamlit:simulado:sessao_a"
    assert sessoes_ana_simulado[0].quantidade_de_turnos == 1
    assert sessoes_ana_simulado[0].quantidade_de_mensagens == 2
    assert sessoes_ana_simulado[0].ultima_atividade_em

    sessoes_ana_real = repo.listar_sessoes("perfil_sintetico_ana", "opencode_go")
    assert [s.identificador_da_sessao for s in sessoes_ana_real] == ["sessao_real"]

    sessoes_carlos = repo.listar_sessoes("perfil_sintetico_carlos", "simulado")
    assert [s.identificador_da_sessao for s in sessoes_carlos] == ["sessao_carlos"]

    # Dados legados continuam intactos e acessiveis via listar_mensagens direto
    legado = repo.listar_mensagens("perfil_sintetico_ana", "sessao_legada_antiga")
    assert [m.conteudo for m in legado] == ["PL", "RL"]


@pytest.mark.integracao_local
def test_listagem_ordena_por_atividade_mais_recente_incluindo_desempate(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "ordem.sqlite3")
    repo = RepositorioDeSessoesSqlite(banco)

    repo.registrar_turno(
        "perfil_sintetico_ana", "streamlit:simulado:primeira", "t1", _turno("P1", "R1")
    )
    repo.registrar_turno(
        "perfil_sintetico_ana", "streamlit:simulado:segunda", "t1", _turno("P2", "R2")
    )
    # Atualiza 'primeira' com segundo turno -> deve passar para o topo
    repo.registrar_turno(
        "perfil_sintetico_ana", "streamlit:simulado:primeira", "t2", _turno("P3", "R3")
    )

    sessoes = repo.listar_sessoes("perfil_sintetico_ana", "simulado")
    assert [s.identificador_da_sessao for s in sessoes] == ["primeira", "segunda"]
    assert sessoes[0].quantidade_de_turnos == 2
    assert sessoes[0].quantidade_de_mensagens == 4

    # Verifica tambem ordenacao por timestamp explicito distinto no SQLite
    with sqlite3.connect(banco) as conexao:
        conexao.execute(
            "UPDATE historico_de_conversas SET criado_em = '2026-01-01 10:00:00' "
            "WHERE identificador_da_sessao = 'streamlit:simulado:primeira'"
        )
        conexao.execute(
            "UPDATE historico_de_conversas SET criado_em = '2026-12-13 18:00:00' "
            "WHERE identificador_da_sessao = 'streamlit:simulado:segunda'"
        )
    sessoes_por_data = repo.listar_sessoes("perfil_sintetico_ana", "simulado")
    assert [s.identificador_da_sessao for s in sessoes_por_data] == ["segunda", "primeira"]


@pytest.mark.integracao_local
def test_listagem_trata_caracteres_especiais_e_nao_expoe_conteudo_sensivel(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "especiais.sqlite3")
    repo = RepositorioDeSessoesSqlite(banco)

    identificadores_especiais = [
        "sessao%100_teste",
        "caso:com:dois:pontos",
        "clínica 'saúde' — revisão #1",
    ]
    for indice, identificador in enumerate(identificadores_especiais, start=1):
        repo.registrar_turno(
            "perfil_sintetico_ana",
            f"streamlit:simulado:{identificador}",
            f"t{indice}",
            _turno("Tenho alergia grave e CPF 123.456.789-00", "Resposta protegida"),
        )

    sessoes = repo.listar_sessoes("perfil_sintetico_ana", "simulado")
    assert len(sessoes) == 3
    assert [s.identificador_da_sessao for s in sessoes] == list(reversed(identificadores_especiais))
    for resumo in sessoes:
        assert isinstance(resumo, ResumoDeSessao)
        serializado = resumo.model_dump_json()
        assert "123.456.789-00" not in serializado
        assert "alergia" not in serializado.lower()


@pytest.mark.unitario
def test_duble_de_repositorio_implementa_listagem_por_perfil_e_modo() -> None:
    duble = DubleDeRepositorioDeSessoes()
    duble.registrar_turno("ana", "streamlit:simulado:s1", "t1", _turno("P1", "R1"))
    duble.registrar_turno("ana", "streamlit:simulado:s2", "t1", _turno("P2", "R2"))
    duble.registrar_turno("ana", "streamlit:opencode_go:s3", "t1", _turno("P3", "R3"))
    duble.registrar_turno("ana", "legada_sem_prefixo", "t1", _turno("PL", "RL"))

    sessoes = duble.listar_sessoes("ana", "simulado")
    assert [s.identificador_da_sessao for s in sessoes] == ["s2", "s1"]
