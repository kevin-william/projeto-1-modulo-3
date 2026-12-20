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


@pytest.mark.integracao_local
def test_chave_da_thread_real_e_bloqueio_de_aprovacao_de_proposta_de_amostra(tmp_path: Path) -> None:
    import hashlib
    import json
    from types import SimpleNamespace
    from fonte.agente.coordenacao_documental import ParecerDocumental
    from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
    from fonte.configuracao.contratos_de_dominio import (
        DecisaoDeRevisao,
        EvidenciaDocumental,
        OrigemDaEvidencia,
        RevisaoPendente,
    )
    from testes.dubles.dubles_de_dominio import (
        DubleDeGerenciadorDeJanelaDeContexto,
        DubleDeRepositorioDeMemoriaDeLongoPrazo,
        DubleDeRepositorioDeSessoes,
        DubleDeValidadorDeCoerencia,
        DubleDeVerificadorFactual,
    )

    class _CoordenacaoComAmostra:
        def get_state(self, _config):
            parecer = ParecerDocumental(
                resposta="Proposta antiga.",
                aprovado=True,
                origem="teste",
                evidencias=[
                    EvidenciaDocumental(
                        identificador="ev-amostra",
                        referencia="FAISS (amostra portatil)",
                        trecho_ou_dado="Trecho da amostra.",
                        origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
                    )
                ],
            )
            return SimpleNamespace(values={"parecer": parecer}, interrupts=())

    orq = OrquestradorDeConversa(
        repositorio_de_sessoes=DubleDeRepositorioDeSessoes(),
        repositorio_de_memoria=DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        gerenciador_de_janela=DubleDeGerenciadorDeJanelaDeContexto(),
        agente=object(),
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
        modo_de_execucao="real",
    )
    orq.coordenacao = _CoordenacaoComAmostra()
    orq.revisao_habilitada = True
    orq.revisao_pendente = lambda _p, _s: RevisaoPendente(
        identificador="rev-1",
        turno="t1",
        proposta="Proposta antiga.",
        motivo="Revisao pendente.",
        referencias=["FAISS (amostra portatil)"],
    )

    esperado = hashlib.sha256(
        json.dumps(["perfil_ana", "streamlit:opencode_go:s1", "real"], ensure_ascii=False).encode()
    ).hexdigest()
    assert orq._chave_da_thread("perfil_ana", "streamlit:opencode_go:s1") == esperado

    with pytest.raises(ValueError, match="amostra portatil"):
        orq.revisar_turno(
            "perfil_ana",
            "streamlit:opencode_go:s1",
            "rev-1",
            DecisaoDeRevisao(acao="aprovar", revisor="revisor-1", justificativa="Teste."),
        )


@pytest.mark.integracao_local
def test_montar_contexto_aceita_cliente_http_opencode_go_injetado(tmp_path: Path) -> None:
    import httpx
    from pydantic import SecretStr
    from aplicacao_streamlit import montar_contexto_da_interface
    from fonte.adaptadores.adaptador_opencode_go import AdaptadorChatOpenCodeGo
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from testes.suporte_real import resposta_anthropic_texto

    requisicoes: list[httpx.Request] = []

    def responder(req: httpx.Request) -> httpx.Response:
        requisicoes.append(req)
        return resposta_anthropic_texto("ok")

    with httpx.Client(transport=httpx.MockTransport(responder)) as http_llm:
        from testes.suporte_real import criar_indice_faiss_integral_temporario

        dir_indice = tmp_path / "idx_integral"
        criar_indice_faiss_integral_temporario(dir_indice)
        cfg = ConfiguracaoDoSistema(
            caminho_do_banco_de_dados_sqlite=tmp_path / "opencode_real.sqlite3",
            chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
            caminho_do_indice_vetorial_integral=dir_indice,
        )
        ctx = montar_contexto_da_interface(
            cfg,
            persistencia_local_do_grafo=False,
            cliente_http_opencode_go=http_llm,
        )
        try:
            assert ctx.modo_ativo == "opencode_go"
            resposta = ctx.orquestrador.conversar_estruturado(
                "perfil_sintetico_ana",
                "streamlit:opencode_go:teste-injetado",
                "t1",
                "Responda apenas ok.",
            )
            assert resposta.texto
            assert len(requisicoes) >= 1
        finally:
            ctx.fechar()
