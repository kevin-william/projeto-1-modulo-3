"""Testes automatizados da interface Streamlit com `AppTest` e montagem explícita."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from aplicacao_streamlit import (
    ContextoDaInterface,
    ModeloSimuladoParaInterface,
    montar_contexto_da_interface,
)
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.ferramentas import ClienteOpenFdaDrugLabel


CAMINHO_DA_APLICACAO = Path(__file__).resolve().parent.parent / "aplicacao_streamlit.py"


@pytest.mark.integracao_local
def test_montagem_streamlit_usa_http_quando_openfda_esta_em_modo_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    requisicoes: list[httpx.Request] = []

    def responder(requisicao: httpx.Request) -> httpx.Response:
        requisicoes.append(requisicao)
        return httpx.Response(200, json={
            "results": [{"id": "bula-http", "warnings": ["Advertência sintética."]}]
        })

    monkeypatch.setattr(
        "aplicacao_streamlit.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda fabrica, configuracao: ModeloSimuladoParaInterface(),
    )
    with httpx.Client(transport=httpx.MockTransport(responder)) as cliente_http:
        def criar_cliente(**opcoes):
            return ClienteOpenFdaDrugLabel(cliente_http=cliente_http, **opcoes)

        monkeypatch.setattr("aplicacao_streamlit.ClienteOpenFdaDrugLabel", criar_cliente)
        contexto = montar_contexto_da_interface(
            ConfiguracaoDoSistema(
                caminho_do_banco_de_dados_sqlite=tmp_path / "interface.sqlite3",
                modo_da_api_externa="real",
            ),
            "opencode_go",
        )
        resposta = contexto.orquestrador.conversar(
            identificador_do_perfil="perfil_sintetico_ana",
            identificador_da_sessao="sessao_http",
            identificador_do_turno="turno_http",
            consulta="Verifique na openFDA as advertências de sangramento da varfarina.",
        )

    assert len(requisicoes) == 1
    assert requisicoes[0].url.host == "api.fda.gov"
    inspecao = contexto.observador.consolidar_inspecao(resposta)
    assert any("id=bula-http" in referencia for referencia in inspecao.referencias_citadas)


def criar_fabrica_simulada_para_teste(caminho_do_banco: Path):
    """Cria fábrica explícita e offline para injeção nos testes de interface."""

    def montar(modo_selecionado: str) -> ContextoDaInterface:
        configuracao = ConfiguracaoDoSistema(
            modo_de_execucao_do_modelo="simulado",
            caminho_do_banco_de_dados_sqlite=caminho_do_banco,
            modo_do_indice_vetorial="amostra",
            modo_da_api_externa="simulado",
            modo_de_verificacao_factual="simulado",
        )
        contexto = montar_contexto_da_interface(configuracao, "simulado")
        contexto.modo_ativo = modo_selecionado
        return contexto

    return montar


def extrair_textos_da_aplicacao(aplicacao: AppTest) -> str:
    """Agrupa textos visíveis renderizados em markdown, alertas, legendas e expanders."""
    partes: list[str] = []
    for colecao in (
        aplicacao.markdown,
        aplicacao.caption,
        aplicacao.success,
        aplicacao.warning,
        aplicacao.info,
        aplicacao.error,
        aplicacao.code,
    ):
        for elemento in colecao:
            partes.append(str(elemento.value))
    for bloco in aplicacao.chat_message:
        for colecao in (bloco.markdown, bloco.caption, bloco.success, bloco.warning, bloco.info):
            for elemento in colecao:
                partes.append(str(elemento.value))
    for expansor in aplicacao.expander:
        for colecao in (expansor.markdown, expansor.code):
            for elemento in colecao:
                partes.append(str(elemento.value))
    return "\n".join(partes)


@pytest.mark.integracao_local
def test_interface_streamlit_executa_conversa_multiturno_com_inspecao_e_selo(
    tmp_path: Path,
) -> None:
    """Cenário positivo: conversa multi-turno exibe resposta, ferramentas, memória e selo."""
    caminho_banco = tmp_path / "streamlit_positivo.sqlite3"
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(caminho_banco)
    )
    aplicacao.run()
    assert not aplicacao.exception

    aplicacao.chat_input[0].set_value(
        "Tenho alergia a dipirona. O que diz a bula sobre interação de etoricoxibe?"
    ).run()
    assert not aplicacao.exception

    aplicacao.chat_input[0].set_value(
        "Consulte na tabela do banco a interação entre varfarina e ibuprofeno."
    ).run()
    assert not aplicacao.exception

    assert len(aplicacao.chat_message) == 4
    textos_visiveis = extrair_textos_da_aplicacao(aplicacao)
    assert "Verificada e aprovada" in textos_visiveis
    assert "buscar_trechos_de_bulas" in textos_visiveis
    assert "consultar_dados_estruturados_de_medicamentos" in textos_visiveis
    assert "Amostra portátil de bulas (FAISS)" in textos_visiveis
    assert "Catálogo estruturado (SQLite)" in textos_visiveis

    textos_barra_lateral = "\n".join(
        str(item.value) for item in aplicacao.sidebar.markdown
    )
    assert "alergia declarada: dipirona" in textos_barra_lateral.lower()
    assert "buscar_trechos_de_bulas" in textos_barra_lateral


@pytest.mark.integracao_local
def test_interface_streamlit_isola_perfil_modo_nova_conversa_e_exibe_limitacao(
    tmp_path: Path,
) -> None:
    """Cenário negativo/fronteira: troca de perfil, modo, nova conversa e bloqueio da T09."""
    caminho_banco = tmp_path / "streamlit_fronteira.sqlite3"
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(caminho_banco)
    )
    aplicacao.run()
    assert not aplicacao.exception

    aplicacao.sidebar.text_input[0].set_value("sessao_compartilhada").run()
    aplicacao.chat_input[0].set_value(
        "Tenho alergia a paracetamol. Consulte a bula sobre interação de etoricoxibe."
    ).run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2
    assert aplicacao.session_state["inspecoes_da_visualizacao"]

    # Alterna perfil mantendo exatamente o mesmo identificador de sessão
    aplicacao.sidebar.selectbox[0].select("perfil_sintetico_carlos").run()
    assert not aplicacao.exception
    assert aplicacao.session_state["identificador_da_sessao"] == "sessao_compartilhada"
    assert len(aplicacao.chat_message) == 0
    assert aplicacao.session_state["inspecoes_da_visualizacao"] == {}
    textos_barra_carlos = "\n".join(
        str(item.value) for item in aplicacao.sidebar.markdown
    )
    assert "paracetamol" not in textos_barra_carlos.lower()

    # Consulta sem evidência documental deve renderizar a limitação da T09
    aplicacao.chat_input[0].set_value(
        "Pergunta sobre medicamento inexistente sem evidencia documental."
    ).run()
    assert not aplicacao.exception
    textos_apos_limitacao = extrair_textos_da_aplicacao(aplicacao)
    assert "Limitação:" in textos_apos_limitacao
    assert "Bloqueada por verificação" in textos_apos_limitacao

    # O modo real começa com seu próprio histórico e suas próprias inspeções
    aplicacao.sidebar.selectbox[1].select("opencode_go").run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 0
    assert aplicacao.session_state["inspecoes_da_visualizacao"] == {}
    aplicacao.chat_input[0].set_value("Verifique na openFDA as advertências da varfarina.").run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2
    assert "Limitação:" not in extrair_textos_da_aplicacao(aplicacao)

    aplicacao.sidebar.selectbox[1].select("simulado").run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2
    assert "Bloqueada por verificação" in extrair_textos_da_aplicacao(aplicacao)

    aplicacao.sidebar.selectbox[1].select("opencode_go").run()
    aplicacao.sidebar.selectbox[0].select("perfil_sintetico_ana").run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 0
    textos_da_ana = "\n".join(str(item.value) for item in aplicacao.sidebar.markdown)
    assert "alergia declarada: paracetamol" in textos_da_ana.lower()

    # Botão "Nova conversa" atribui novo identificador de sessão e limpa visualização
    sessao_antes = aplicacao.session_state["identificador_da_sessao"]
    aplicacao.sidebar.button[0].click().run()
    assert not aplicacao.exception
    sessao_depois = aplicacao.session_state["identificador_da_sessao"]
    assert sessao_depois != sessao_antes
    assert len(aplicacao.chat_message) == 0
    assert aplicacao.session_state["inspecoes_da_visualizacao"] == {}
