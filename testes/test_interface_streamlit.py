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
from fonte.adaptadores import ErroDoProvedorDeModelo
from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.ferramentas import ClienteOpenFdaDrugLabel


CAMINHO_DA_APLICACAO = Path(__file__).resolve().parent.parent / "aplicacao_streamlit.py"


@pytest.mark.parametrize("modo", ["simulado", "opencode_go"])
def test_interface_obtem_modo_da_configuracao_sem_seletor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, modo: str,
) -> None:
    monkeypatch.setenv("MODO_DE_EXECUCAO_DO_MODELO", modo)
    modos_recebidos: list[str] = []
    fabrica = criar_fabrica_simulada_para_teste(tmp_path / "modo.sqlite3")

    def registrar_modo(modo_configurado: str) -> ContextoDaInterface:
        modos_recebidos.append(modo_configurado)
        return fabrica(modo_configurado)

    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = registrar_modo
    aplicacao.run()
    assert not aplicacao.exception
    assert modos_recebidos == [modo]
    assert len(aplicacao.sidebar.selectbox) == 1
    assert f"Modo ativo: **{modo}**" in extrair_textos_da_aplicacao(aplicacao)


def exibir_diagnostico_de_conflito_para_teste() -> None:
    from aplicacao_streamlit import ObservadorDeTurnoDaInterface, renderizar_inspecao_do_turno
    from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, OrigemDaEvidencia
    from fonte.verificacao.verificador_factual import InferenciaDeterministica, VerificadorFactualPorInferencia

    afirmacao = "O documento confirma o item."
    evidencias = [
        EvidenciaDocumental(
            identificador="trecho-1", referencia="Documento A",
            trecho_ou_dado=afirmacao, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
        ),
        EvidenciaDocumental(
            identificador="trecho-2", referencia="Documento B",
            trecho_ou_dado="O documento não confirma o item. credencial-ficticia.",
            origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
        ),
    ]
    verificador = VerificadorFactualPorInferencia(InferenciaDeterministica())
    observador = ObservadorDeTurnoDaInterface(segredos_a_ocultar=("credencial-ficticia",))
    observador.registrar_verificacao_factual(verificador.verificar(afirmacao, evidencias))
    resposta = "Limitação: resposta não confirmada."
    renderizar_inspecao_do_turno(resposta, observador.consolidar_inspecao(resposta))


@pytest.mark.integracao_local
def test_interface_exibe_os_dois_lados_do_conflito_no_diagnostico() -> None:
    aplicacao = AppTest.from_function(exibir_diagnostico_de_conflito_para_teste).run()

    assert not aplicacao.exception
    painel = aplicacao.expander[0]
    textos = "\n".join(str(item.value) for item in painel.text)
    assert "O documento confirma o item." in textos
    assert "sustentacao · 100.00% · Documento A (trecho-1)" in textos
    assert "contradicao · 100.00% · Documento B (trecho-2)" in textos
    assert any("contradicao · confiança 100.00%" in item.value for item in painel.markdown)
    assert painel.code[0].value == "O documento confirma o item."
    assert "O documento não confirma o item." in painel.code[1].value
    assert "[SEGREDO_OCULTADO]" in painel.code[1].value
    assert "credencial-ficticia" not in painel.code[1].value


def test_inspecao_oculta_argumentos_de_perfil_e_caminhos_locais() -> None:
    from langchain_core.messages import AIMessage, ToolMessage
    from aplicacao_streamlit import ObservadorDeTurnoDaInterface
    from fonte.configuracao.contratos_de_dominio import EstadoDaConsulta, EvidenciaDocumental, OrigemDaEvidencia, ResultadoDeConsultaDeFonte

    observador = ObservadorDeTurnoDaInterface()
    evidencia = EvidenciaDocumental(identificador="sintetico", referencia=r"C:\privado\indice\arquivo.txt | medicamento=teste",
                                    trecho_ou_dado="trecho sintético", origem=OrigemDaEvidencia.AMOSTRA_PORTATIL)
    resultado = ResultadoDeConsultaDeFonte(estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL, evidencias=[evidencia])
    observador.registrar_mensagens([
        AIMessage(content="", tool_calls=[{"id": "1", "name": "buscar_trechos_de_bulas", "args": {"consulta": "alergia-perfil-sintetico"}}]),
        ToolMessage(content=resultado.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="1"),
    ])
    inspecao = observador.consolidar_inspecao("Limitação: teste")
    texto = str(inspecao)
    assert "alergia-perfil-sintetico" not in texto
    assert "C:\\\\privado" not in texto
    assert "CAMINHO_OCULTADO" in texto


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
                modo_de_execucao_do_modelo="opencode_go",
            ),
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
        contexto = montar_contexto_da_interface(configuracao)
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
    primeira_inspecao = aplicacao.session_state["inspecoes_da_visualizacao"][1]
    assert primeira_inspecao.aprovado
    assert [chamada.nome for chamada in primeira_inspecao.chamadas_de_ferramentas] == [
        "buscar_trechos_de_bulas"
    ]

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
def test_interface_exibe_falha_do_provedor_e_permite_nova_tentativa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversar = OrquestradorDeConversa.conversar
    consulta = "Consulte a bula de etoricoxibe."
    entregas = iter((False, True, False))

    def conversar_com_falha_temporaria(self, **argumentos):
        if next(entregas):
            raise ErroDoProvedorDeModelo("OpenCode Go: HTTP 400. detalhe-privado")
        return conversar(self, **argumentos)

    monkeypatch.setattr(OrquestradorDeConversa, "conversar", conversar_com_falha_temporaria)
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(tmp_path / "falha_provedor.sqlite3")
    )
    aplicacao.run()
    aplicacao.chat_input[0].set_value(consulta).run()
    assert len(aplicacao.chat_message) == 2

    aplicacao.chat_input[0].set_value(consulta).run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2
    assert "Tente enviar a pergunta novamente." in aplicacao.error[0].value
    assert "detalhe-privado" not in extrair_textos_da_aplicacao(aplicacao)

    aplicacao.chat_input[0].set_value(consulta).run()
    assert not aplicacao.exception
    assert not aplicacao.error
    assert len(aplicacao.chat_message) == 4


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

    aplicacao.sidebar.selectbox[0].select("perfil_sintetico_ana").run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2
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


@pytest.mark.integracao_local
def test_interface_apresenta_progresso_em_execucao_lenta_e_isola_turnos_e_perfis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from fonte.observabilidade import EstadoDeProgresso, EtapaDeProgresso, EventoDeProgresso

    conversar_original = OrquestradorDeConversa.conversar

    def conversar_lento_com_evento_estranho(self, **argumentos):
        observador = argumentos.get("observador_de_progresso")
        if observador is not None:
            # Evento de outro perfil/turno deve ser descartado pelo filtro da interface
            observador(
                EventoDeProgresso(
                    identificador_do_perfil="outro_perfil",
                    identificador_da_sessao="outra_sessao",
                    identificador_do_turno="outro_turno",
                    etapa=EtapaDeProgresso.CONSULTA_FONTE,
                    estado=EstadoDeProgresso.INICIO,
                    componente="ferramenta_vazamento_proibido",
                )
            )
        time.sleep(0.08)
        return conversar_original(self, **argumentos)

    monkeypatch.setattr(OrquestradorDeConversa, "conversar", conversar_lento_com_evento_estranho)
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(tmp_path / "progresso_lento.sqlite3")
    )
    aplicacao.run()
    aplicacao.chat_input[0].set_value(
        "O que diz a bula sobre interação de etoricoxibe?"
    ).run()

    assert not aplicacao.exception
    assert len(aplicacao.status) == 1
    indicador = aplicacao.status[0]
    assert indicador.state == "complete"
    assert indicador.label == "Consulta concluída."
    textos_do_status = "\n".join(str(item.value) for item in indicador.markdown)
    assert "Preparando contexto da conversa..." in textos_do_status
    assert "Consultando busca em bulas (FAISS)..." in textos_do_status
    assert "Verificando evidências e coerência lógica..." in textos_do_status
    assert "Turno salvo no histórico." in textos_do_status
    assert "%" not in textos_do_status
    assert "ferramenta_vazamento_proibido" not in textos_do_status
    assert aplicacao.session_state["progresso_da_visualizacao"]

    # Troca de perfil deve isolar o estado de progresso
    aplicacao.sidebar.selectbox[0].select("perfil_sintetico_carlos").run()
    assert not aplicacao.exception
    assert aplicacao.session_state["progresso_da_visualizacao"] == []


@pytest.mark.integracao_local
def test_interface_encerra_indicador_de_progresso_em_erro_sem_expor_segredos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def conversar_com_erro_interno(self, **argumentos):
        raise RuntimeError("falha interna com token=sk_segredo_nao_exibir")

    monkeypatch.setattr(OrquestradorDeConversa, "conversar", conversar_com_erro_interno)
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(tmp_path / "progresso_erro.sqlite3")
    )
    aplicacao.run()
    aplicacao.chat_input[0].set_value("Consulte a bula de etoricoxibe.").run()

    assert not aplicacao.exception
    assert len(aplicacao.status) == 1
    assert aplicacao.status[0].state == "error"
    assert len(aplicacao.error) == 1
    assert "tente enviar a pergunta novamente" in aplicacao.error[0].value.lower()
    assert "sk_segredo_nao_exibir" not in extrair_textos_da_aplicacao(aplicacao)
    assert len(aplicacao.chat_message) == 0


@pytest.mark.integracao_local
def test_interface_lista_e_retoma_sessoes_apos_reinicio_e_troca_de_perfil(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "retomada_sessoes.sqlite3"
    fabrica = criar_fabrica_simulada_para_teste(caminho_banco)

    # Primeira instancia: grava duas sessoes para Ana e uma para Carlos
    app_inicial = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    app_inicial.session_state["fabrica_de_contexto_da_interface"] = fabrica
    app_inicial.run()
    assert len(app_inicial.sidebar.radio) == 0

    app_inicial.sidebar.text_input[0].set_value("sessao_alpha").run()
    app_inicial.chat_input[0].set_value(
        "O que diz a bula sobre interação de etoricoxibe?"
    ).run()
    assert not app_inicial.exception
    assert len(app_inicial.sidebar.radio) == 1
    assert len(app_inicial.sidebar.radio[0].options) == 1
    assert app_inicial.sidebar.radio[0].options[0].startswith("sessao_alpha (1 turno)")
    assert "etoricoxibe" not in app_inicial.sidebar.radio[0].options[0].lower()

    app_inicial.sidebar.button[0].click().run()
    sessao_nova_vazia = app_inicial.session_state["identificador_da_sessao"]
    # Nova conversa sem turno persistido nao aparece na lista de sessoes salvas
    assert all(
        not rotulo.startswith(sessao_nova_vazia)
        for rotulo in app_inicial.sidebar.radio[0].options
    )

    app_inicial.sidebar.text_input[0].set_value("sessao_beta").run()
    app_inicial.chat_input[0].set_value(
        "Consulte na tabela do banco a interação entre varfarina e ibuprofeno."
    ).run()
    assert not app_inicial.exception
    assert [r.split(" (")[0] for r in app_inicial.sidebar.radio[0].options] == [
        "sessao_beta",
        "sessao_alpha",
    ]

    # Troca para Carlos: nao deve ver sessoes da Ana
    app_inicial.sidebar.selectbox[0].select("perfil_sintetico_carlos").run()
    assert not app_inicial.exception
    assert len(app_inicial.sidebar.radio) == 0

    # Simula reinicio completo do Streamlit (nova instancia AppTest no mesmo SQLite)
    app_reiniciada = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    app_reiniciada.session_state["fabrica_de_contexto_da_interface"] = fabrica
    app_reiniciada.run()
    assert not app_reiniciada.exception
    assert len(app_reiniciada.sidebar.radio) == 1
    assert [r.split(" (")[0] for r in app_reiniciada.sidebar.radio[0].options] == [
        "sessao_beta",
        "sessao_alpha",
    ]

    # Seleciona sessao_alpha e verifica recuperacao do historico persistido
    app_reiniciada.sidebar.radio[0].set_value("sessao_alpha").run()
    assert not app_reiniciada.exception
    assert app_reiniciada.session_state["identificador_da_sessao"] == "sessao_alpha"
    assert len(app_reiniciada.chat_message) == 2
    assert "etoricoxibe" in extrair_textos_da_aplicacao(app_reiniciada).lower()

    # Alterna para sessao_beta
    app_reiniciada.sidebar.radio[0].set_value("sessao_beta").run()
    assert not app_reiniciada.exception
    assert app_reiniciada.session_state["identificador_da_sessao"] == "sessao_beta"
    assert len(app_reiniciada.chat_message) == 2
    assert "varfarina" in extrair_textos_da_aplicacao(app_reiniciada).lower()


@pytest.mark.integracao_local
def test_interface_trata_falha_ao_listar_sessoes_sem_interromper_tela(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite

    def listar_com_falha(self, perfil: str, modo: str):
        raise RuntimeError("falha simulada de leitura sqlite segredo_interno")

    monkeypatch.setattr(RepositorioDeSessoesSqlite, "listar_sessoes", listar_com_falha)
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(tmp_path / "falha_listagem.sqlite3")
    )
    aplicacao.run()
    assert not aplicacao.exception
    assert any(
        "Não foi possível carregar a lista de sessões salvas" in str(aviso.value)
        for aviso in aplicacao.sidebar.warning
    )
    assert "segredo_interno" not in extrair_textos_da_aplicacao(aplicacao)
