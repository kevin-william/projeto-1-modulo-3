"""Testes automatizados da interface Streamlit com `AppTest` e montagem explícita."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from testes.dubles.adaptador_de_teste import ModeloSimuladoParaInterface
from aplicacao_streamlit import (
    ContextoDaInterface,
    montar_contexto_da_interface,
)
from fonte.adaptadores import ErroDoProvedorDeModelo
from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.ferramentas import ClienteOpenFdaDrugLabel
from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite


CAMINHO_DA_APLICACAO = Path(__file__).resolve().parent.parent / "aplicacao_streamlit.py"


def test_interface_obtem_modo_unico_da_configuracao_sem_seletor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    caminho_banco = tmp_path / "modo.sqlite3"
    monkeypatch.delenv("MODO_DE_EXECUCAO_DO_MODELO", raising=False)
    monkeypatch.setenv("CAMINHO_DO_BANCO_SQLITE", str(caminho_banco))
    modos_recebidos: list[str] = []
    fabrica = criar_fabrica_simulada_para_teste(caminho_banco)

    def registrar_modo(modo_configurado: str) -> ContextoDaInterface:
        modos_recebidos.append(modo_configurado)
        return fabrica(modo_configurado)

    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = registrar_modo
    aplicacao.run()
    assert not aplicacao.exception
    assert modos_recebidos == ["opencode_go"]
    assert len(aplicacao.sidebar.selectbox) == 1
    assert "Modo ativo: **opencode_go**" in extrair_textos_da_aplicacao(aplicacao)


def exibir_diagnostico_de_conflito_para_teste() -> None:
    from aplicacao_streamlit import ObservadorDeTurnoDaInterface, renderizar_inspecao_do_turno
    from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, OrigemDaEvidencia
    from fonte.verificacao.verificador_factual import VerificadorFactualPorInferencia
    from testes.dubles.avaliacao_e_verificacao_de_teste import (
        InferenciaDeterministicaDeTeste as InferenciaDeterministica,
    )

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

    from testes.suporte_real import (
        criar_indice_faiss_integral_temporario,
        criar_verificador_nli_controlado,
    )

    dir_indice = tmp_path / "idx_http"
    criar_indice_faiss_integral_temporario(dir_indice)
    monkeypatch.setattr(
        "aplicacao_streamlit.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda fabrica, configuracao: ModeloSimuladoParaInterface(),
    )
    monkeypatch.setattr(
        "aplicacao_streamlit.construir_verificador_factual",
        lambda *_a, **_kw: criar_verificador_nli_controlado("entailment"),
    )
    with httpx.Client(transport=httpx.MockTransport(responder)) as cliente_http:
        def criar_cliente(**opcoes):
            return ClienteOpenFdaDrugLabel(cliente_http=cliente_http, **opcoes)

        monkeypatch.setattr("aplicacao_streamlit.ClienteOpenFdaDrugLabel", criar_cliente)
        contexto = montar_contexto_da_interface(
            ConfiguracaoDoSistema(
                caminho_do_banco_de_dados_sqlite=tmp_path / "interface.sqlite3",
                caminho_do_indice_vetorial_integral=dir_indice,
            ),
        )
        try:
            resposta = contexto.orquestrador.conversar(
                identificador_do_perfil="perfil_sintetico_ana",
                identificador_da_sessao="sessao_http",
                identificador_do_turno="turno_http",
                consulta="Verifique na openFDA as advertências de sangramento da varfarina.",
            )
        finally:
            contexto.fechar()

    assert len(requisicoes) == 1
    assert requisicoes[0].url.host == "api.fda.gov"
    inspecao = contexto.observador.consolidar_inspecao(resposta)
    assert any("id=bula-http" in referencia for referencia in inspecao.referencias_citadas)


def criar_configuracao_simulada_para_teste(caminho_do_banco: Path) -> ConfiguracaoDoSistema:
    """Cria configuração offline apontando para banco e FAISS integral temporários."""
    from pydantic import SecretStr
    from testes.suporte_real import criar_indice_faiss_integral_temporario

    dir_indice = caminho_do_banco.parent / "_idx_integral_teste"
    if not (dir_indice / "piloto_jev_manifesto.json").is_file():
        criar_indice_faiss_integral_temporario(
            dir_indice,
            [
                {
                    "span_id": "etori-1",
                    "id_bula": "bula-etori",
                    "nome_arquivo": "etoricoxibe.pdf",
                    "medicamento_normalizado": "etoricoxibe",
                    "texto": "Em estudos clinicos com etoricoxibe, foi observada maior incidencia de reacoes adversas nos pacientes mais idosos em comparacao com os mais jovens. Etoricoxibe com varfarina requer monitoramento.",
                },
                {
                    "span_id": "varf-1",
                    "id_bula": "bula-varf",
                    "nome_arquivo": "varfarina.pdf",
                    "medicamento_normalizado": "varfarina",
                    "texto": "O uso concomitante de varfarina e ibuprofeno aumenta o risco de sangramento grave.",
                },
                {
                    "span_id": "ibup-1",
                    "id_bula": "bula-ibup",
                    "nome_arquivo": "ibuprofeno.pdf",
                    "medicamento_normalizado": "ibuprofeno",
                    "texto": "Ibuprofeno deve ser evitado com anticoagulantes como varfarina.",
                },
                {
                    "span_id": "clop-1",
                    "id_bula": "bula-clop",
                    "nome_arquivo": "clopidogrel.pdf",
                    "medicamento_normalizado": "clopidogrel",
                    "texto": "Omeprazol pode reduzir a ativacao e eficacia do clopidogrel.",
                },
            ],
        )
    return ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_do_banco,
        caminho_do_indice_vetorial_integral=dir_indice,
        chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
    )


def criar_fabrica_simulada_para_teste(caminho_do_banco: Path):
    """Cria fábrica explícita e offline para injeção nos testes de interface."""
    import aplicacao_streamlit as app
    from fonte.verificacao.verificador_factual import VerificadorFactualPorInferencia
    from testes.dubles.avaliacao_e_verificacao_de_teste import InferenciaDeterministicaDeTeste
    from testes.suporte_real import resposta_openfda_bula

    def montar(modo_selecionado: str) -> ContextoDaInterface:
        configuracao = criar_configuracao_simulada_para_teste(caminho_do_banco)
        modelo_orig = app.FabricaDeModelos.criar_modelo_de_linguagem
        verif_orig = app.construir_verificador_factual
        app.FabricaDeModelos.criar_modelo_de_linguagem = lambda *_a, **_kw: ModeloSimuladoParaInterface()  # type: ignore[method-assign]
        app.construir_verificador_factual = lambda *_a, **_kw: VerificadorFactualPorInferencia(InferenciaDeterministicaDeTeste())
        try:
            http_openfda = httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: resposta_openfda_bula(
                        boxed_warning=["A varfarina apresenta advertencia de risco aumentado de sangramento."]
                    )
                )
            )
            contexto = montar_contexto_da_interface(
                configuracao, cliente_http_openfda=http_openfda
            )
            if contexto._pilha_de_recursos is not None:
                contexto._pilha_de_recursos.callback(http_openfda.close)
        finally:
            app.FabricaDeModelos.criar_modelo_de_linguagem = modelo_orig  # type: ignore[method-assign]
            app.construir_verificador_factual = verif_orig
        contexto.modo_ativo = modo_selecionado
        return contexto

    return montar


def criar_app_teste_com_banco(caminho_do_banco: Path) -> AppTest:
    """Instancia `AppTest` com configuração e fábrica apontando para o mesmo banco."""
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["configuracao_da_interface"] = criar_configuracao_simulada_para_teste(
        caminho_do_banco
    )
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(caminho_do_banco)
    )
    return aplicacao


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
@pytest.mark.parametrize("cenario", ["rotulos_isolados", "evidencia_do_par", "par_explicito", "perfil_com_um_medicamento"])
def test_interacoes_respeitam_escopo_e_inspecao_no_streamlit(tmp_path: Path, cenario: str) -> None:
    import json

    from langchain_core.messages import AIMessage, ToolMessage
    from aplicacao_streamlit import AgenteObservavel
    from fonte.configuracao.contratos_de_dominio import (
        EstadoDaConsulta, EvidenciaDocumental, OrigemDaEvidencia, ResultadoDeConsultaDeFonte,
    )
    from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados

    banco = inicializar_banco_de_dados(tmp_path / "interacao.sqlite3")
    nomes = ["hemifumarato de quetiapina", "oxalato de escitalopram"]
    if cenario == "perfil_com_um_medicamento":
        nomes.pop()
    with sqlite3.connect(banco) as conexao:
        conexao.executemany(
            "INSERT OR IGNORE INTO catalogo_de_medicamentos_para_perfis "
            "(nome_do_medicamento, origem_do_catalogo) VALUES (?, 'legado_sqlite')",
            [(nome,) for nome in nomes],
        )
    perfil = RepositorioDePerfisSqlite(banco).criar_perfil(
        "Perfil de teste", "", "", [(nome, "") for nome in nomes],
    )
    consulta_mista = "Quais são meus medicamentos cadastrados e há alguma interação entre eles?"
    consulta_explicita = "Tenho alergia a dipirona. O que diz a bula sobre interação de etoricoxibe com varfarina?"
    texto_sintetico = "O trecho sintético descreve etoricoxibe e varfarina."
    if cenario == "evidencia_do_par":
        texto_sintetico = "O trecho sintético descreve quetiapina e escitalopram."

    def mensagem(ferramenta, origem, referencia="", texto=""):
        evidencias = [EvidenciaDocumental(
            identificador=referencia, referencia=referencia, trecho_ou_dado=texto, origem=origem,
        )] if referencia else []
        resultado = ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS if evidencias else EstadoDaConsulta.AUSENCIA_DE_DADOS,
            origem=origem, evidencias=evidencias,
        )
        return ToolMessage(content=resultado.model_dump_json(), name=ferramenta, tool_call_id=referencia or ferramenta)

    class AgenteDoTeste:
        def invoke(self, entrada, config):
            assert cenario != "perfil_com_um_medicamento", "Um perfil sem par não exige consulta ao agente"
            ultima = entrada["messages"][-1].content
            mensagens = [
                mensagem("consultar_protocolo_clinico_interno", OrigemDaEvidencia.REGRA_INTERNA),
                mensagem("consultar_dados_estruturados_de_medicamentos", OrigemDaEvidencia.CATALOGO_SQLITE,
                         "SQLite | par incompleto", json.dumps({
                             "medicamento_origem": "etoricoxibe" if cenario == "par_explicito" else "quetiapina",
                             "medicamento_destino": "dipirona", "resumo_clinico": "Advertência de teste.",
                         })),
            ]
            if cenario == "par_explicito":
                assert ultima == consulta_explicita
                mensagens.append(mensagem(
                    "buscar_trechos_de_bulas", OrigemDaEvidencia.ACERVO_INTEGRAL,
                    "FAISS | medicamento=etoricoxibe", texto_sintetico,
                ))
            else:
                assert ultima == "O que diz a bula sobre interação de hemifumarato de quetiapina com oxalato de escitalopram?"
                assert any(all(nome in m.content for nome in nomes) for m in entrada["messages"])
                mensagens.extend([
                    mensagem("buscar_trechos_de_bulas", OrigemDaEvidencia.ACERVO_INTEGRAL),
                    mensagem("consultar_bula_openfda", OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                             "openFDA | termo=quetiapine | generic_name=QUETIAPINE", "Advertência isolada de quetiapina."),
                    mensagem("consultar_bula_openfda", OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                             "openFDA | termo=escitalopram | generic_name=ESCITALOPRAM",
                             texto_sintetico if cenario == "evidencia_do_par" else "Advertência isolada de escitalopram."),
                ])
            return {"messages": [*mensagens, AIMessage(content=texto_sintetico)]}

    app = criar_app_teste_com_banco(banco)
    fabrica = criar_fabrica_simulada_para_teste(banco)

    def montar(modo):
        contexto = fabrica(modo)
        contexto.orquestrador.agente = AgenteObservavel(AgenteDoTeste(), contexto.observador)
        return contexto

    app.session_state["fabrica_de_contexto_da_interface"] = montar
    app.session_state["perfil_pendente_de_selecao"] = perfil
    app.run()
    app.chat_input[0].set_value(consulta_explicita if cenario == "par_explicito" else consulta_mista).run()
    assert not app.exception
    inspecao = app.session_state["inspecoes_da_visualizacao"][1]
    resposta = " ".join(item.value for item in app.chat_message[-1].markdown)
    legenda = next(item.value for item in app.caption if item.value.startswith("Origem das evidências avaliadas"))

    if cenario == "perfil_com_um_medicamento":
        assert "faltam dois medicamentos distintos" in resposta
        assert not inspecao.chamadas_de_ferramentas
    elif cenario == "rotulos_isolados":
        assert "não forneceram evidência específica" in resposta
        assert not inspecao.origens_das_evidencias
        assert "Nenhuma evidência documental selecionada" in legenda
        assert any(chamada.referencias for chamada in inspecao.chamadas_de_ferramentas)
    else:
        assert inspecao.aprovado
        assert texto_sintetico in resposta
        origem = OrigemDaEvidencia.ACERVO_INTEGRAL if cenario == "par_explicito" else OrigemDaEvidencia.API_EXTERNA_OPENFDA
        assert inspecao.origens_das_evidencias == [origem.value]
        assert len(inspecao.referencias_citadas) == 1
    if cenario != "par_explicito":
        assert all(nome in resposta for nome in nomes)


@pytest.mark.integracao_local
def test_streamlit_busca_interacao_do_perfil_nas_secoes_do_par(tmp_path: Path, monkeypatch) -> None:
    from fonte.configuracao.contratos_de_dominio import (
        DiagnosticoDaConsulta, EstadoDaConsulta, OrigemDaEvidencia, ResultadoDeConsultaDeFonte,
    )
    from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados

    banco = inicializar_banco_de_dados(tmp_path / "interacao-fontes.sqlite3")
    nomes = ("hemifumarato de quetiapina", "oxalato de escitalopram")
    with sqlite3.connect(banco) as conexao:
        conexao.executemany(
            "INSERT OR IGNORE INTO catalogo_de_medicamentos_para_perfis "
            "(nome_do_medicamento, origem_do_catalogo) VALUES (?, 'legado_sqlite')",
            [(nome,) for nome in nomes],
        )
    perfil = RepositorioDePerfisSqlite(banco).criar_perfil(
        "Perfil de teste das fontes", "", "", [(nome, "") for nome in nomes],
    )
    afirmacao = "O documento menciona quetiapine e escitalopram."
    consultas_faiss, requisicoes = [], []

    def buscar(self, consulta, consulta_original, quantidade_de_resultados=4):
        consultas_faiss.append(consulta_original)
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
            codigo_de_diagnostico=DiagnosticoDaConsulta.SEM_TRECHO_DO_PAR,
        )

    def responder(requisicao):
        consulta = requisicao.url.params["search"]
        termo = "quetiapine" if "quetiapine" in consulta else "escitalopram"
        requisicoes.append(termo)
        return httpx.Response(200, json={"results": [{
            "id": "bula-" + termo,
            "openfda": {"generic_name": [termo]},
            "boxed_warning": ["Advertência individual."],
            "drug_interactions": [afirmacao],
        }]})

    monkeypatch.setattr("aplicacao_streamlit.BuscadorVetorialFaiss.buscar_trechos_com_escopo", buscar)
    with httpx.Client(transport=httpx.MockTransport(responder)) as http:
        monkeypatch.setattr(
            "aplicacao_streamlit.criar_cliente_openfda_real",
            lambda **_kw: ClienteOpenFdaDrugLabel(cliente_http=http),
        )
        app = criar_app_teste_com_banco(banco)
        app.session_state["perfil_pendente_de_selecao"] = perfil
        app.run()
        app.chat_input[0].set_value("Quais são meus medicamentos cadastrados e há alguma interação entre eles?").run()
        assert not app.exception

    assert consultas_faiss == [
        "O que diz a bula sobre interação de hemifumarato de quetiapina com oxalato de escitalopram?"
    ]
    assert sorted(requisicoes) == ["escitalopram", "quetiapine"]
    inspecao = app.session_state["inspecoes_da_visualizacao"][1]
    assert inspecao.aprovado
    assert len(inspecao.chamadas_de_ferramentas) == 4
    assert [c.diagnostico for c in inspecao.chamadas_de_ferramentas].count("sem_trecho_do_par") == 2
    assert len(inspecao.referencias_citadas) == 2
    assert all("secao=drug_interactions" in item for item in inspecao.referencias_citadas)
    assert inspecao.origens_das_evidencias == ["api_externa_openfda"]


def test_falha_de_inicializacao_nao_expoe_detalhes_internos(tmp_path: Path) -> None:
    aplicacao = criar_app_teste_com_banco(tmp_path / "inicializacao.sqlite3")

    def fabrica_com_falha(_modo: str) -> ContextoDaInterface:
        raise RuntimeError("credencial-ficticia-nao-exibir")

    aplicacao.session_state["fabrica_de_contexto_da_interface"] = fabrica_com_falha
    aplicacao.run()
    textos = extrair_textos_da_aplicacao(aplicacao)
    assert "Não foi possível iniciar a conversa" in textos
    assert "credencial-ficticia-nao-exibir" not in textos


@pytest.mark.integracao_local
def test_interface_streamlit_executa_conversa_multiturno_com_inspecao_e_selo(
    tmp_path: Path,
) -> None:
    """Cenário positivo: conversa multi-turno exibe resposta, ferramentas, memória e selo."""
    caminho_banco = tmp_path / "streamlit_positivo.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho_banco)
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
    assert "Verificação automática concluída" in textos_visiveis
    assert "não garante a segurança do uso" in textos_visiveis
    assert "buscar_trechos_de_bulas" in textos_visiveis
    assert "consultar_dados_estruturados_de_medicamentos" in textos_visiveis
    assert "Acervo integral de bulas (FAISS)" in textos_visiveis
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
    conversar = OrquestradorDeConversa.conversar_estruturado
    consulta = "Consulte a bula de etoricoxibe."
    entregas = iter((False, True, False))

    def conversar_com_falha_temporaria(self, **argumentos):
        if next(entregas):
            raise ErroDoProvedorDeModelo("OpenCode Go: HTTP 400. detalhe-privado")
        return conversar(self, **argumentos)

    monkeypatch.setattr(OrquestradorDeConversa, "conversar_estruturado", conversar_com_falha_temporaria)
    aplicacao = criar_app_teste_com_banco(tmp_path / "falha_provedor.sqlite3")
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
    aplicacao = criar_app_teste_com_banco(caminho_banco)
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

    conversar_original = OrquestradorDeConversa.conversar_estruturado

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

    monkeypatch.setattr(OrquestradorDeConversa, "conversar_estruturado", conversar_lento_com_evento_estranho)
    aplicacao = criar_app_teste_com_banco(tmp_path / "progresso_lento.sqlite3")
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
def test_interface_rejeita_proposta_em_checkpoint_humano(tmp_path, monkeypatch):
    from fonte.agente.orquestrador_de_conversa import _CONFLITO_DOCUMENTAL

    monkeypatch.setattr(
        OrquestradorDeConversa,
        "_verificar_resposta_detalhada",
        lambda *args, **kwargs: (_CONFLITO_DOCUMENTAL, False, "", []),
    )
    app = criar_app_teste_com_banco(tmp_path / "revisao_interface.sqlite3")
    app.run()
    app.chat_input[0].set_value("Consulte a bula de varfarina.").run()
    assert not app.exception
    assert len(app.chat_message) == 0
    assert app.status[0].label == "Aguardando revisão humana."
    next(campo for campo in app.text_input if campo.label == "Nome ou identificador do revisor").set_value("Revisor de teste")
    next(campo for campo in app.text_area if campo.label == "Justificativa").set_value("Conflito de fontes.")
    next(botao for botao in app.button if botao.label == "Rejeitar proposta").click().run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any("proposta foi rejeitada" in elemento.value for elemento in app.chat_message[-1].markdown)


@pytest.mark.integracao_local
def test_interface_permite_solicitar_revisao_de_consulta_normal(tmp_path):
    app = criar_app_teste_com_banco(tmp_path / "demonstracao_revisao.sqlite3")
    app.run()
    app.checkbox[0].set_value(True)
    app.chat_input[0].set_value("Consulte a bula de etoricoxibe.").run()
    assert not app.exception
    assert app.status[0].label == "Aguardando revisão humana."
    assert len(app.chat_message) == 0
    next(campo for campo in app.text_input if campo.label == "Nome ou identificador do revisor").set_value("Revisor de teste")
    next(campo for campo in app.text_area if campo.label == "Justificativa").set_value("Referências conferidas.")
    next(botao for botao in app.button if botao.label == "Aprovar publicação").click().run()
    assert not app.exception
    assert len(app.chat_message) == 2


@pytest.mark.integracao_local
def test_interface_encerra_indicador_de_progresso_em_erro_sem_expor_segredos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def conversar_com_erro_interno(self, **argumentos):
        raise RuntimeError("falha interna com token=sk_segredo_nao_exibir")

    monkeypatch.setattr(OrquestradorDeConversa, "conversar_estruturado", conversar_com_erro_interno)
    aplicacao = criar_app_teste_com_banco(tmp_path / "progresso_erro.sqlite3")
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

    # Primeira instancia: grava duas sessoes para Ana e uma para Carlos
    app_inicial = criar_app_teste_com_banco(caminho_banco)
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
    app_reiniciada = criar_app_teste_com_banco(caminho_banco)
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
    aplicacao = criar_app_teste_com_banco(tmp_path / "falha_listagem.sqlite3")
    aplicacao.run()
    assert not aplicacao.exception
    assert any(
        "Não foi possível carregar a lista de sessões salvas" in str(aviso.value)
        for aviso in aplicacao.sidebar.warning
    )
    assert "segredo_interno" not in extrair_textos_da_aplicacao(aplicacao)


@pytest.mark.integracao_local
def test_interface_cadastra_perfil_com_multiplos_medicamentos_remocao_e_reinicio(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "cadastro_multiplo.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho_banco)
    aplicacao.run()
    assert not aplicacao.exception

    # Rotulo do seletor nao deve expor dados clinicos
    seletor_inicial = aplicacao.sidebar.selectbox(key="perfil_selecionado")
    assert seletor_inicial.format_func("perfil_sintetico_ana") == "Ana Sintetica"
    assert "varfarina" not in seletor_inicial.format_func("perfil_sintetico_ana").lower()

    # Preenche dados e adiciona tres linhas; remove a linha do meio preservando as demais
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Helena Sintetica").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_alergias").set_value("sulfa").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_condicoes").set_value("arritmia").run()

    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    assert not aplicacao.exception
    assert aplicacao.session_state["cadastro_perfil_nome"] == "Helena Sintetica"
    assert aplicacao.session_state["cadastro_perfil_linhas_ids"] == [0, 1, 2]

    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").select("varfarina").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_0").set_value("5 mg noite").run()
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_1").select("ibuprofeno").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_1").set_value("400 mg").run()
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_2").select("losartana").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_2").set_value("50 mg manha").run()

    # Remove linha 1 e verifica preservacao dos demais campos e linhas
    aplicacao.sidebar.button(key="cadastro_perfil_remover_1").click().run()
    assert not aplicacao.exception
    assert aplicacao.session_state["cadastro_perfil_nome"] == "Helena Sintetica"
    assert aplicacao.session_state["cadastro_perfil_alergias"] == "sulfa"
    assert aplicacao.session_state["cadastro_perfil_condicoes"] == "arritmia"
    assert aplicacao.session_state["cadastro_perfil_linhas_ids"] == [0, 2]
    assert aplicacao.session_state["cadastro_perfil_med_0"] == "varfarina"
    assert aplicacao.session_state["cadastro_perfil_pos_0"] == "5 mg noite"
    assert aplicacao.session_state["cadastro_perfil_med_2"] == "losartana"
    assert aplicacao.session_state["cadastro_perfil_pos_2"] == "50 mg manha"

    # Salva perfil e verifica selecao imediata, limpeza do formulario e persistencia no SQLite
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    novo_id = aplicacao.session_state["perfil_selecionado"]
    assert novo_id not in ("perfil_sintetico_ana", "perfil_sintetico_carlos")
    assert aplicacao.session_state["cadastro_perfil_nome"] == ""
    assert aplicacao.session_state["cadastro_perfil_linhas_ids"] == []
    assert any(
        "Perfil sintético cadastrado e selecionado." in str(item.value)
        for item in aplicacao.sidebar.success
    )

    conexao = sqlite3.connect(caminho_banco)
    try:
        perfil_row = conexao.execute(
            """
            SELECT nome_sintetico, alergias_declaradas, condicoes_declaradas
            FROM perfis_de_pacientes
            WHERE identificador_do_perfil = ?;
            """,
            (novo_id,),
        ).fetchone()
        meds_rows = conexao.execute(
            """
            SELECT nome_padronizado_do_medicamento, posologia_informada
            FROM medicamentos_do_paciente
            WHERE identificador_do_perfil = ?
            ORDER BY nome_padronizado_do_medicamento;
            """,
            (novo_id,),
        ).fetchall()
    finally:
        conexao.close()

    assert perfil_row == ("Helena Sintetica", "sulfa", "arritmia")
    assert meds_rows == [
        ("losartana", "50 mg manha"),
        ("varfarina", "5 mg noite"),
    ]

    # Envia conversa no perfil novo e reinicia a aplicacao para verificar retomada e isolamento
    aplicacao.sidebar.text_input(key="identificador_da_sessao").set_value("sessao_helena").run()
    aplicacao.chat_input[0].set_value(
        "O que diz a bula sobre interação de etoricoxibe?"
    ).run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2

    # Troca para Ana e confirma isolamento de historico e inspecoes
    aplicacao.sidebar.selectbox(key="perfil_selecionado").select("perfil_sintetico_ana").run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 0
    assert aplicacao.session_state["inspecoes_da_visualizacao"] == {}

    # Reinicia AppTest com o mesmo banco e recupera o novo perfil e sua sessao
    app_reiniciada = criar_app_teste_com_banco(caminho_banco)
    app_reiniciada.run()
    assert not app_reiniciada.exception
    seletor_reiniciado = app_reiniciada.sidebar.selectbox(key="perfil_selecionado")
    assert "Helena Sintetica" in seletor_reiniciado.options
    seletor_reiniciado.select(novo_id).run()
    assert not app_reiniciada.exception
    assert app_reiniciada.session_state["perfil_selecionado"] == novo_id
    app_reiniciada.sidebar.radio[0].set_value("sessao_helena").run()
    assert not app_reiniciada.exception
    assert len(app_reiniciada.chat_message) == 2
    assert "etoricoxibe" in extrair_textos_da_aplicacao(app_reiniciada).lower()


@pytest.mark.integracao_local
def test_interface_cadastra_perfil_sem_medicamentos_e_nomes_repetidos_com_isolamento(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "cadastro_sem_med_e_homonimo.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho_banco)
    aplicacao.run()
    assert not aplicacao.exception

    # Adiciona uma linha vazia (deve ser descartada) e cadastra sem medicamentos
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Joao Sintetico").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    primeiro_id = aplicacao.session_state["perfil_selecionado"]

    conexao = sqlite3.connect(caminho_banco)
    try:
        meds = conexao.execute(
            "SELECT * FROM medicamentos_do_paciente WHERE identificador_do_perfil = ?;",
            (primeiro_id,),
        ).fetchall()
    finally:
        conexao.close()
    assert meds == []

    # Envia conversa para o primeiro Joao
    aplicacao.sidebar.text_input(key="identificador_da_sessao").set_value("sessao_comum").run()
    aplicacao.chat_input[0].set_value(
        "O que diz a bula sobre interação de etoricoxibe?"
    ).run()
    assert len(aplicacao.chat_message) == 2

    # Cadastra segundo perfil com o mesmo nome
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Joao Sintetico").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    segundo_id = aplicacao.session_state["perfil_selecionado"]

    assert segundo_id != primeiro_id
    assert len(aplicacao.chat_message) == 0
    assert aplicacao.session_state["inspecoes_da_visualizacao"] == {}

    # Alterna de volta para o primeiro Joao e confirma historico preservado
    aplicacao.sidebar.selectbox(key="perfil_selecionado").select(primeiro_id).run()
    assert not aplicacao.exception
    assert len(aplicacao.chat_message) == 2


@pytest.mark.integracao_local
def test_interface_valida_entradas_invalidas_e_preserva_selecao_em_falha_de_escrita(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    caminho_banco = tmp_path / "cadastro_validacoes.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho_banco)
    aplicacao.run()
    assert not aplicacao.exception
    perfil_inicial = aplicacao.session_state["perfil_selecionado"]
    total_inicial = len(RepositorioDePerfisSqlite(caminho_banco).listar_perfis())

    # 1. Nome em branco
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("   ").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    assert aplicacao.session_state["perfil_selecionado"] == perfil_inicial
    assert len(aplicacao.sidebar.error) == 1
    assert len(RepositorioDePerfisSqlite(caminho_banco).listar_perfis()) == total_inicial

    # 2. Posologia sem medicamento
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Perfil Teste").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_0").set_value("10 mg").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    assert aplicacao.session_state["perfil_selecionado"] == perfil_inicial
    assert aplicacao.session_state["cadastro_perfil_nome"] == "Perfil Teste"
    assert len(aplicacao.sidebar.error) == 1
    assert len(RepositorioDePerfisSqlite(caminho_banco).listar_perfis()) == total_inicial

    # 3. Medicamento duplicado
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").select("varfarina").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_1").select("varfarina").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    assert aplicacao.session_state["perfil_selecionado"] == perfil_inicial
    assert len(aplicacao.sidebar.error) == 1
    assert len(RepositorioDePerfisSqlite(caminho_banco).listar_perfis()) == total_inicial

    # 4. Falha controlada de escrita no banco
    aplicacao.sidebar.button(key="cadastro_perfil_remover_1").click().run()

    def falhar_gravacao(self, nome, alergias, condicoes, medicamentos):
        raise RuntimeError("erro_interno_sqlite_segredo_nao_exibir")

    monkeypatch.setattr(RepositorioDePerfisSqlite, "criar_perfil", falhar_gravacao)
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    assert aplicacao.session_state["perfil_selecionado"] == perfil_inicial
    assert aplicacao.session_state["cadastro_perfil_nome"] == "Perfil Teste"
    assert not aplicacao.sidebar.success
    assert any(
        "Não foi possível salvar o perfil no momento." in str(item.value)
        for item in aplicacao.sidebar.error
    )
    assert "erro_interno_sqlite_segredo_nao_exibir" not in extrair_textos_da_aplicacao(aplicacao)
    assert len(RepositorioDePerfisSqlite(caminho_banco).listar_perfis()) == total_inicial


@pytest.mark.integracao_local
def test_interface_trata_lista_vazia_id_obsoleto_e_erro_de_leitura(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. ID obsoleto em session_state deve selecionar o primeiro perfil disponivel
    caminho_obsoleto = tmp_path / "id_obsoleto.sqlite3"
    app_obsoleto = criar_app_teste_com_banco(caminho_obsoleto)
    app_obsoleto.session_state["perfil_selecionado"] = "id_inexistente_legado"
    app_obsoleto.run()
    assert not app_obsoleto.exception
    assert app_obsoleto.session_state["perfil_selecionado"] == "perfil_sintetico_ana"

    # 2. Lista vazia apos inicializacao permite cadastro sem executar fluxo dependente
    caminho_vazio = tmp_path / "lista_vazia.sqlite3"
    listar_original = RepositorioDePerfisSqlite.listar_perfis
    estado_simulacao = {"vazio": True}

    def listar_condicional(self):
        if estado_simulacao["vazio"]:
            return []
        return listar_original(self)

    monkeypatch.setattr(RepositorioDePerfisSqlite, "listar_perfis", listar_condicional)
    app_vazia = criar_app_teste_com_banco(caminho_vazio)
    app_vazia.run()
    assert not app_vazia.exception
    assert len(app_vazia.sidebar.selectbox) == 0
    assert len(app_vazia.chat_input) == 0
    assert any(
        "Nenhum perfil cadastrado" in str(item.value)
        for item in app_vazia.sidebar.info
    )

    # Cadastra perfil a partir do estado vazio
    estado_simulacao["vazio"] = False
    app_vazia.sidebar.text_input(key="cadastro_perfil_nome").set_value("Primeiro Perfil").run()
    app_vazia.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not app_vazia.exception
    assert len(app_vazia.sidebar.selectbox) == 1
    assert len(app_vazia.chat_input) == 1

    # 3. Erro de leitura bloqueia fluxo dependente sem expor detalhes internos
    def falhar_leitura(self):
        raise RuntimeError("detalhe_sensivel_leitura_banco")

    monkeypatch.setattr(RepositorioDePerfisSqlite, "listar_perfis", falhar_leitura)
    app_erro = criar_app_teste_com_banco(tmp_path / "erro_leitura.sqlite3")
    app_erro.run()
    assert not app_erro.exception
    assert len(app_erro.error) == 1
    assert "Não foi possível inicializar ou consultar o banco de dados de perfis." in app_erro.error[0].value
    assert "detalhe_sensivel_leitura_banco" not in extrair_textos_da_aplicacao(app_erro)
    assert len(app_erro.chat_input) == 0


def _criar_indice_fixture_para_interface(
    diretorio: Path,
    medicamentos: list[str],
    *,
    gerar_manifesto: bool = True,
) -> Path:
    import json

    import faiss
    import numpy as np

    from fonte.adaptadores.vetorizador_compativel import DIMENSAO_DO_VETOR
    from fonte.cache.manifesto_indice_faiss import gerar_e_salvar_manifesto_faiss
    from fonte.ferramentas.ferramenta_busca_vetorial import resolver_arquivos_do_indice

    diretorio.mkdir(parents=True, exist_ok=True)
    caminho_faiss, caminho_json = resolver_arquivos_do_indice(diretorio, "integral")

    indice = faiss.IndexFlatIP(DIMENSAO_DO_VETOR)
    vetores = np.zeros((len(medicamentos), DIMENSAO_DO_VETOR), dtype=np.float32)
    vetores[:, 0] = 1.0
    indice.add(vetores)
    faiss.write_index(indice, str(caminho_faiss))

    trechos = [
        {
            "posicao_faiss": posicao,
            "texto": f"Trecho sintetico da bula de {nome}.",
            "nome_arquivo": f"bula_{posicao}.txt",
            "medicamento_normalizado": nome,
        }
        for posicao, nome in enumerate(medicamentos)
    ]
    caminho_json.write_text(
        json.dumps({"chunks": trechos}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if gerar_manifesto:
        gerar_e_salvar_manifesto_faiss(
            diretorio,
            "integral",
            caminho_faiss=caminho_faiss,
            caminho_metadados=caminho_json,
            quantidade_de_vetores=len(medicamentos),
        )
    return diretorio


@pytest.mark.integracao_local
def test_interface_sincroniza_fixture_cadastra_medicamentos_novos_e_atualiza_catalogo(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "interface_catalogo_faiss.sqlite3"
    dir_indice_v1 = _criar_indice_fixture_para_interface(
        tmp_path / "indice_v1",
        ["ácido fólico", "noctal"],
    )

    def criar_app(dir_indice: Path) -> AppTest:
        app = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
        app.session_state["configuracao_da_interface"] = ConfiguracaoDoSistema(
            caminho_do_banco_de_dados_sqlite=caminho_banco,
            caminho_do_indice_vetorial_integral=dir_indice,
        )
        app.session_state["fabrica_de_contexto_da_interface"] = (
            criar_fabrica_simulada_para_teste(caminho_banco)
        )
        return app

    aplicacao = criar_app(dir_indice_v1)
    aplicacao.run()
    assert not aplicacao.exception
    assert not aplicacao.sidebar.warning

    # Seleciona dois medicamentos novos do indice com posologias distintas
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Marina Sintetica").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()

    opcoes_seletor = aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").options
    assert "ácido fólico" in opcoes_seletor
    assert "noctal" in opcoes_seletor
    assert "varfarina" in opcoes_seletor

    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").select("ácido fólico").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_0").set_value("5 mg pela manhã").run()
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_1").select("noctal").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_1").set_value("1 comprimido à noite").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception

    id_marina = aplicacao.session_state["perfil_selecionado"]
    assert id_marina not in ("perfil_sintetico_ana", "perfil_sintetico_carlos")

    # Conversa no novo perfil e troca para Ana para validar isolamento e preservacao
    aplicacao.sidebar.text_input(key="identificador_da_sessao").set_value("sessao_marina").run()
    aplicacao.chat_input[0].set_value("O que diz a bula sobre interação de etoricoxibe?").run()
    assert len(aplicacao.chat_message) == 2

    aplicacao.sidebar.selectbox(key="perfil_selecionado").select("perfil_sintetico_ana").run()
    assert len(aplicacao.chat_message) == 0

    # Verifica persistencia no SQLite (uma linha por medicamento, sem inventar linha em `medicamentos`)
    conexao = sqlite3.connect(caminho_banco)
    try:
        meds_marina = conexao.execute(
            """
            SELECT nome_padronizado_do_medicamento, posologia_informada
            FROM medicamentos_do_paciente
            WHERE identificador_do_perfil = ?
            ORDER BY nome_padronizado_do_medicamento;
            """,
            (id_marina,),
        ).fetchall()
        novos_em_medicamentos_clinicos = conexao.execute(
            "SELECT COUNT(*) FROM medicamentos WHERE nome_padronizado IN ('ácido fólico', 'noctal');"
        ).fetchone()[0]
    finally:
        conexao.close()

    assert meds_marina == [
        ("noctal", "1 comprimido à noite"),
        ("ácido fólico", "5 mg pela manhã"),
    ]
    assert novos_em_medicamentos_clinicos == 0

    # Atualiza indice sem rede (v2 com novo medicamento) e reabre AppTest
    dir_indice_v2 = _criar_indice_fixture_para_interface(
        tmp_path / "indice_v2",
        ["xultophy"],
    )
    app_reaberta = criar_app(dir_indice_v2)
    app_reaberta.run()
    assert not app_reaberta.exception
    app_reaberta.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    opcoes_v2 = app_reaberta.sidebar.selectbox(key="cadastro_perfil_med_0").options
    assert "xultophy" in opcoes_v2
    assert "noctal" in opcoes_v2  # preservado por estar vinculado a Marina
    assert "ácido fólico" in opcoes_v2  # preservado por estar vinculado a Marina

    # Seleciona Marina e retoma historico preservado
    app_reaberta.sidebar.selectbox(key="perfil_selecionado").select(id_marina).run()
    app_reaberta.sidebar.radio[0].set_value("sessao_marina").run()
    assert len(app_reaberta.chat_message) == 2


@pytest.mark.integracao_local
def test_interface_exibe_aviso_em_erro_de_sincronizacao_e_permite_selecao_legada(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "interface_erro_sync.sqlite3"
    dir_sem_manifesto = _criar_indice_fixture_para_interface(
        tmp_path / "sem_manifesto",
        ["medicamento_bloqueado"],
        gerar_manifesto=False,
    )

    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["configuracao_da_interface"] = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        caminho_do_indice_vetorial_integral=dir_sem_manifesto,
    )
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(caminho_banco)
    )
    aplicacao.run()
    assert not aplicacao.exception

    avisos = [str(item.value) for item in aplicacao.sidebar.warning]
    assert any("catálogo legado" in aviso.lower() for aviso in avisos)

    # Ainda permite cadastrar perfil usando medicamento legado
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Perfil Legado Fallback").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    opcoes = aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").options
    assert "varfarina" in opcoes
    assert "medicamento_bloqueado" not in opcoes

    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").select("varfarina").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_0").set_value("5 mg").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    assert any(
        "Perfil sintético cadastrado e selecionado." in str(item.value)
        for item in aplicacao.sidebar.success
    )


@pytest.mark.integracao_local
def test_interface_cadastra_envia_contexto_de_perfil_retoma_e_nao_vaza_na_inspecao(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "interface_contexto_perfil.sqlite3"
    configuracao = criar_configuracao_simulada_para_teste(caminho_banco)

    mensagens_recebidas: list[list[str]] = []

    def fabrica_monitorada(modo: str) -> ContextoDaInterface:
        contexto = criar_fabrica_simulada_para_teste(caminho_banco)(modo)
        assert contexto.orquestrador.repositorio_de_perfis is not None
        agente_original = contexto.orquestrador.agente

        class _AgenteEspiao:
            def invoke(self, entrada, config=None):
                mensagens_recebidas.append(
                    [
                        str(m.content)
                        for m in entrada.get("messages", [])
                        if getattr(m, "type", None) == "system"
                    ]
                )
                return agente_original.invoke(entrada, config=config)

        contexto.orquestrador.agente = _AgenteEspiao()
        return contexto

    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["configuracao_da_interface"] = configuracao
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = fabrica_monitorada
    aplicacao.run()
    assert not aplicacao.exception

    # Cadastra perfil com alergia, condicao e medicamento/posologia
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Lucia Sintetica").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_alergias").set_value("alergia_exclusiva_lucia").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_condicoes").set_value("condicao_exclusiva_lucia").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").select("varfarina").run()
    aplicacao.sidebar.text_input(key="cadastro_perfil_pos_0").set_value("7,5 mg a noite").run()
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception

    id_lucia = aplicacao.session_state["perfil_selecionado"]
    aplicacao.sidebar.text_input(key="identificador_da_sessao").set_value("sessao_lucia").run()
    aplicacao.chat_input[0].set_value("Qual a interação entre varfarina e ibuprofeno?").run()
    assert not aplicacao.exception
    assert len(mensagens_recebidas) == 1
    contexto_enviado = "\n".join(mensagens_recebidas[0])
    assert "alergia_exclusiva_lucia" in contexto_enviado
    assert "condicao_exclusiva_lucia" in contexto_enviado
    assert "7,5 mg a noite" in contexto_enviado

    # Inspecao e eventos de progresso nao vazam campos declarados do perfil
    inspecoes = aplicacao.session_state["inspecoes_da_visualizacao"]
    assert inspecoes
    texto_inspecao = str(inspecoes)
    assert "alergia_exclusiva_lucia" not in texto_inspecao
    assert "condicao_exclusiva_lucia" not in texto_inspecao
    progresso = str(aplicacao.session_state["progresso_da_visualizacao"])
    assert "alergia_exclusiva_lucia" not in progresso

    # Retomada em nova instancia da aplicacao mantem historico e envia contexto no novo turno
    app_retomada = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    app_retomada.session_state["configuracao_da_interface"] = configuracao
    app_retomada.session_state["fabrica_de_contexto_da_interface"] = fabrica_monitorada
    app_retomada.run()
    app_retomada.sidebar.selectbox(key="perfil_selecionado").select(id_lucia).run()
    app_retomada.sidebar.radio[0].set_value("sessao_lucia").run()
    assert len(app_retomada.chat_message) == 2
    app_retomada.chat_input[0].set_value("Consulte a interação entre varfarina e ibuprofeno.").run()
    assert len(mensagens_recebidas) == 2
    assert "alergia_exclusiva_lucia" in "\n".join(mensagens_recebidas[1])


@pytest.mark.integracao_local
def test_interface_exibe_estado_identificacao_sem_validacao_clinica_e_alerta_desatualizado(
    tmp_path: Path,
) -> None:
    from fonte.memoria.conciliador_medicamentos_snapshot import (
        conciliar_catalogo_com_snapshot_ativo,
        importar_snapshot_anvisa_csv,
    )
    from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados

    caminho_banco = tmp_path / "interface_identificacao.sqlite3"
    inicializar_banco_de_dados(caminho_banco)

    caminho_csv = tmp_path / "anvisa_ui.csv"
    caminho_csv.write_text(
        "TIPO_PRODUTO;NOME_PRODUTO;NUMERO_REGISTRO_PRODUTO;SITUACAO_REGISTRO;PRINCIPIO_ATIVO\n"
        '"MEDICAMENTO";"VARFARINA";"100000001";"Ativo";"varfarina sodica"\n'
        '"MEDICAMENTO";"PARACETAMOL";"100000002";"Ativo";"paracetamol"\n'
        '"MEDICAMENTO";"PARACETAMOL";"100000003";"Ativo";"paracetamol"\n'
        '"MEDICAMENTO";"LOSARTANA";"100000004";"Inativo";"losartana potassica"\n',
        encoding="latin-1",
    )
    importar_snapshot_anvisa_csv(caminho_banco, caminho_csv, versao_ou_data="2026-12-11")
    conciliar_catalogo_com_snapshot_ativo(
        caminho_banco,
        identificadores_verificados={
            "varfarina": "100000001",
            "losartana": "100000004",
        },
    )

    configuracao = criar_configuracao_simulada_para_teste(caminho_banco)
    aplicacao = AppTest.from_file(str(CAMINHO_DA_APLICACAO), default_timeout=20)
    aplicacao.session_state["configuracao_da_interface"] = configuracao
    aplicacao.session_state["fabrica_de_contexto_da_interface"] = (
        criar_fabrica_simulada_para_teste(caminho_banco)
    )
    aplicacao.run()
    assert not aplicacao.exception

    # Perfil Ana (varfarina identificada): mostra identificacao regulatoria + fonte/data, sem chamar de validado clinicamente
    textos_ana = extrair_textos_da_aplicacao(aplicacao)
    assert "varfarina [identificação regulatória · anvisa_dados_abertos, 2026-12-11]" in textos_ana
    assert "não constitui validação clínica" in textos_ana.lower()
    assert not aplicacao.sidebar.warning

    conexao = sqlite3.connect(caminho_banco)
    try:
        conexao.execute("BEGIN IMMEDIATE;")
        conexao.execute(
            "UPDATE conciliacao_medicamentos_catalogo SET status_identificacao = 'pendente' "
            "WHERE nome_do_medicamento = 'varfarina';"
        )
        aplicacao.run(timeout=5)
        assert not aplicacao.exception
        assert "varfarina [identificação regulatória · anvisa_dados_abertos, 2026-12-11]" in (
            extrair_textos_da_aplicacao(aplicacao)
        )
    finally:
        conexao.close()

    # Permite cadastrar perfil com item ambiguo (paracetamol) sem bloquear declaracao sintetica
    aplicacao.sidebar.text_input(key="cadastro_perfil_nome").set_value("Perfil Ambiguo").run()
    aplicacao.sidebar.button(key="cadastro_perfil_adicionar_medicamento").click().run()
    aplicacao.sidebar.selectbox(key="cadastro_perfil_med_0").select("paracetamol").run()
    assert "Estado de identificação: paracetamol [ambíguo · anvisa_dados_abertos, 2026-12-11]" in extrair_textos_da_aplicacao(aplicacao)
    aplicacao.sidebar.button(key="cadastro_perfil_salvar").click().run()
    assert not aplicacao.exception
    textos_ambiguo = extrair_textos_da_aplicacao(aplicacao)
    assert "paracetamol [ambíguo · anvisa_dados_abertos, 2026-12-11]" in textos_ambiguo

    # Troca para Carlos (losartana desatualizada): exibe alerta explicito de registro desatualizado
    aplicacao.sidebar.selectbox(key="perfil_selecionado").select("perfil_sintetico_carlos").run()
    textos_carlos = extrair_textos_da_aplicacao(aplicacao)
    assert "losartana [desatualizado · anvisa_dados_abertos, 2026-12-11]" in textos_carlos
    avisos = [str(w.value) for w in aplicacao.sidebar.warning]
    assert any("desatualizado" in aviso.lower() for aviso in avisos)

@pytest.mark.integracao_local
def test_interface_lista_medicamentos_do_perfil_sem_consulta_clinica(tmp_path: Path) -> None:
    caminho = tmp_path / "cadastro_teste.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho)
    aplicacao.run()
    repositorio = RepositorioDePerfisSqlite(caminho)
    perfil = repositorio.criar_perfil("Perfil sintético", "", "", [("varfarina", "5 mg"), ("omeprazol", "")])
    aplicacao.run()
    aplicacao.sidebar.selectbox(key="perfil_selecionado").select(perfil).run()
    aplicacao.chat_input[0].set_value("quais são meus medicamentos cadastrados?").run()
    textos = extrair_textos_da_aplicacao(aplicacao)
    assert "varfarina" in textos and "5 mg" in textos and "omeprazol" in textos
    assert "Fonte: cadastro do perfil sintético" in textos
    assert "Esta listagem não é uma verificação clínica" in textos
    assert not aplicacao.exception
    inspecoes = aplicacao.session_state["inspecoes_da_visualizacao"]
    assert not inspecoes[1].chamadas_de_ferramentas
    aplicacao.sidebar.selectbox(key="perfil_selecionado").select("perfil_sintetico_carlos").run()
    assert "5 mg" not in extrair_textos_da_aplicacao(aplicacao)
    aplicacao.sidebar.selectbox(key="perfil_selecionado").select(perfil).run()
    assert "5 mg" in extrair_textos_da_aplicacao(aplicacao)
    retomada = criar_app_teste_com_banco(caminho)
    retomada.run()
    retomada.sidebar.selectbox(key="perfil_selecionado").select(perfil).run()
    textos_retomados = extrair_textos_da_aplicacao(retomada)
    assert "5 mg" in textos_retomados
    assert "Fonte: cadastro do perfil sintético" in textos_retomados

@pytest.mark.integracao_local
def test_interface_bula_de_nome_nao_encontrado_nao_confirma_outro_produto(tmp_path: Path) -> None:
    aplicacao = criar_app_teste_com_banco(tmp_path / "indice_nao_encontrado.sqlite3")
    aplicacao.run()
    aplicacao.chat_input[0].set_value("Busque a bula sobre ansitec.").run()
    assert not aplicacao.exception
    textos = extrair_textos_da_aplicacao(aplicacao)
    assert "Limitação:" in textos
    inspecao = aplicacao.session_state["inspecoes_da_visualizacao"][1]
    assert not inspecao.aprovado
    assert not inspecao.referencias_citadas
    assert "piloto_jev_chunks.json" not in textos


@pytest.mark.integracao_local
def test_interface_consulta_multifrase_interacao_e_sem_trecho_do_par(tmp_path: Path) -> None:
    caminho = tmp_path / "multifrase_interface.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho)
    aplicacao.run()
    assert not aplicacao.exception

    # Consulta multifrase sobre interação existente na amostra portátil (etoricoxibe + varfarina)
    aplicacao.chat_input[0].set_value(
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com varfarina? "
        "Cite a origem dos trechos encontrados."
    ).run()
    assert not aplicacao.exception
    inspecao_interacao = aplicacao.session_state["inspecoes_da_visualizacao"][1]
    assert inspecao_interacao.origens_das_evidencias

    # Consulta de interação cujo segundo medicamento não aparece na bula do primeiro (SEM_TRECHO_DO_PAR)
    aplicacao.chat_input[0].set_value(
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com desloratadina? "
        "Cite a origem dos trechos encontrados."
    ).run()
    assert not aplicacao.exception
    textos = extrair_textos_da_aplicacao(aplicacao)
    assert "mencionou os dois medicamentos solicitados" in textos
    assert "não indica ausência de interação" in textos
    inspecao_sem_par = aplicacao.session_state["inspecoes_da_visualizacao"][3]
    assert not inspecao_sem_par.aprovado


@pytest.mark.integracao_local
def test_interface_exibe_proveniencia_deterministica_apos_aprovacao(tmp_path: Path) -> None:
    caminho = tmp_path / "proveniencia_aprovada.sqlite3"
    aplicacao = criar_app_teste_com_banco(caminho)
    aplicacao.run()
    assert not aplicacao.exception

    aplicacao.chat_input[0].set_value(
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com varfarina? "
        "Cite a origem dos trechos encontrados."
    ).run()
    assert not aplicacao.exception
    textos = extrair_textos_da_aplicacao(aplicacao)
    inspecao = aplicacao.session_state["inspecoes_da_visualizacao"][1]
    assert inspecao.origens_das_evidencias
    if inspecao.aprovado:
        assert "Origem dos trechos encontrados:" in textos
        assert "C:\\" not in textos
