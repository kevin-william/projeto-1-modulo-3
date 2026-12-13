"""Testes dos adaptadores de modelo, da fabrica, do vetorizador e dos protocolos de dominio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import tool

from fonte.adaptadores import (
    AdaptadorChatOpenCodeGo,
    AdaptadorModeloSimulado,
    ErroDeConfiguracaoDoModelo,
    ErroDoProvedorDeModelo,
    FabricaDeModelos,
    VetorizadorCompativelComBulas,
)
from fonte.adaptadores.vetorizador_compativel import (
    DIMENSAO_DO_VETOR,
    gerar_vetor_normalizado,
)
from fonte.agente import construir_agente_react, executar_consulta_no_agente
from fonte.configuracao import AnaliseDeInteracaoEstruturada, carregar_configuracao_do_sistema
from fonte.configuracao.contratos_de_dominio import ClassificacaoFactual, MensagemDaConversa
from fonte.configuracao.protocolos_de_dominio import (
    BuscadorVetorialDeBulas,
    ClienteApiExternaDeBulas,
    ClienteProtocoloInterno,
    ConsultorSqlSeguro,
    GerenciadorDeJanelaDeContexto,
    RepositorioDeMemoriaDeLongoPrazo,
    RepositorioDeSessoes,
    ValidadorDeCoerencia,
    VerificadorFactual,
)
from fonte.memoria import GerenciadorDeJanelaComPoda
from testes.dubles.dubles_de_dominio import (
    DubleDeBuscadorVetorialDeBulas,
    DubleDeClienteApiExternaDeBulas,
    DubleDeClienteProtocoloInterno,
    DubleDeConsultorSqlSeguro,
    DubleDeGerenciadorDeJanelaDeContexto,
    DubleDeRepositorioDeMemoriaDeLongoPrazo,
    DubleDeRepositorioDeSessoes,
    DubleDeValidadorDeCoerencia,
    DubleDeVerificadorFactual,
)

CHAVE_SECRETA_DE_TESTE = "chave-secreta-nao-pode-vazar-123"
ARQUIVO_DE_REFERENCIA_DO_VETORIZADOR = (
    Path(__file__).parent / "dados_de_referencia" / "vetorizador_referencia.json"
)


@tool
def consultar_bula_de_teste(nome_do_medicamento: str) -> str:
    """Consulta a bula de um medicamento (ferramenta de teste)."""
    return f"bula de {nome_do_medicamento}"


@pytest.mark.unitario
def test_poda_preserva_pergunta_e_retornos_longos_no_ciclo_anthropic() -> None:
    evidencia = "Trecho sintético completo da ferramenta. " * 700

    @tool
    def consultar_evidencia(nome: str) -> str:
        """Retorna evidência sintética longa."""
        return evidencia + nome

    pergunta = "Consulte as duas evidências."
    chamadas = [
        {"type": "tool_use", "id": f"call_{n}", "name": "consultar_evidencia",
         "input": {"nome": n}}
        for n in ("a", "b")
    ]

    def responder(requisicao: httpx.Request) -> httpx.Response:
        mensagens = json.loads(requisicao.content)["messages"]
        if not mensagens:
            return httpx.Response(400, json={"error": "messages must not be empty"})
        if len(mensagens) == 1:
            return httpx.Response(200, json={"stop_reason": "tool_use", "content": chamadas})
        return httpx.Response(200, json={
            "stop_reason": "end_turn", "content": [{"type": "text", "text": "Resposta final."}],
        })

    adaptador, requisicoes = criar_adaptador("anthropic", responder)
    agente = construir_agente_react(
        adaptador, [consultar_evidencia], gerenciador_de_janela=GerenciadorDeJanelaComPoda(),
    )
    resultado = executar_consulta_no_agente(agente, pergunta)

    assert resultado.resposta_final == "Resposta final."
    assert len(requisicoes) == 2
    assert json.loads(requisicoes[1].content)["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": pergunta}]},
        {"role": "assistant", "content": chamadas},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"call_{n}", "content": evidencia + n}
            for n in ("a", "b")
        ]},
    ]


def criar_adaptador(protocolo: str, manipulador) -> tuple[AdaptadorChatOpenCodeGo, list[httpx.Request]]:
    """Cria o adaptador real com transporte simulado que registra as requisicoes."""
    requisicoes: list[httpx.Request] = []

    def registrar_e_responder(requisicao: httpx.Request) -> httpx.Response:
        requisicoes.append(requisicao)
        return manipulador(requisicao)

    cliente = httpx.Client(transport=httpx.MockTransport(registrar_e_responder))
    endereco = (
        "https://exemplo.invalido/anthropic/v1"
        if protocolo == "anthropic"
        else "https://exemplo.invalido/openai/v1"
    )
    adaptador = AdaptadorChatOpenCodeGo(
        endereco_base=endereco,
        protocolo=protocolo,
        chave_de_api=CHAVE_SECRETA_DE_TESTE,
        cliente_http=cliente,
    )
    return adaptador, requisicoes


# --------------------------------------------------------------------------------------
# Modelo simulado
# --------------------------------------------------------------------------------------


@pytest.mark.unitario
def test_modelo_simulado_invoke_devolve_json_valido_para_o_contrato() -> None:
    modelo = AdaptadorModeloSimulado()
    analisador = PydanticOutputParser(pydantic_object=AnaliseDeInteracaoEstruturada)

    resposta = modelo.invoke(
        [HumanMessage(content="Responda em JSON: varfarina com ibuprofeno interagem?")]
    )
    analise = analisador.parse(resposta.content)

    assert analise.medicamentos_analisados == ["varfarina", "ibuprofeno"]
    assert analise.nivel_de_gravidade.value == "grave"


@pytest.mark.unitario
def test_modelo_simulado_batch_e_deterministico() -> None:
    modelo = AdaptadorModeloSimulado()
    entradas = [[HumanMessage(content="Responda em JSON: omeprazol com clopidogrel")]] * 2

    respostas = modelo.batch(entradas)

    assert len(respostas) == 2
    assert respostas[0].content == respostas[1].content


@pytest.mark.unitario
def test_modelo_simulado_stream_entrega_blocos_incrementais() -> None:
    modelo = AdaptadorModeloSimulado()
    entrada = [HumanMessage(content="Ola")]

    blocos = list(modelo.stream(entrada))
    texto_completo = "".join(str(bloco.content) for bloco in blocos)

    assert len(blocos) > 1
    assert texto_completo == modelo.invoke(entrada).content


@pytest.mark.unitario
def test_modelo_simulado_com_ferramenta_solicita_chamada_e_responde_apos_resultado() -> None:
    modelo = AdaptadorModeloSimulado().bind_tools([consultar_bula_de_teste])
    pergunta = HumanMessage(content="Consulte a bula de varfarina")

    primeira = modelo.invoke([pergunta])
    assert len(primeira.tool_calls) == 1
    chamada = primeira.tool_calls[0]
    assert chamada["name"] == "consultar_bula_de_teste"
    assert chamada["args"] == {"nome_do_medicamento": "varfarina"}

    resultado = ToolMessage(
        content="bula de varfarina", tool_call_id=chamada["id"], name=chamada["name"]
    )
    final = modelo.invoke([pergunta, primeira, resultado])
    assert not final.tool_calls
    assert "bula de varfarina" in final.content


@pytest.mark.unitario
def test_modelo_simulado_com_roteiro_entrega_respostas_em_ordem() -> None:
    modelo = AdaptadorModeloSimulado(respostas_roteirizadas=["primeira", "segunda"])
    pergunta = [HumanMessage(content="qualquer")]

    assert modelo.invoke(pergunta).content == "primeira"
    assert modelo.invoke(pergunta).content == "segunda"
    assert modelo.invoke(pergunta).content == "segunda"


# --------------------------------------------------------------------------------------
# Adaptador OpenCode Go (transporte simulado, sem rede)
# --------------------------------------------------------------------------------------


@pytest.mark.unitario
def test_adaptador_anthropic_serializa_requisicao_e_faz_ida_e_volta_de_ferramenta() -> None:
    respostas = iter(
        [
            {
                "model": "minimax-m3",
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "consultar_bula_de_teste",
                        "input": {"nome_do_medicamento": "varfarina"},
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            {
                "model": "minimax-m3",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Resposta final."}],
                "usage": {"input_tokens": 20, "output_tokens": 6},
            },
        ]
    )
    adaptador, requisicoes = criar_adaptador(
        "anthropic", lambda requisicao: httpx.Response(200, json=next(respostas))
    )
    modelo = adaptador.bind_tools([consultar_bula_de_teste])
    mensagens = [SystemMessage(content="Seja breve."), HumanMessage(content="bula da varfarina?")]

    primeira = modelo.invoke(mensagens)

    requisicao = requisicoes[0]
    corpo = json.loads(requisicao.content)
    assert str(requisicao.url) == "https://exemplo.invalido/anthropic/v1/messages"
    assert requisicao.headers["x-api-key"] == CHAVE_SECRETA_DE_TESTE
    assert requisicao.headers["anthropic-version"] == "2023-06-01"
    assert corpo["system"] == "Seja breve."
    assert corpo["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "bula da varfarina?"}]}
    ]
    assert corpo["tools"][0]["name"] == "consultar_bula_de_teste"
    assert "input_schema" in corpo["tools"][0]
    assert primeira.tool_calls[0]["id"] == "toolu_01"
    assert primeira.tool_calls[0]["args"] == {"nome_do_medicamento": "varfarina"}
    assert primeira.usage_metadata["total_tokens"] == 15

    resultado = ToolMessage(
        content="bula de varfarina", tool_call_id="toolu_01", name="consultar_bula_de_teste"
    )
    final = modelo.invoke([*mensagens, primeira, resultado])

    corpo_da_volta = json.loads(requisicoes[1].content)
    assert corpo_da_volta["messages"][1]["content"][0] == {
        "type": "tool_use",
        "id": "toolu_01",
        "name": "consultar_bula_de_teste",
        "input": {"nome_do_medicamento": "varfarina"},
    }
    assert corpo_da_volta["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "bula de varfarina"}
        ],
    }
    assert final.content == "Resposta final."


@pytest.mark.unitario
def test_adaptador_openai_serializa_requisicao_e_faz_ida_e_volta_de_ferramenta() -> None:
    respostas = iter(
        [
            {
                "model": "minimax-m3",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_01",
                                    "type": "function",
                                    "function": {
                                        "name": "consultar_bula_de_teste",
                                        "arguments": '{"nome_do_medicamento": "varfarina"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4},
            },
            {
                "model": "minimax-m3",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "Resposta final."}}
                ],
                "usage": {"prompt_tokens": 21, "completion_tokens": 5},
            },
        ]
    )
    adaptador, requisicoes = criar_adaptador(
        "openai", lambda requisicao: httpx.Response(200, json=next(respostas))
    )
    modelo = adaptador.bind_tools([consultar_bula_de_teste])
    mensagens = [SystemMessage(content="Seja breve."), HumanMessage(content="bula da varfarina?")]

    primeira = modelo.invoke(mensagens)

    requisicao = requisicoes[0]
    corpo = json.loads(requisicao.content)
    assert str(requisicao.url) == "https://exemplo.invalido/openai/v1/chat/completions"
    assert requisicao.headers["authorization"] == f"Bearer {CHAVE_SECRETA_DE_TESTE}"
    assert corpo["messages"][0] == {"role": "system", "content": "Seja breve."}
    assert corpo["tools"][0]["type"] == "function"
    assert corpo["tools"][0]["function"]["name"] == "consultar_bula_de_teste"
    assert primeira.tool_calls[0]["id"] == "call_01"
    assert primeira.tool_calls[0]["args"] == {"nome_do_medicamento": "varfarina"}

    resultado = ToolMessage(
        content="bula de varfarina", tool_call_id="call_01", name="consultar_bula_de_teste"
    )
    final = modelo.invoke([*mensagens, primeira, resultado])

    mensagens_da_volta = json.loads(requisicoes[1].content)["messages"]
    assert mensagens_da_volta[2]["tool_calls"][0]["id"] == "call_01"
    assert mensagens_da_volta[2]["tool_calls"][0]["function"]["arguments"] == (
        '{"nome_do_medicamento": "varfarina"}'
    )
    assert mensagens_da_volta[3] == {
        "role": "tool",
        "tool_call_id": "call_01",
        "content": "bula de varfarina",
    }
    assert final.content == "Resposta final."


@pytest.mark.unitario
def test_adaptador_stream_entrega_resultado_agregado_em_um_unico_bloco() -> None:
    resposta = {
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "Uma resposta completa de varias palavras."}],
    }
    adaptador, _ = criar_adaptador("anthropic", lambda r: httpx.Response(200, json=resposta))

    blocos = list(adaptador.stream([HumanMessage(content="oi")]))

    assert len(blocos) == 1
    assert blocos[0].content == "Uma resposta completa de varias palavras."


@pytest.mark.unitario
@pytest.mark.parametrize("protocolo", ["anthropic", "openai"])
@pytest.mark.parametrize("status", [401, 500])
def test_adaptador_trata_erro_http_sem_vazar_a_chave(protocolo: str, status: int) -> None:
    corpo_com_eco = {
        "error": {
            "type": CHAVE_SECRETA_DE_TESTE,
            "message": f"chave invalida {CHAVE_SECRETA_DE_TESTE}",
        }
    }
    adaptador, _ = criar_adaptador(protocolo, lambda r: httpx.Response(status, json=corpo_com_eco))

    with pytest.raises(ErroDoProvedorDeModelo) as informacao:
        adaptador.invoke([HumanMessage(content="oi")])

    assert str(informacao.value) == f"OpenCode Go: HTTP {status}."
    assert CHAVE_SECRETA_DE_TESTE not in str(informacao.value)
    assert CHAVE_SECRETA_DE_TESTE not in repr(informacao.value)


@pytest.mark.unitario
def test_adaptador_trata_falha_de_transporte_sem_vazar_a_chave() -> None:
    def falhar(requisicao: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"falha ao conectar com {CHAVE_SECRETA_DE_TESTE}")

    adaptador, _ = criar_adaptador("anthropic", falhar)

    with pytest.raises(ErroDoProvedorDeModelo) as informacao:
        adaptador.invoke([HumanMessage(content="oi")])

    assert "ConnectError" in str(informacao.value)
    assert CHAVE_SECRETA_DE_TESTE not in str(informacao.value)
    assert informacao.value.__cause__ is None


@pytest.mark.unitario
def test_adaptador_nao_expoe_a_chave_na_representacao() -> None:
    adaptador, _ = criar_adaptador("anthropic", lambda r: httpx.Response(200, json={}))

    assert CHAVE_SECRETA_DE_TESTE not in repr(adaptador)
    assert CHAVE_SECRETA_DE_TESTE not in str(adaptador)


@pytest.mark.unitario
def test_adaptador_rejeita_resposta_truncada() -> None:
    resposta = {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "parcial"}]}
    adaptador, _ = criar_adaptador("anthropic", lambda r: httpx.Response(200, json=resposta))

    with pytest.raises(ErroDoProvedorDeModelo, match="truncada"):
        adaptador.invoke([HumanMessage(content="oi")])


@pytest.mark.unitario
@pytest.mark.parametrize(
    "corpo",
    [
        b"null",
        b"{}",
        b'{"content": []}',
        b'{"content": [null]}',
        b'{"content": [{"type": "thinking"}]}',
        b'{"content": [{"type": "text"}]}',
        b'{"content": [{"type": "tool_use", "name": "consultar_bula"}]}',
    ],
)
def test_adaptador_anthropic_rejeita_resposta_sem_conteudo_util_ou_malformada(corpo: bytes) -> None:
    adaptador, _ = criar_adaptador("anthropic", lambda _: httpx.Response(200, content=corpo))

    with pytest.raises(ErroDoProvedorDeModelo, match="OpenCode Go:"):
        adaptador.invoke([HumanMessage(content="oi")])


# --------------------------------------------------------------------------------------
# Fabrica de modelos
# --------------------------------------------------------------------------------------


@pytest.mark.unitario
def test_fabrica_cria_modelo_simulado_somente_quando_pedido_explicitamente() -> None:
    configuracao = carregar_configuracao_do_sistema(
        ambiente={"MODO_DE_EXECUCAO_DO_MODELO": "simulado"}, carregar_arquivo_env=False
    )

    modelo = FabricaDeModelos().criar_modelo_de_linguagem(configuracao)

    assert isinstance(modelo, AdaptadorModeloSimulado)


@pytest.mark.unitario
def test_fabrica_nao_troca_silenciosamente_para_simulado_sem_chave() -> None:
    configuracao = carregar_configuracao_do_sistema(
        ambiente={"MODO_DE_EXECUCAO_DO_MODELO": "opencode_go"}, carregar_arquivo_env=False
    )

    with pytest.raises(ErroDeConfiguracaoDoModelo, match="OPENCODE_GO_API_KEY"):
        FabricaDeModelos().criar_modelo_de_linguagem(configuracao)


@pytest.mark.unitario
@pytest.mark.parametrize("protocolo", ["anthropic", "openai"])
def test_fabrica_cria_adaptador_real_conforme_a_configuracao(protocolo: str) -> None:
    configuracao = carregar_configuracao_do_sistema(
        ambiente={
            "MODO_DE_EXECUCAO_DO_MODELO": "opencode_go",
            "OPENCODE_GO_API_KEY": CHAVE_SECRETA_DE_TESTE,
            "OPENCODE_GO_PROTOCOL": protocolo,
            "OPENCODE_GO_MODEL": "modelo-x",
        },
        carregar_arquivo_env=False,
    )

    modelo = FabricaDeModelos().criar_modelo_de_linguagem(configuracao)

    assert isinstance(modelo, AdaptadorChatOpenCodeGo)
    assert modelo.protocolo == protocolo
    assert modelo.nome_do_modelo == "modelo-x"
    assert modelo.chave_de_api.get_secret_value() == CHAVE_SECRETA_DE_TESTE


# --------------------------------------------------------------------------------------
# Vetorizador compativel
# --------------------------------------------------------------------------------------


@pytest.mark.unitario
def test_vetorizador_gera_vetores_de_1024_dimensoes_com_norma_unitaria() -> None:
    vetorizador = VetorizadorCompativelComBulas()

    vetores = vetorizador.embed_documents(
        ["Interacao entre varfarina e ibuprofeno aumenta o risco de sangramento.", "omeprazol"]
    )
    consulta = vetorizador.embed_query("remedio para afinar o sangue")

    assert len(vetores) == 2
    assert all(len(vetor) == DIMENSAO_DO_VETOR for vetor in vetores)
    assert len(consulta) == DIMENSAO_DO_VETOR
    for vetor in [*vetores, consulta]:
        assert sum(valor * valor for valor in vetor) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.unitario
def test_vetorizador_e_deterministico_e_trata_texto_vazio() -> None:
    vetorizador = VetorizadorCompativelComBulas()

    assert vetorizador.embed_query("anticoagulante") == vetorizador.embed_query("anticoagulante")
    vazio = vetorizador.embed_query("")
    assert vazio[0] == 1.0
    assert sum(abs(valor) for valor in vazio[1:]) == 0.0
    assert vetorizador.embed_documents([]) == []


@pytest.mark.unitario
def test_vetorizador_reproduz_vetores_de_referencia_do_indice_existente() -> None:
    referencia = json.loads(ARQUIVO_DE_REFERENCIA_DO_VETORIZADOR.read_text(encoding="utf-8"))
    tolerancia = referencia["tolerancia_absoluta"]
    assert referencia["modelo"] == "feature-hashing-bulas-1024d-v1"
    assert len(referencia["casos"]) >= 3

    for caso in referencia["casos"]:
        obtido = gerar_vetor_normalizado(caso["texto"])
        esperado = np.zeros(DIMENSAO_DO_VETOR, dtype=np.float32)
        esperado[caso["posicoes_nao_nulas"]] = caso["valores_nao_nulos"]
        maior_diferenca = float(np.max(np.abs(obtido - esperado)))
        assert maior_diferenca <= tolerancia, f"{caso['nome']}: diferenca {maior_diferenca}"


# --------------------------------------------------------------------------------------
# Protocolos de dominio e dubles
# --------------------------------------------------------------------------------------


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("protocolo", "duble"),
    [
        (ClienteApiExternaDeBulas, DubleDeClienteApiExternaDeBulas()),
        (ClienteProtocoloInterno, DubleDeClienteProtocoloInterno()),
        (BuscadorVetorialDeBulas, DubleDeBuscadorVetorialDeBulas()),
        (ConsultorSqlSeguro, DubleDeConsultorSqlSeguro()),
        (GerenciadorDeJanelaDeContexto, DubleDeGerenciadorDeJanelaDeContexto()),
        (RepositorioDeSessoes, DubleDeRepositorioDeSessoes()),
        (RepositorioDeMemoriaDeLongoPrazo, DubleDeRepositorioDeMemoriaDeLongoPrazo()),
        (VerificadorFactual, DubleDeVerificadorFactual()),
        (ValidadorDeCoerencia, DubleDeValidadorDeCoerencia()),
    ],
)
def test_dubles_implementam_os_nove_protocolos_de_dominio(protocolo, duble) -> None:
    assert isinstance(duble, protocolo)


def responder_com_busca_e_verificacao(
    buscador: BuscadorVetorialDeBulas, verificador: VerificadorFactual, pergunta: str
) -> str:
    """Consumidor de exemplo: recebe as dependencias por parametro, sem acessar o ambiente."""
    resultado = buscador.buscar_trechos(pergunta, 3)
    verificacao = verificador.verificar(pergunta, resultado.evidencias)
    return "aprovada" if verificacao.aprovado else "limitada"


@pytest.mark.unitario
def test_consumidor_funciona_com_dubles_no_lugar_das_dependencias_reais() -> None:
    buscador = DubleDeBuscadorVetorialDeBulas()

    aprovada = responder_com_busca_e_verificacao(
        buscador, DubleDeVerificadorFactual(), "interacao varfarina"
    )
    limitada = responder_com_busca_e_verificacao(
        buscador, DubleDeVerificadorFactual(ClassificacaoFactual.NEUTRALIDADE), "interacao"
    )

    assert aprovada == "aprovada"
    assert limitada == "limitada"
    assert buscador.consultas_recebidas[0] == ("interacao varfarina", 3)


@pytest.mark.unitario
def test_duble_de_repositorio_de_sessoes_isola_perfis_com_a_mesma_sessao() -> None:
    repositorio = DubleDeRepositorioDeSessoes()
    mensagem = MensagemDaConversa(papel="usuario", conteudo="oi")
    repositorio.registrar_turno("perfil_a", "sessao_1", "turno_1", [mensagem])

    assert repositorio.listar_mensagens("perfil_a", "sessao_1") == [mensagem]
    assert repositorio.listar_mensagens("perfil_b", "sessao_1") == []


# --------------------------------------------------------------------------------------
# Marcadores do pytest
# --------------------------------------------------------------------------------------


@pytest.mark.integracao_real
@pytest.mark.opencode_go
def test_chamada_real_ao_opencode_go_completa_ciclo_de_ferramenta() -> None:
    configuracao = carregar_configuracao_do_sistema()
    if configuracao.chave_de_api_opencode_go is None:
        pytest.skip("OPENCODE_GO_API_KEY nao configurada.")
    modelo = FabricaDeModelos().criar_modelo_opencode_go(configuracao).bind_tools(
        [consultar_bula_de_teste]
    )
    pergunta = HumanMessage(
        content="Use a ferramenta consultar_bula_de_teste para a varfarina e resuma o retorno."
    )

    primeira = modelo.invoke([pergunta])
    assert primeira.tool_calls, "o modelo nao solicitou a ferramenta"
    chamada = primeira.tool_calls[0]
    resultado = ToolMessage(
        content="bula de varfarina", tool_call_id=chamada["id"], name=chamada["name"]
    )
    final = modelo.invoke([pergunta, primeira, resultado])

    assert isinstance(final, AIMessage)
    assert final.content


def coletar_testes(*argumentos: str) -> str:
    raiz = Path(__file__).resolve().parent.parent
    processo = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "testes/test_adaptadores.py", *argumentos],
        cwd=raiz,
        capture_output=True,
        text=True,
        env={**os.environ, "OPENCODE_GO_API_KEY": ""},
        check=False,
    )
    return processo.stdout


@pytest.mark.integracao_local
def test_pytest_exclui_teste_real_por_padrao_e_o_seleciona_pelo_marcador() -> None:
    nome_do_teste_real = "test_chamada_real_ao_opencode_go_completa_ciclo_de_ferramenta"

    coleta_padrao = coletar_testes()
    coleta_do_marcador = coletar_testes("-m", "opencode_go")

    assert nome_do_teste_real not in coleta_padrao
    assert nome_do_teste_real in coleta_do_marcador

