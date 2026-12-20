"""Testes do agente ReAct, poda com preservacao de pares de ferramenta e limites."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
from fonte.agente import (
    construir_agente_react,
    construir_conjunto_de_ferramentas_do_agente,
    executar_consulta_no_agente,
)
from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem
from fonte.configuracao.protocolos_de_dominio import GerenciadorDeJanelaDeContexto
from fonte.memoria import (
    GerenciadorDeJanelaComPoda,
    preservar_integridade_de_pares_de_ferramenta,
)
from fonte.observabilidade import RegistradorDeExecucaoDoAgente
from testes.dubles.dubles_de_dominio import (
    DubleDeBuscadorVetorialDeBulas,
    DubleDeClienteApiExternaDeBulas,
    DubleDeClienteProtocoloInterno,
    DubleDeConsultorSqlSeguro,
    DubleDeGerenciadorDeJanelaDeContexto,
)


@pytest.mark.unitario
def test_agente_react_aciona_ferramentas_registra_callbacks_e_isola_threads() -> None:
    modelo = AdaptadorModeloSimulado()
    duble_api = DubleDeClienteApiExternaDeBulas()
    duble_interno = DubleDeClienteProtocoloInterno()
    duble_busca = DubleDeBuscadorVetorialDeBulas()
    duble_sql = DubleDeConsultorSqlSeguro()

    ferramentas = construir_conjunto_de_ferramentas_do_agente(
        modelo_de_linguagem=modelo,
        cliente_api_externa=duble_api,
        cliente_protocolo_interno=duble_interno,
        buscador_vetorial=duble_busca,
        consultor_sql=duble_sql,
    )
    registrador = RegistradorDeExecucaoDoAgente(identificador_da_sessao="sessao_react")
    agente = construir_agente_react(
        modelo_de_linguagem=modelo,
        ferramentas=ferramentas,
        gerenciador_de_janela=GerenciadorDeJanelaComPoda(limite_de_tokens=900),
    )

    resultado_a1 = executar_consulta_no_agente(
        agente,
        "Consulte na openFDA as advertencias da varfarina.",
        identificador_da_thread="thread_a",
        registradores=[registrador],
    )
    assert "consultar_bula_openfda" in resultado_a1.ferramentas_acionadas
    assert duble_api.medicamentos_consultados == ["varfarina"]
    assert any(ev.tipo_do_evento == "ferramenta_inicio" for ev in registrador.eventos)
    assert any(ev.tipo_do_evento == "ferramenta_fim" for ev in registrador.eventos)

    resultado_a2 = executar_consulta_no_agente(
        agente,
        "Agora busque na bula sobre interacao com ibuprofeno.",
        identificador_da_thread="thread_a",
        registradores=[registrador],
    )
    resultado_b1 = executar_consulta_no_agente(
        agente,
        "Consulte na tabela de medicamentos a varfarina.",
        identificador_da_thread="thread_b",
        registradores=[registrador],
    )

    assert "buscar_trechos_de_bulas" in resultado_a2.ferramentas_acionadas
    assert "consultar_dados_estruturados_de_medicamentos" in resultado_b1.ferramentas_acionadas
    assert resultado_a2.mensagens_totais_no_estado > resultado_b1.mensagens_totais_no_estado


@pytest.mark.unitario
def test_agente_react_trata_erro_de_ferramenta_sem_derrubar_executor() -> None:
    @tool
    def ferramenta_instavel(entrada: str) -> str:
        """[Teste] Ferramenta que falha para validar tratamento controlado."""
        raise RuntimeError(f"falha simulada para {entrada}")

    modelo = AdaptadorModeloSimulado()
    agente = construir_agente_react(
        modelo_de_linguagem=modelo,
        ferramentas=[ferramenta_instavel],
    )

    resultado = executar_consulta_no_agente(
        agente,
        "Execute ferramenta_instavel para varfarina.",
        identificador_da_thread="thread_erro",
    )
    assert "ferramenta_instavel" in resultado.ferramentas_acionadas
    assert resultado.resposta_final
    assert any("falha simulada" in ret for ret in resultado.retornos_de_ferramentas)


@pytest.mark.unitario
def test_poda_de_janela_preserva_sistema_e_pares_de_ferramenta() -> None:
    gerenciador = GerenciadorDeJanelaComPoda(limite_de_tokens=60)
    assert isinstance(gerenciador, GerenciadorDeJanelaDeContexto)

    mensagens_dominio = [
        MensagemDaConversa(papel=PapelDaMensagem.SISTEMA, conteudo="Sistema."),
        MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="Mensagem antiga " * 20),
        MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="Pergunta recente."),
    ]
    reduzidas = gerenciador.reduzir_historico(mensagens_dominio)
    assert reduzidas[0].papel == PapelDaMensagem.SISTEMA
    assert reduzidas[-1].conteudo == "Pergunta recente."

    # Testa preservacao de pares quando poda corta no meio de um par tool_call/ToolMessage
    mensagens_quebradas = [
        SystemMessage(content="Sistema"),
        ToolMessage(content="resultado orfao", tool_call_id="call_antiga"),
        AIMessage(
            content="",
            tool_calls=[{"id": "call_valida", "name": "buscar_trechos_de_bulas", "args": {"consulta": "x"}}],
        ),
        ToolMessage(content="resultado valido", tool_call_id="call_valida"),
        HumanMessage(content="Pergunta atual"),
    ]
    limpas = preservar_integridade_de_pares_de_ferramenta(mensagens_quebradas)
    ids_chamadas = {
        c["id"]
        for m in limpas
        if m.type == "ai"
        for c in (getattr(m, "tool_calls", None) or [])
    }
    ids_resultados = {
        getattr(m, "tool_call_id", None)
        for m in limpas
        if m.type == "tool"
    }
    assert ids_chamadas == ids_resultados == {"call_valida"}


@pytest.mark.unitario
def test_poda_remove_grupo_incompleto_e_preserva_grupo_completo() -> None:
    consulta = HumanMessage(content="Pergunta de teste.")
    chamada = AIMessage(content="", tool_calls=[
        {"id": "primeira", "name": "teste", "args": {}},
        {"id": "segunda", "name": "teste", "args": {}},
    ])
    primeiro_retorno = ToolMessage(content="a", tool_call_id="primeira")
    segundo_retorno = ToolMessage(content="b", tool_call_id="segunda")

    assert preservar_integridade_de_pares_de_ferramenta(
        [consulta, chamada, primeiro_retorno]
    ) == [consulta]
    completas = [consulta, chamada, primeiro_retorno, segundo_retorno]
    assert preservar_integridade_de_pares_de_ferramenta(completas) == completas


@pytest.mark.unitario
def test_agente_admite_duble_de_janela_pelo_protocolo_neutro() -> None:
    @tool
    def consultar_teste(consulta: str) -> str:
        """Retorna o resultado sintetico do teste."""
        return "retorno sintetico"

    agente = construir_agente_react(
        AdaptadorModeloSimulado(),
        [consultar_teste],
        gerenciador_de_janela=DubleDeGerenciadorDeJanelaDeContexto(limite_de_mensagens=3),
    )

    resultado = executar_consulta_no_agente(agente, "consulta de teste")

    assert resultado.ferramentas_acionadas == ["consultar_teste"]
    assert resultado.retornos_de_ferramentas == ["retorno sintetico"]
    assert "retorno sintetico" in resultado.resposta_final


@pytest.mark.unitario
def test_agente_encerra_de_forma_controlada_ao_atingir_limite_de_passos() -> None:
    @tool
    def ferramenta_recursiva(consulta: str) -> str:
        """[Teste] Ferramenta usada para testar limite de chamadas ao modelo."""
        return "ok"

    class ModeloSemprePedeFerramenta(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            ferramentas = opcoes.get("tools") or []
            return self._responder_com_chamada_de_ferramenta(ferramentas, "loop")

    agente = construir_agente_react(
        modelo_de_linguagem=ModeloSemprePedeFerramenta(),
        ferramentas=[ferramenta_recursiva],
        limite_de_chamadas_ao_modelo=2,
    )
    resultado = executar_consulta_no_agente(
        agente,
        "Dispare loop",
        identificador_da_thread="thread_limite",
        limite_de_passos=10,
    )
    assert resultado.limite_de_passos_atingido is True
    assert resultado.resposta_final


@pytest.mark.unitario
def test_limite_de_recursao_retorna_contagem_do_checkpoint_parcial() -> None:
    agente = construir_agente_react(AdaptadorModeloSimulado(), [])
    identificador = "sessao_interrompida"

    resultado = executar_consulta_no_agente(
        agente, "Pergunta de teste.", identificador_da_thread=identificador, limite_de_passos=1
    )
    estado = agente.get_state({"configurable": {"thread_id": identificador}})

    assert resultado.limite_de_passos_atingido
    assert resultado.mensagens_totais_no_estado == len(estado.values["messages"]) > 0
    assert estado.values["messages"][0].content == "Pergunta de teste."
