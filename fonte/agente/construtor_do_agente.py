"""Grafo ReAct explícito com roteamento de ferramentas e checkpoint por thread."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    wrap_model_call,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from fonte.cadeias.modelos_de_prompt import construir_prompt_sistema_ptcf
from fonte.agente.consultas_documentais_do_turno import limitar_consultas_documentais, programar_consultas_documentais
from fonte.configuracao.protocolos_de_dominio import (
    BuscadorVetorialDeBulas,
    ClienteApiExternaDeBulas,
    ClienteProtocoloInterno,
    ConsultorSqlSeguro,
    GerenciadorDeJanelaDeContexto,
)
from fonte.ferramentas import (
    construir_ferramenta_busca_vetorial,
    construir_ferramenta_consulta_sql,
    construir_ferramenta_openfda,
    construir_ferramenta_protocolo_interno,
    construir_ferramentas_semanticas,
    obter_ferramentas_fixas,
)
from fonte.memoria.gerenciador_de_janela import (
    converter_para_mensagens_de_dominio,
    preservar_integridade_de_pares_de_ferramenta,
)
from fonte.verificacao.guardrail_documental import isolar_instrucoes_da_fonte


class ResultadoDeExecucaoDoAgente(BaseModel):
    """Resumo estruturado da execucao de um turno no agente ReAct."""

    identificador_da_thread: str
    resposta_final: str
    ferramentas_acionadas: list[str] = Field(default_factory=list)
    retornos_de_ferramentas: list[str] = Field(default_factory=list)
    limite_de_passos_atingido: bool = False
    mensagens_totais_no_estado: int = 0


class EstadoReAct(MessagesState):
    chamadas_ao_modelo: int


def construir_middleware_de_poda(
    gerenciador_de_janela: GerenciadorDeJanelaDeContexto,
) -> AgentMiddleware[Any, Any]:
    """Cria middleware que poda `request.messages` antes de cada chamada ao modelo."""

    @wrap_model_call
    def podar_janela_antes_do_modelo(request: ModelRequest, handler: Any) -> Any:
        originais = list(request.messages)
        if request.system_message is not None:
            originais.insert(0, request.system_message)
        inicio_do_turno = next(
            (indice for indice in range(len(originais) - 1, -1, -1)
             if originais[indice].type == "human"),
            len(originais),
        )
        while inicio_do_turno > 0 and originais[inicio_do_turno - 1].type == "system":
            inicio_do_turno -= 1
        mensagens_neutras = converter_para_mensagens_de_dominio(originais)
        selecionadas = gerenciador_de_janela.reduzir_historico(mensagens_neutras)

        # Preserva a identidade das mensagens selecionadas. Para copias do contrato,
        # associa pelo conteudo a partir do fim da conversa.
        identidades_originais = {id(mensagem) for mensagem in mensagens_neutras}
        restantes = list(selecionadas)
        preservadas: list[BaseMessage] = []
        for indice in range(len(originais) - 1, -1, -1):
            original = originais[indice]
            neutra = mensagens_neutras[indice]
            selecionada = restantes[-1] if restantes else None
            corresponde = neutra is selecionada or (
                id(selecionada) not in identidades_originais and neutra == selecionada
            )
            if corresponde:
                restantes.pop()
            # A poda pode remover histórico antigo, mas o turno em andamento
            # precisa da pergunta e dos retornos completos para concluir o ReAct.
            if original is not request.system_message and (corresponde or indice >= inicio_do_turno):
                preservadas.append(original)
        novas_mensagens = preservar_integridade_de_pares_de_ferramenta(
            list(reversed(preservadas))
        )
        primeira_pergunta = next(
            (indice for indice, mensagem in enumerate(novas_mensagens) if mensagem.type == "human"),
            0,
        )
        # A borda da poda pode começar na resposta de um turno antigo.
        sistemas = [mensagem for mensagem in novas_mensagens[:primeira_pergunta]
                    if mensagem.type == "system"]
        novas_mensagens = [*sistemas, *novas_mensagens[primeira_pergunta:]]
        requisicao_podada = request.override(messages=novas_mensagens)
        return handler(requisicao_podada)

    return podar_janela_antes_do_modelo


def construir_conjunto_de_ferramentas_do_agente(
    modelo_de_linguagem: BaseChatModel,
    cliente_api_externa: ClienteApiExternaDeBulas,
    cliente_protocolo_interno: ClienteProtocoloInterno,
    buscador_vetorial: BuscadorVetorialDeBulas,
    consultor_sql: ConsultorSqlSeguro,
) -> list[BaseTool]:
    """Monta a lista completa de ferramentas do agente a partir das dependencias injetadas."""
    return [
        *obter_ferramentas_fixas(),
        *construir_ferramentas_semanticas(modelo_de_linguagem),
        construir_ferramenta_openfda(cliente_api_externa),
        construir_ferramenta_protocolo_interno(cliente_protocolo_interno),
        construir_ferramenta_busca_vetorial(buscador_vetorial),
        construir_ferramenta_consulta_sql(consultor_sql),
    ]


def tratar_erro_de_ferramenta(erro: Exception, _requisicao: Any = None) -> str:
    """Converte excecao de ferramenta em mensagem controlada para o modelo."""
    return (
        f"Erro controlado ao executar ferramenta ({type(erro).__name__}): {erro}. "
        "Declare limitacao se nao houver fonte alternativa."
    )


def construir_agente_react(
    modelo_de_linguagem: BaseChatModel,
    ferramentas: Sequence[BaseTool],
    prompt_de_sistema: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    gerenciador_de_janela: GerenciadorDeJanelaDeContexto | None = None,
    limite_de_chamadas_ao_modelo: int = 6,
) -> Any:
    """Compila o ciclo modelo → ferramentas → modelo, com parada condicional."""
    mensagem_de_sistema = SystemMessage(
        content=prompt_de_sistema or construir_prompt_sistema_ptcf(resposta_direta=True)
    )
    ferramentas_disponiveis = list(ferramentas)
    poda = (
        construir_middleware_de_poda(gerenciador_de_janela)
        if gerenciador_de_janela is not None
        else None
    )

    def iniciar_turno(_estado: EstadoReAct) -> dict[str, int]:
        return {"chamadas_ao_modelo": 0}

    def chamar_modelo(estado: EstadoReAct, config: RunnableConfig) -> dict[str, Any]:
        chamadas = estado["chamadas_ao_modelo"]
        if chamadas >= limite_de_chamadas_ao_modelo:
            return {"messages": [AIMessage(content="Model call limit atingido neste turno.")]}

        def executar(requisicao: ModelRequest) -> ModelResponse:
            mensagens = list(requisicao.messages)
            if requisicao.system_message is not None:
                mensagens.insert(0, requisicao.system_message)
            modelo = requisicao.model
            if requisicao.tools:
                modelo = modelo.bind_tools(requisicao.tools)
            return ModelResponse(result=[modelo.invoke(mensagens, config=config)])

        def executar_com_poda(requisicao: ModelRequest) -> ModelResponse:
            if poda is not None:
                return poda.wrap_model_call(requisicao, executar)
            return executar(requisicao)

        resposta = programar_consultas_documentais.wrap_model_call(
            ModelRequest(
                model=modelo_de_linguagem,
                messages=list(estado["messages"]),
                system_message=mensagem_de_sistema,
                tools=ferramentas_disponiveis,
            ),
            executar_com_poda,
        )
        return {"messages": resposta.result, "chamadas_ao_modelo": chamadas + 1}

    def executar_ferramenta(requisicao, executar):
        retorno = limitar_consultas_documentais.wrap_tool_call(requisicao, executar)
        return isolar_instrucoes_da_fonte(retorno) if isinstance(retorno, ToolMessage) else retorno

    grafo = StateGraph(EstadoReAct)
    grafo.add_node("iniciar_turno", iniciar_turno)
    grafo.add_node("modelo", chamar_modelo)
    grafo.add_node(
        "tools",
        ToolNode(
            ferramentas_disponiveis,
            handle_tool_errors=tratar_erro_de_ferramenta,
            wrap_tool_call=executar_ferramenta,
        ),
    )
    grafo.add_edge(START, "iniciar_turno")
    grafo.add_edge("iniciar_turno", "modelo")
    grafo.add_conditional_edges("modelo", tools_condition, {"tools": "tools", END: END})
    grafo.add_edge("tools", "modelo")
    return grafo.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def extrair_ferramentas_e_retornos_do_turno(
    mensagens_novas: Sequence[BaseMessage],
) -> tuple[list[str], list[str]]:
    """Extrai nomes de ferramentas acionadas e seus retornos apenas do turno atual."""
    ferramentas_acionadas: list[str] = []
    retornos_de_ferramentas: list[str] = []
    for mensagem in mensagens_novas:
        if mensagem.type == "ai":
            for chamada in getattr(mensagem, "tool_calls", []) or []:
                nome = str(chamada.get("name", ""))
                if nome:
                    ferramentas_acionadas.append(nome)
        elif mensagem.type == "tool":
            conteudo = (
                mensagem.content if isinstance(mensagem.content, str) else str(mensagem.content)
            )
            retornos_de_ferramentas.append(conteudo)
    return ferramentas_acionadas, retornos_de_ferramentas


def executar_consulta_no_agente(
    agente: Any,
    consulta_do_usuario: str,
    identificador_da_thread: str = "thread_padrao",
    registradores: Sequence[BaseCallbackHandler] | None = None,
    limite_de_passos: int = 12,
) -> ResultadoDeExecucaoDoAgente:
    """Executa uma consulta no agente ReAct preservando estado por `thread_id` e limites."""
    configuracao_execucao: dict[str, Any] = {
        "configurable": {"thread_id": identificador_da_thread},
        "recursion_limit": limite_de_passos,
    }
    if registradores:
        configuracao_execucao["callbacks"] = list(registradores)

    estado_anterior = agente.get_state({"configurable": {"thread_id": identificador_da_thread}})
    quantidade_anterior = len(estado_anterior.values.get("messages", [])) if estado_anterior.values else 0

    try:
        estado_resultante = agente.invoke(
            {"messages": [HumanMessage(content=consulta_do_usuario)]},
            config=configuracao_execucao,
        )
    except GraphRecursionError:
        estado_interrompido = agente.get_state(configuracao_execucao)
        mensagens = estado_interrompido.values.get("messages", [])
        ferramentas, retornos = extrair_ferramentas_e_retornos_do_turno(
            mensagens[quantidade_anterior:]
        )
        return ResultadoDeExecucaoDoAgente(
            identificador_da_thread=identificador_da_thread,
            resposta_final=(
                "Execucao encerrada de forma controlada ao atingir o limite de passos do agente."
            ),
            ferramentas_acionadas=ferramentas,
            retornos_de_ferramentas=retornos,
            limite_de_passos_atingido=True,
            mensagens_totais_no_estado=len(mensagens),
        )

    mensagens = list(estado_resultante.get("messages", []))
    mensagens_do_turno = mensagens[quantidade_anterior:]
    ferramentas, retornos = extrair_ferramentas_e_retornos_do_turno(mensagens_do_turno)
    ultima_mensagem = mensagens[-1] if mensagens else None
    resposta_final = (
        ultima_mensagem.content
        if ultima_mensagem is not None and isinstance(ultima_mensagem.content, str)
        else str(ultima_mensagem.content if ultima_mensagem is not None else "")
    )
    limite_atingido = "model call limit" in resposta_final.lower()

    return ResultadoDeExecucaoDoAgente(
        identificador_da_thread=identificador_da_thread,
        resposta_final=resposta_final,
        ferramentas_acionadas=ferramentas,
        retornos_de_ferramentas=retornos,
        limite_de_passos_atingido=limite_atingido,
        mensagens_totais_no_estado=len(mensagens),
    )
