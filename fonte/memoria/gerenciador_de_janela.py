"""Gerenciamento de janela de contexto por poda (`trim_messages`) preservando pares de tool calls."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)

from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem
from fonte.configuracao.protocolos_de_dominio import GerenciadorDeJanelaDeContexto


def converter_para_mensagens_langchain(
    mensagens: Sequence[MensagemDaConversa],
) -> list[BaseMessage]:
    """Converte mensagens neutras do dominio para mensagens LangChain."""
    convertidas: list[BaseMessage] = []
    for item in mensagens:
        if item.papel == PapelDaMensagem.SISTEMA:
            convertidas.append(SystemMessage(content=item.conteudo))
        elif item.papel == PapelDaMensagem.ASSISTENTE:
            convertidas.append(AIMessage(content=item.conteudo))
        elif item.papel == PapelDaMensagem.FERRAMENTA:
            convertidas.append(ToolMessage(content=item.conteudo, tool_call_id="historico"))
        else:
            convertidas.append(HumanMessage(content=item.conteudo))
    return convertidas


def converter_para_mensagens_de_dominio(
    mensagens: Sequence[BaseMessage],
) -> list[MensagemDaConversa]:
    """Converte mensagens LangChain de volta para o contrato neutro de dominio."""
    mapa = {
        "system": PapelDaMensagem.SISTEMA,
        "ai": PapelDaMensagem.ASSISTENTE,
        "tool": PapelDaMensagem.FERRAMENTA,
        "human": PapelDaMensagem.USUARIO,
    }
    resultado: list[MensagemDaConversa] = []
    for item in mensagens:
        papel = mapa.get(item.type, PapelDaMensagem.USUARIO)
        conteudo = item.content if isinstance(item.content, str) else str(item.content)
        resultado.append(MensagemDaConversa(papel=papel, conteudo=conteudo))
    return resultado


def preservar_integridade_de_pares_de_ferramenta(
    mensagens: Sequence[BaseMessage],
) -> list[BaseMessage]:
    """Remove da borda mensagens ToolMessage orfas ou AIMessage com tool_calls sem retorno."""
    lista = list(mensagens)
    system_msgs = [m for m in lista if m.type == "system"]
    nao_system = [m for m in lista if m.type != "system"]

    # Remove ToolMessages orfas no inicio da janela podada
    while nao_system and nao_system[0].type == "tool":
        nao_system.pop(0)

    ids_de_resultados = {
        getattr(m, "tool_call_id", None)
        for m in nao_system
        if m.type == "tool"
    }
    ids_de_chamadas = {
        chamada.get("id")
        for m in nao_system
        if m.type == "ai"
        for chamada in (getattr(m, "tool_calls", None) or [])
    }

    filtradas: list[BaseMessage] = []
    for msg in nao_system:
        if msg.type == "tool" and getattr(msg, "tool_call_id", None) not in ids_de_chamadas:
            continue
        if msg.type == "ai" and getattr(msg, "tool_calls", None):
            chamadas = getattr(msg, "tool_calls") or []
            if not all(c.get("id") in ids_de_resultados for c in chamadas):
                continue
        filtradas.append(msg)

    return [*system_msgs, *filtradas]


class GerenciadorDeJanelaComPoda:
    """Implementa `GerenciadorDeJanelaDeContexto` usando `trim_messages` seguro."""

    def __init__(self, limite_de_tokens: int = 1200) -> None:
        if limite_de_tokens <= 0:
            raise ValueError("O limite de tokens da janela deve ser positivo.")
        self._limite_de_tokens = limite_de_tokens

    @property
    def limite_de_tokens(self) -> int:
        return self._limite_de_tokens

    def podar_mensagens_langchain(
        self, mensagens: Sequence[BaseMessage]
    ) -> list[BaseMessage]:
        """Poda mensagens LangChain mantendo `system` e pares completos de ferramenta."""
        if not mensagens:
            return []
        podadas = trim_messages(
            list(mensagens),
            max_tokens=self._limite_de_tokens,
            token_counter="approximate",
            strategy="last",
            include_system=True,
            allow_partial=False,
        )
        return preservar_integridade_de_pares_de_ferramenta(podadas)

    def reduzir_historico(
        self, mensagens: Sequence[MensagemDaConversa]
    ) -> list[MensagemDaConversa]:
        """Implementa `GerenciadorDeJanelaDeContexto` sobre mensagens neutras de dominio."""
        mensagens_langchain = converter_para_mensagens_langchain(mensagens)
        podadas = self.podar_mensagens_langchain(mensagens_langchain)
        return converter_para_mensagens_de_dominio(podadas)
