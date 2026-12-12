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
    sistemas = [mensagem for mensagem in mensagens if mensagem.type == "system"]
    conversa = [mensagem for mensagem in mensagens if mensagem.type != "system"]
    preservadas: list[BaseMessage] = list(sistemas)

    posicao = 0
    while posicao < len(conversa):
        mensagem = conversa[posicao]
        posicao += 1
        if mensagem.type == "tool":
            continue

        chamadas = getattr(mensagem, "tool_calls", [])
        if not chamadas:
            preservadas.append(mensagem)
            continue

        retornos = []
        while posicao < len(conversa) and conversa[posicao].type == "tool":
            retornos.append(conversa[posicao])
            posicao += 1

        identificadores_das_chamadas = {chamada["id"] for chamada in chamadas}
        identificadores_dos_retornos = {retorno.tool_call_id for retorno in retornos}
        if (
            None not in identificadores_das_chamadas
            and identificadores_das_chamadas == identificadores_dos_retornos
            and len(identificadores_das_chamadas) == len(chamadas) == len(retornos)
        ):
            preservadas.extend([mensagem, *retornos])

    return preservadas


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
        return preservar_integridade_de_pares_de_ferramenta(self._limitar_mensagens(mensagens))

    def _limitar_mensagens(self, mensagens: Sequence[BaseMessage]) -> list[BaseMessage]:
        if not mensagens:
            return []
        return trim_messages(
            list(mensagens),
            max_tokens=self._limite_de_tokens,
            token_counter="approximate",
            strategy="last",
            include_system=True,
            allow_partial=False,
        )


    def reduzir_historico(
        self, mensagens: Sequence[MensagemDaConversa]
    ) -> list[MensagemDaConversa]:
        """Implementa `GerenciadorDeJanelaDeContexto` sobre mensagens neutras de dominio."""
        mensagens_langchain = converter_para_mensagens_langchain(mensagens)
        selecionadas = {id(mensagem) for mensagem in self._limitar_mensagens(mensagens_langchain)}
        return [
            neutra for neutra, original in zip(mensagens, mensagens_langchain)
            if id(original) in selecionadas
        ]


    def reduzir_com_resumo_incremental(
        self, mensagens: Sequence[MensagemDaConversa], resumo_anterior: str = "",
        quantidade_resumida: int = 0,
    ) -> tuple[list[MensagemDaConversa], str, int]:
        """Atualiza o resumo apenas com mensagens confirmadas que sairam da janela.

        O resumo extrativo preserva frases inteiras, na ordem original. Quando nao
        cabem, as frases mais antigas sao descartadas explicitamente.
        """
        if not 0 <= quantidade_resumida <= len(mensagens):
            raise ValueError("Posicao do resumo fora do historico confirmado.")
        from langchain_core.messages.utils import count_tokens_approximately

        restantes = list(mensagens[quantidade_resumida:])
        orcamento_da_janela = max(1, self._limite_de_tokens * 2 // 3)
        janela = GerenciadorDeJanelaComPoda(orcamento_da_janela).reduzir_historico(restantes)
        selecionadas = {id(mensagem) for mensagem in janela}
        antigas = [mensagem for mensagem in restantes if id(mensagem) not in selecionadas]
        # Historicos persistidos contem apenas pares usuario/assistente em ordem.
        quantidade_nova = quantidade_resumida + len(antigas)
        frases = [frase for frase in resumo_anterior.split(" | ") if frase]
        frases.extend(f"{mensagem.papel.value}: {mensagem.conteudo}" for mensagem in antigas)
        limite_resumo = max(0, self._limite_de_tokens - count_tokens_approximately(converter_para_mensagens_langchain(janela)) - 8)
        while frases and count_tokens_approximately([SystemMessage(content=" | ".join(frases))]) > limite_resumo:
            frases.pop(0)
        resumo = " | ".join(frases)
        contexto = list(janela)
        if resumo:
            contexto.insert(0, MensagemDaConversa(papel=PapelDaMensagem.SISTEMA, conteudo="Resumo: " + resumo))
        return contexto, resumo, quantidade_nova

    def reduzir_com_resumo(self, mensagens: Sequence[MensagemDaConversa]) -> list[MensagemDaConversa]:
        """Reduz uma sequencia sem exigir persistencia externa do resumo."""
        return self.reduzir_com_resumo_incremental(mensagens)[0]
