"""Supervisor e subgrafos com contratos explícitos de cooperação."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, ResultadoDeConsultaDeFonte


class TarefaDocumental(BaseModel):
    identificador: str
    consulta: str
    pares: list[tuple[str, str]] | None = None


class ArtefatoDePesquisa(BaseModel):
    minuta: str
    retornos_de_fonte: list[ToolMessage] = Field(default_factory=list)
    referencias: list[str] = Field(default_factory=list)


class PropostaDeResposta(BaseModel):
    texto: str
    referencias: list[str] = Field(default_factory=list)


class ParecerDocumental(BaseModel):
    resposta: str
    aprovado: bool
    origem: str
    evidencias: list[EvidenciaDocumental] = Field(default_factory=list)


class EstadoDaCoordenacao(TypedDict, total=False):
    tarefa: TarefaDocumental
    pesquisa: ArtefatoDePesquisa
    proposta: PropostaDeResposta
    parecer: ParecerDocumental
    resposta: str


@dataclass(frozen=True)
class ServicosDaCoordenacao:
    pesquisar: Callable[[], tuple[str, list[ToolMessage]]]
    verificar: Callable[[str, list[ToolMessage]], ParecerDocumental]


def construir_coordenacao_documental():
    """Compila supervisor hierárquico, pesquisador e verificador documental."""
    def pesquisar(
        _estado: EstadoDaCoordenacao, runtime: Runtime[ServicosDaCoordenacao],
    ) -> EstadoDaCoordenacao:
        minuta, retornos = runtime.context.pesquisar()
        referencias = []
        for mensagem in retornos:
            try:
                fonte = ResultadoDeConsultaDeFonte.model_validate_json(mensagem.content)
            except (TypeError, ValueError):
                continue
            referencias.extend(evidencia.referencia for evidencia in fonte.evidencias)
        return {"pesquisa": ArtefatoDePesquisa(
            minuta=minuta, retornos_de_fonte=retornos, referencias=list(dict.fromkeys(referencias))
        )}

    def destino(estado: EstadoDaCoordenacao) -> Literal["pesquisador", "verificador"]:
        return "verificador" if estado["tarefa"].pares == [] else "pesquisador"

    def compor(estado: EstadoDaCoordenacao) -> EstadoDaCoordenacao:
        pesquisa = estado["pesquisa"]
        return {"proposta": PropostaDeResposta(texto=pesquisa.minuta, referencias=pesquisa.referencias)}

    def verificar(
        estado: EstadoDaCoordenacao, runtime: Runtime[ServicosDaCoordenacao],
    ) -> EstadoDaCoordenacao:
        proposta = estado.get("proposta", PropostaDeResposta(texto=""))
        pesquisa = estado.get("pesquisa", ArtefatoDePesquisa(minuta=""))
        return {"parecer": runtime.context.verificar(proposta.texto, pesquisa.retornos_de_fonte)}

    def publicar(estado: EstadoDaCoordenacao) -> EstadoDaCoordenacao:
        return {"resposta": estado["parecer"].resposta}

    pesquisador = StateGraph(EstadoDaCoordenacao, context_schema=ServicosDaCoordenacao)
    pesquisador.add_node("consultar_fontes", pesquisar)
    pesquisador.add_edge(START, "consultar_fontes")
    pesquisador.add_edge("consultar_fontes", END)

    verificador = StateGraph(EstadoDaCoordenacao, context_schema=ServicosDaCoordenacao)
    verificador.add_node("avaliar_proposta", verificar)
    verificador.add_edge(START, "avaliar_proposta")
    verificador.add_edge("avaliar_proposta", END)

    supervisor = StateGraph(EstadoDaCoordenacao, context_schema=ServicosDaCoordenacao)
    supervisor.add_node("pesquisador", pesquisador.compile())
    supervisor.add_node("compor_resposta", compor)
    supervisor.add_node("verificador", verificador.compile())
    supervisor.add_node("publicar_resposta", publicar)
    supervisor.add_conditional_edges(START, destino)
    supervisor.add_edge("pesquisador", "compor_resposta")
    supervisor.add_edge("compor_resposta", "verificador")
    supervisor.add_edge("verificador", "publicar_resposta")
    supervisor.add_edge("publicar_resposta", END)
    return supervisor.compile(name="supervisor_documental")
