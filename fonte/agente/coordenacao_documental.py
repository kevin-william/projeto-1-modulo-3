"""Supervisor e subgrafos com contratos explícitos de cooperação."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from datetime import datetime, timezone
from typing import Literal, TypedDict

from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from fonte.agente.agent_tool import AgentTool
from fonte.configuracao.contratos_de_dominio import (
    DecisaoDeRevisao, EvidenciaDocumental, OrigemDaEvidencia, ResultadoDeConsultaDeFonte,
)
from fonte.agente.delegacao_a2a import FalhaDeDelegacaoA2A, RegistroDaDelegacaoA2A, delegar_por_a2a
from fonte.agente.roteamento_documental import DecisaoDeRoteamento, DestinoDocumental, rotear_consulta
from fonte.verificacao.auditoria_de_instrucoes import (
    ConsensoDePublicacao, EntradaDoAuditor, VotoDeAgente, executar_auditoria, formar_consenso,
)


class TarefaDocumental(BaseModel):
    identificador: str
    consulta: str
    pares: list[tuple[str, str]] | None = None


class ArtefatoDePesquisa(BaseModel):
    minuta: str
    retornos_de_fonte: list[ToolMessage] = Field(default_factory=list)
    referencias: list[str] = Field(default_factory=list)
    indisponivel: bool = False
    identificador_da_tarefa: str = ""
    fontes_preparadas: set[str] = Field(default_factory=set)


class PropostaDeResposta(BaseModel):
    texto: str
    referencias: list[str] = Field(default_factory=list)


class ParecerDocumental(BaseModel):
    resposta: str
    aprovado: bool
    origem: str
    evidencias: list[EvidenciaDocumental] = Field(default_factory=list)
    requer_revisao: bool = False


class EntradaDoVerificador(BaseModel):
    proposta: PropostaDeResposta
    pesquisa: ArtefatoDePesquisa


class EventoDaCoordenacao(StrEnum):
    DELEGACAO = "delegacao"
    RETORNO = "retorno"
    COMPOSICAO = "composicao"


class EstadoDaCoordenacao(TypedDict, total=False):
    tarefa: TarefaDocumental
    pesquisa: ArtefatoDePesquisa
    proposta: PropostaDeResposta
    parecer: ParecerDocumental
    resposta: str
    delegacao_a2a: RegistroDaDelegacaoA2A
    consulta_original: str
    listagem_do_perfil: str
    decisao_humana: dict[str, str] | None
    trajetoria_observada: list[str]
    solicitar_revisao: bool
    rota: DecisaoDeRoteamento
    voto_do_auditor: VotoDeAgente
    consenso: ConsensoDePublicacao


@dataclass(frozen=True)
class ServicosDaCoordenacao:
    pesquisar: Callable[[], tuple[str, list[ToolMessage]]] | None = None
    verificar: Callable[[str, list[ToolMessage]], ParecerDocumental] | None = None
    usar_a2a: bool = False
    verificar_edicao: Callable[[str, list[EvidenciaDocumental]], ParecerDocumental] | None = None
    referencias_preparadas: tuple[str, ...] = ()


def serializador_documental() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=[
        TarefaDocumental, ArtefatoDePesquisa, PropostaDeResposta, ParecerDocumental,
        RegistroDaDelegacaoA2A, EvidenciaDocumental, OrigemDaEvidencia,
        DecisaoDeRoteamento, VotoDeAgente, ConsensoDePublicacao,
    ])


def construir_coordenacao_documental(checkpointer: BaseCheckpointSaver | None = None):
    """Compila supervisor hierárquico, pesquisador e verificador documental."""
    def pesquisar(
        estado: EstadoDaCoordenacao, runtime: Runtime[ServicosDaCoordenacao],
    ) -> EstadoDaCoordenacao:
        get_stream_writer()(EventoDaCoordenacao.DELEGACAO)

        def consultar(tarefa: TarefaDocumental) -> ArtefatoDePesquisa:
            assert runtime.context.pesquisar is not None
            minuta, retornos = runtime.context.pesquisar()
            referencias = list(runtime.context.referencias_preparadas)
            for mensagem in retornos:
                try:
                    fonte = ResultadoDeConsultaDeFonte.model_validate_json(mensagem.content)
                except (TypeError, ValueError):
                    continue
                referencias.extend(evidencia.referencia for evidencia in fonte.evidencias)
            return ArtefatoDePesquisa(
                minuta=minuta, retornos_de_fonte=retornos, referencias=list(dict.fromkeys(referencias)),
                identificador_da_tarefa=tarefa.identificador,
                fontes_preparadas={"buscar_trechos_de_bulas"} if runtime.context.referencias_preparadas else set(),
            )

        ferramenta = AgentTool("pesquisador_documental", TarefaDocumental, ArtefatoDePesquisa, consultar)
        tarefa = estado["tarefa"]
        if runtime.context.usar_a2a:
            try:
                artefato, registro = asyncio.run(
                    delegar_por_a2a(
                        tarefa, lambda: ferramenta.invoke(tarefa), ArtefatoDePesquisa,
                        habilidade=estado["rota"].capacidade,
                    )
                )
            except FalhaDeDelegacaoA2A as erro:
                artefato = ArtefatoDePesquisa(minuta="", indisponivel=True, identificador_da_tarefa=tarefa.identificador)
                registro = erro.registro
            if artefato.identificador_da_tarefa != tarefa.identificador:
                raise ValueError("O artefato retornado não pertence à tarefa delegada.")
            get_stream_writer()(EventoDaCoordenacao.RETORNO)
            return {"pesquisa": artefato, "delegacao_a2a": registro}
        artefato = ferramenta.invoke(tarefa)
        get_stream_writer()(EventoDaCoordenacao.RETORNO)
        return {"pesquisa": artefato}

    def decidir_rota(estado: EstadoDaCoordenacao) -> EstadoDaCoordenacao:
        tarefa = estado["tarefa"]
        return {"rota": rotear_consulta(tarefa.consulta, tarefa.pares)}

    def destino(estado: EstadoDaCoordenacao) -> DestinoDocumental:
        return estado["rota"].destino

    def compor(estado: EstadoDaCoordenacao) -> EstadoDaCoordenacao:
        pesquisa = estado["pesquisa"]
        get_stream_writer()(EventoDaCoordenacao.COMPOSICAO)
        return {"proposta": PropostaDeResposta(texto=pesquisa.minuta, referencias=pesquisa.referencias)}

    def verificar(
        estado: EstadoDaCoordenacao, runtime: Runtime[ServicosDaCoordenacao],
    ) -> EstadoDaCoordenacao:
        proposta = estado.get("proposta") or PropostaDeResposta(texto="")
        pesquisa = estado.get("pesquisa") or ArtefatoDePesquisa(minuta="")
        if pesquisa.indisponivel:
            return {"parecer": ParecerDocumental(
                resposta="Limitação: o pesquisador documental está indisponível.",
                aprovado=False,
                origem="",
            )}
        assert runtime.context.verificar is not None

        def emitir_parecer(entrada: EntradaDoVerificador) -> ParecerDocumental:
            return runtime.context.verificar(entrada.proposta.texto, entrada.pesquisa.retornos_de_fonte)

        ferramenta = AgentTool("verificador_documental", EntradaDoVerificador, ParecerDocumental, emitir_parecer)
        return {"parecer": ferramenta.invoke(EntradaDoVerificador(proposta=proposta, pesquisa=pesquisa))}

    def definir_publicacao(estado: EstadoDaCoordenacao) -> Literal["revisar", "publicar_resposta"]:
        if checkpointer is not None and (estado["parecer"].requer_revisao or estado.get("solicitar_revisao")):
            return "revisar"
        return "publicar_resposta"

    def auditar(estado: EstadoDaCoordenacao) -> EstadoDaCoordenacao:
        proposta = estado.get("proposta") or PropostaDeResposta(texto="")
        pesquisa = estado.get("pesquisa") or ArtefatoDePesquisa(minuta="")
        ferramenta = AgentTool("auditor_de_instrucoes", EntradaDoAuditor, VotoDeAgente, executar_auditoria)
        return {"voto_do_auditor": ferramenta.invoke(EntradaDoAuditor(
            consulta=estado["tarefa"].consulta, proposta=proposta.texto,
            ferramentas={m.name for m in pesquisa.retornos_de_fonte if m.name} | pesquisa.fontes_preparadas,
            referencias=proposta.referencias,
        ))}

    def consenso(estado: EstadoDaCoordenacao) -> EstadoDaCoordenacao:
        parecer = estado["parecer"]
        voto_factual = VotoDeAgente(
            agente="verificador", aprova=parecer.aprovado,
            motivos=["As fontes sustentaram a proposta."] if parecer.aprovado else [parecer.resposta],
        )
        resultado = formar_consenso(voto_factual, estado["voto_do_auditor"])
        if parecer.aprovado and not resultado.aprovado:
            parecer = parecer.model_copy(update={
                "resposta": "Limitação: a auditoria identificou uma divergência nas instruções da consulta.",
                "aprovado": False,
                "origem": "",
                "requer_revisao": True,
            })
        return {"parecer": parecer, "consenso": resultado}

    def revisar(
        estado: EstadoDaCoordenacao, runtime: Runtime[ServicosDaCoordenacao],
    ) -> EstadoDaCoordenacao:
        parecer = estado["parecer"]
        proposta = estado.get("proposta")
        retomada = interrupt({
            "turno": estado["tarefa"].identificador,
            "proposta": proposta.texto if proposta else "",
            "motivo": parecer.resposta if parecer.requer_revisao else "Foi solicitada revisão antes da publicação.",
            "referencias": list(dict.fromkeys(e.referencia for e in parecer.evidencias)),
        })
        decisao = DecisaoDeRevisao.model_validate(retomada["decisao"])
        if decisao.acao == "rejeitar":
            parecer = ParecerDocumental(
                resposta="Limitação: a proposta foi rejeitada na revisão humana.",
                aprovado=False, origem="", evidencias=parecer.evidencias,
            )
        elif decisao.acao == "editar":
            assert runtime.context is not None and runtime.context.verificar_edicao is not None
            parecer = runtime.context.verificar_edicao(decisao.texto_editado, parecer.evidencias)
        return {
            "parecer": parecer,
            "decisao_humana": {
                "acao": decisao.acao,
                "identificador": retomada["identificador"],
                "revisor": decisao.revisor,
                "justificativa": decisao.justificativa,
                "horario_utc": datetime.now(timezone.utc).isoformat(),
            },
        }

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
    supervisor.add_node("rotear", decidir_rota)
    for especialista in ("pesquisador", "pesquisador_catalogo", "pesquisador_regulatorio"):
        supervisor.add_node(especialista, pesquisador.compile(name=especialista))
        supervisor.add_edge(especialista, "compor_resposta")
    supervisor.add_node("compor_resposta", compor)
    supervisor.add_node("verificador", verificador.compile())
    supervisor.add_node("auditor", auditar)
    supervisor.add_node("consenso", consenso)
    supervisor.add_node("revisar", revisar)
    supervisor.add_node("publicar_resposta", publicar)
    supervisor.add_edge(START, "rotear")
    supervisor.add_conditional_edges("rotear", destino)
    supervisor.add_edge("compor_resposta", "verificador")
    supervisor.add_edge("verificador", "auditor")
    supervisor.add_edge("auditor", "consenso")
    supervisor.add_conditional_edges("consenso", definir_publicacao)
    supervisor.add_edge("revisar", "publicar_resposta")
    supervisor.add_edge("publicar_resposta", END)
    return supervisor.compile(checkpointer=checkpointer, name="supervisor_documental")
