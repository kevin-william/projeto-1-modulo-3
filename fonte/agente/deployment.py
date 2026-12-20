"""Entrada do Agent Server para consultas documentais com perfis sintéticos."""

import os
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Literal, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langsmith import traceable
from pydantic import BaseModel, Field

from aplicacao_streamlit import (
    montar_contexto_da_interface,
    obter_endereco_do_protocolo_interno,
)
from fonte.agente.coordenacao_documental import EstadoDaCoordenacao
from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    carregar_configuracao_do_sistema,
    converter_texto_para_booleano,
)
from fonte.configuracao.contratos_de_dominio import EstadoDaRevisao, RespostaDaConsulta
from fonte.ferramentas.servico_interno_protocolo import ClienteHttpProtocoloInterno
from fonte.verificacao.verificador_factual import (
    InferenciaPorModelo,
    construir_estrategia_nli_real,
)

_TRAVA_NLI_WORKER = threading.Lock()
_CACHE_NLI_WORKER: dict[tuple[str, str, str], InferenciaPorModelo] = {}


def download_nli_remoto_autorizado() -> bool:
    """Autoriza download automatico NLI apenas quando habilitado explicitamente no runtime."""
    return converter_texto_para_booleano(
        os.getenv("PERMITIR_DOWNLOAD_MODELO_NLI", "false"),
        valor_padrao=False,
    )


def limpar_cache_nli_do_worker() -> None:
    """Limpa a estrategia NLI em memoria do worker (util em testes)."""
    with _TRAVA_NLI_WORKER:
        _CACHE_NLI_WORKER.clear()


def obter_ou_carregar_estrategia_nli_do_worker(
    configuracao: ConfiguracaoDoSistema,
    *,
    permitir_download: bool | None = None,
    carregador_tokenizador: Callable[..., Any] | None = None,
    carregador_modelo: Callable[..., Any] | None = None,
) -> InferenciaPorModelo:
    """Reutiliza pesos/tokenizador NLI por identidade (nome, revisao, cache) no worker.

    Falhas de carregamento nao ficam presas em cache, permitindo nova tentativa.
    """
    chave = (
        configuracao.nome_do_modelo_de_inferencia_natural,
        configuracao.revisao_do_modelo_de_inferencia_natural,
        str(configuracao.diretorio_de_cache_de_modelos),
    )
    pode_baixar = (
        download_nli_remoto_autorizado() if permitir_download is None else permitir_download
    )
    with _TRAVA_NLI_WORKER:
        existente = _CACHE_NLI_WORKER.get(chave)
        if existente is not None:
            return existente
        estrategia = construir_estrategia_nli_real(
            configuracao,
            permitir_download=pode_baixar,
            carregador_tokenizador=carregador_tokenizador,
            carregador_modelo=carregador_modelo,
        )
        try:
            estrategia._carregar_modelo_local()
        except BaseException:
            _CACHE_NLI_WORKER.pop(chave, None)
            raise
        _CACHE_NLI_WORKER[chave] = estrategia
        return estrategia


class EntradaDaConsulta(BaseModel):
    consulta: str = Field(min_length=1, max_length=2500)
    solicitar_revisao: bool = False


class DecisaoDePublicacao(BaseModel):
    acao: Literal["aprovar", "rejeitar"]
    justificativa: str = Field(min_length=1, max_length=1000)


class EstadoDaConsultaServidor(TypedDict, total=False):
    consulta: str
    solicitar_revisao: bool
    revisar: bool
    turno: str
    tarefa_a2a: str | None
    proposta: dict
    resposta: dict | None
    decisao: dict | None


@traceable(name="consulta_documental_sintetica", process_inputs=lambda _: {})
def _consultar(entrada: EntradaDaConsulta, turno: str) -> tuple[RespostaDaConsulta, EstadoDaCoordenacao]:
    estados: list[EstadoDaCoordenacao] = []
    config = carregar_configuracao_do_sistema()
    # O worker do Agent Server reutiliza um unico servidor de protocolo em porta efemera.
    endereco_protocolo = obter_endereco_do_protocolo_interno(porta=0)
    cliente_protocolo = ClienteHttpProtocoloInterno(endereco_base=endereco_protocolo)
    with TemporaryDirectory(prefix="langgraph_documental_") as temporario:
        contexto = montar_contexto_da_interface(
            config.model_copy(update={"caminho_do_banco_de_dados_sqlite": Path(temporario) / "turno.sqlite3"}),
            persistencia_local_do_grafo=False,
            cliente_protocolo_interno=cliente_protocolo,
        )
        try:
            resposta = contexto.orquestrador.conversar_estruturado(
                "perfil_sintetico_ana", "agent-server", turno, entrada.consulta.strip(),
                observador_de_coordenacao=estados.append,
            )
        finally:
            contexto.fechar()
    return resposta, estados[0] if estados else {}


def _executar(estado: EstadoDaConsultaServidor) -> EstadoDaConsultaServidor:
    entrada = EntradaDaConsulta(consulta=estado["consulta"], solicitar_revisao=estado.get("solicitar_revisao", False))
    turno = uuid4().hex
    resposta, coordenacao = _consultar(entrada, turno)
    parecer = coordenacao.get("parecer")
    a2a = coordenacao.get("delegacao_a2a")
    return {
        "turno": turno,
        "proposta": resposta.model_dump(mode="json"),
        "resposta": None,
        "decisao": None,
        "solicitar_revisao": False,
        "tarefa_a2a": a2a.identificador_da_tarefa if a2a else None,
        "revisar": entrada.solicitar_revisao or bool(parecer and parecer.requer_revisao),
    }


def _encaminhar(estado: EstadoDaConsultaServidor) -> Literal["autorizar", "publicar"]:
    return "autorizar" if estado["revisar"] else "publicar"


def _autorizar(estado: EstadoDaConsultaServidor) -> EstadoDaConsultaServidor:
    decisao = DecisaoDePublicacao.model_validate(interrupt({
        "turno": estado["turno"],
        "mensagem": "Confirme se a resposta documental pode ser publicada.",
        "resposta_proposta": estado["proposta"],
    }))
    if decisao.acao == "rejeitar":
        resposta = RespostaDaConsulta(
            texto="Limitação: a publicação foi rejeitada na revisão humana.",
            verificada=False,
            estado_da_revisao=EstadoDaRevisao.REJEITADA,
        )
    else:
        resposta = RespostaDaConsulta.model_validate(estado["proposta"])
        resposta.estado_da_revisao = EstadoDaRevisao.APROVADA
    return {"proposta": resposta.model_dump(mode="json"), "decisao": decisao.model_dump(mode="json")}


def _publicar(estado: EstadoDaConsultaServidor) -> EstadoDaConsultaServidor:
    return {"resposta": estado["proposta"]}


builder = StateGraph(EstadoDaConsultaServidor)
builder.add_node("consulta_documental", _executar)
builder.add_node("autorizar", _autorizar)
builder.add_node("publicar", _publicar)
builder.add_edge(START, "consulta_documental")
builder.add_conditional_edges("consulta_documental", _encaminhar)
builder.add_edge("autorizar", "publicar")
builder.add_edge("publicar", END)
grafo = builder.compile(name="supervisor_documental")
