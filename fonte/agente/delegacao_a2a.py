"""Delegação de pesquisa por A2A JSON-RPC em um transporte ASGI interno."""

import asyncio
from collections.abc import Callable
from typing import TypeVar

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, get_message_text, new_task_from_user_message, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Part, Role, SendMessageRequest,
    TaskState, UnsupportedOperationError,
)
from pydantic import BaseModel
from starlette.applications import Starlette

_URL = "http://pesquisador.a2a.internal"
_HABILIDADE = "pesquisa-documental-de-bulas"
_Artefato = TypeVar("_Artefato", bound=BaseModel)


class RegistroDaDelegacaoA2A(BaseModel):
    identificador_da_tarefa: str
    identificador_do_contexto: str
    habilidade: str
    estados: list[str]
    identificador_do_artefato: str = ""


class FalhaDeDelegacaoA2A(RuntimeError):
    def __init__(self, registro: RegistroDaDelegacaoA2A) -> None:
        super().__init__("A tarefa A2A não produziu um artefato concluído.")
        self.registro = registro


def criar_cartao_do_pesquisador() -> AgentCard:
    return AgentCard(
        name="Pesquisador documental",
        description="Busca bulas no escopo enviado pelo supervisor.",
        version="1.0.0",
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=True),
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url=_URL, protocol_version="1.0")
        ],
        skills=[
            AgentSkill(
                id=_HABILIDADE,
                name="Pesquisar bulas",
                description="Devolve minuta, fontes e referências para verificação.",
                tags=["bulas", "pesquisa-documental"],
            ),
            AgentSkill(
                id="consulta-catalogo-sqlite", name="Consultar catálogo",
                description="Consulta o catálogo local com operação somente leitura.", tags=["sqlite"],
            ),
            AgentSkill(
                id="consulta-regulatoria-openfda", name="Consultar openFDA",
                description="Pesquisa a fonte regulatória openFDA.", tags=["openfda"],
            ),
        ],
    )


class _ExecutorDePesquisa(AgentExecutor):
    def __init__(self, consulta: BaseModel, pesquisar: Callable[[], BaseModel], habilidade: str) -> None:
        self._consulta = consulta
        self._pesquisar = pesquisar
        self._habilidade = habilidade
        self._trava = asyncio.Lock()
        self._artefato: str | None = None
        self._falhou = False

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(TaskState.TASK_STATE_WORKING)
        texto = get_message_text(context.message)
        try:
            if dict(context.message.metadata).get("habilidade") != self._habilidade:
                raise ValueError("A mensagem não seleciona a capacidade delegada.")
            if type(self._consulta).model_validate_json(texto) != self._consulta:
                raise ValueError("Tarefa fora do escopo da delegação.")
            async with self._trava:
                if self._artefato is None and not self._falhou:
                    try:
                        resultado = await asyncio.to_thread(self._pesquisar)
                        self._artefato = resultado.model_dump_json()
                    except Exception:
                        self._falhou = True
                        raise
                if self._artefato is None:
                    raise RuntimeError("Pesquisa indisponível.")
                artefato = self._artefato
        except Exception:
            await updater.update_status(
                TaskState.TASK_STATE_FAILED, message=new_text_message("Pesquisa documental indisponível.")
            )
            return
        await updater.add_artifact([Part(text=artefato, media_type="application/json")])
        await updater.update_status(TaskState.TASK_STATE_COMPLETED)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError("Cancelamento da pesquisa interna indisponível.")


async def delegar_por_a2a(
    tarefa: BaseModel, pesquisar: Callable[[], _Artefato], tipo_do_artefato: type[_Artefato],
    *, habilidade: str = _HABILIDADE,
) -> tuple[_Artefato, RegistroDaDelegacaoA2A]:
    cartao = criar_cartao_do_pesquisador()
    handler = DefaultRequestHandler(
        agent_executor=_ExecutorDePesquisa(tarefa, pesquisar, habilidade),
        task_store=InMemoryTaskStore(),
        agent_card=cartao,
    )
    app = Starlette(routes=[
        *create_agent_card_routes(cartao),
        *create_jsonrpc_routes(handler, "/"),
    ])
    registro = RegistroDaDelegacaoA2A(
        identificador_da_tarefa="", identificador_do_contexto="", habilidade=habilidade, estados=[],
    )
    artefato = None
    async with asyncio.timeout(90), httpx.AsyncClient(transport=httpx.ASGITransport(app)) as http:
        descoberto = await A2ACardResolver(http, _URL).get_agent_card()
        if habilidade not in {skill.id for skill in descoberto.skills}:
            raise ValueError("O cartão do especialista não anuncia a capacidade selecionada.")
        cliente = await create_client(descoberto, client_config=ClientConfig(httpx_client=http))
        mensagem = new_text_message(tarefa.model_dump_json(), role=Role.ROLE_USER)
        mensagem.parts[0].media_type = "application/json"
        mensagem.metadata.update({"habilidade": habilidade})
        try:
            async for evento in cliente.send_message(SendMessageRequest(message=mensagem)):
                if evento.HasField("task"):
                    registro.identificador_da_tarefa = evento.task.id
                    registro.identificador_do_contexto = evento.task.context_id
                    registro.estados.append(TaskState.Name(evento.task.status.state))
                elif evento.HasField("status_update"):
                    registro.estados.append(TaskState.Name(evento.status_update.status.state))
                elif evento.HasField("artifact_update"):
                    artefato = evento.artifact_update.artifact
        finally:
            await cliente.close()
    if artefato is None or registro.estados[-1:] != ["TASK_STATE_COMPLETED"]:
        raise FalhaDeDelegacaoA2A(registro)
    registro.identificador_do_artefato = artefato.artifact_id
    return tipo_do_artefato.model_validate_json(get_artifact_text(artefato)), registro
