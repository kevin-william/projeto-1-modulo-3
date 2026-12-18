"""Callback estruturado para rastrear eventos de LLM, ferramentas, latencia e falhas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import logging
import re
import threading
import time
from typing import Any, Callable, Literal
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from pydantic import BaseModel, Field

PADROES_DE_SEGREDOS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"""["'](?:[\w-]+[_-])?(?:api[_-]?key|token|secret|senha|authorization)["']\s*:\s*"""
        r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,}\]]+)""",
        flags=re.IGNORECASE,
    ),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", flags=re.IGNORECASE),
    re.compile(r"\b(?:sk|lsv2_pt|lsv2_sk|ls__)_[A-Za-z0-9_\-]{6,}\b"),
    re.compile(
        r"(?:api[_-]?key|token|secret|senha|authorization)\s*[:=]\s*['\"]?[^\s'\",;]+",
        flags=re.IGNORECASE,
    ),
)

registrador_padrao = logging.getLogger("agente_bulas.observabilidade")


def sanitizar_texto_de_evento(
    texto: str,
    segredos_adicionais: tuple[str, ...] = (),
    limite_de_caracteres: int | None = 240,
) -> str:
    """Remove segredos conhecidos e limita o tamanho do texto registrado em logs."""
    texto_sanitizado = str(texto)
    for segredo in segredos_adicionais:
        if segredo and segredo.strip():
            texto_sanitizado = texto_sanitizado.replace(segredo, "[SEGREDO_OCULTADO]")
    for padrao in PADROES_DE_SEGREDOS:
        texto_sanitizado = padrao.sub("[SEGREDO_OCULTADO]", texto_sanitizado)
    # Caminhos absolutos podem identificar a máquina; nao alterar URLs públicas.
    texto_sanitizado = re.sub(r"(?i)\b[a-z]:[\\/][^\s\"'|]+", "[CAMINHO_OCULTADO]", texto_sanitizado)
    texto_sanitizado = re.sub(r"(?<![\w:/])/(?:[^\s/\"'|]+/)+[^\s\"'|]*", "[CAMINHO_OCULTADO]", texto_sanitizado)
    texto_limpo = " ".join(texto_sanitizado.split())
    if limite_de_caracteres is not None and len(texto_limpo) > limite_de_caracteres:
        return texto_limpo[:limite_de_caracteres] + "..."
    return texto_limpo


class EventoDeExecucao(BaseModel):
    """Registro sanitizado de um evento ocorrido durante a execucao do agente."""

    identificador_da_sessao: str
    identificador_da_execucao: str
    tipo_do_evento: str
    nome_do_componente: str = ""
    latencia_em_milissegundos: float | None = Field(default=None, ge=0.0)
    tipo_de_falha: str = ""
    detalhe_sanitizado: str = ""


class EtapaDeProgresso(str, Enum):
    """Etapas reais do ciclo de vida de um turno no orquestrador."""

    PREPARACAO_CONTEXTO = "preparacao_contexto"
    EXECUCAO_AGENTE = "execucao_agente"
    COORDENACAO = "coordenacao"
    REVISAO = "revisao"
    GUARDRAIL = "guardrail"
    CONSULTA_FONTE = "consulta_fonte"
    VERIFICACAO = "verificacao"
    PERSISTENCIA = "persistencia"


class EstadoDeProgresso(str, Enum):
    """Estado de uma etapa de progresso em execucao."""

    INICIO = "inicio"
    CONCLUSAO = "conclusao"
    FALHA = "falha"


class EventoDeProgresso(BaseModel):
    """Evento de progresso independente de interface, sem dados pessoais ou segredos."""

    identificador_do_perfil: str
    identificador_da_sessao: str
    identificador_do_turno: str
    etapa: EtapaDeProgresso
    estado: EstadoDeProgresso
    horario_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    componente: str = ""
    mensagem_curta: str = ""


class EventoDeCache(BaseModel):
    """Registro observavel de hit/miss/gravacao em cache, sem dados privados ou segredos."""

    nivel: Literal["nivel_1_nli", "nivel_2_indice", "nivel_3_analise"]
    resultado: Literal["hit", "miss", "invalidado", "expirado", "gravado", "ignorado"]
    proveniencia: str = ""
    modo: str = ""
    horario_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RastreadorDeCache:
    """Coletor thread-safe de metricas de acerto/erro dos tres niveis de cache."""

    def __init__(self) -> None:
        self._trava = threading.Lock()
        self._eventos: list[EventoDeCache] = []

    @property
    def eventos(self) -> list[EventoDeCache]:
        with self._trava:
            return list(self._eventos)

    def registrar(
        self,
        nivel: Literal["nivel_1_nli", "nivel_2_indice", "nivel_3_analise"],
        resultado: Literal["hit", "miss", "invalidado", "expirado", "gravado", "ignorado"],
        proveniencia: str = "",
        modo: str = "",
    ) -> None:
        evento = EventoDeCache(
            nivel=nivel,
            resultado=resultado,
            proveniencia=proveniencia,
            modo=modo,
        )
        with self._trava:
            self._eventos.append(evento)

    def resumo_de_metricas(self) -> dict[str, dict[str, int]]:
        resumo: dict[str, dict[str, int]] = {}
        with self._trava:
            for evento in self._eventos:
                contadores = resumo.setdefault(evento.nivel, {})
                contadores[evento.resultado] = contadores.get(evento.resultado, 0) + 1
        return resumo


ObservadorDeProgresso = Callable[[EventoDeProgresso], None]


class AdaptadorCallbackDeProgresso(BaseCallbackHandler):
    """Traduz callbacks reais de ferramentas em `EventoDeProgresso` sem dados pessoais."""

    def __init__(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        observador: ObservadorDeProgresso,
    ) -> None:
        super().__init__()
        self._perfil = identificador_do_perfil
        self._sessao = identificador_da_sessao
        self._turno = identificador_do_turno
        self._observador = observador
        self._nomes_por_execucao: dict[str, str] = {}

    def _emitir(
        self, estado: EstadoDeProgresso, componente: str, mensagem_curta: str
    ) -> None:
        self._observador(
            EventoDeProgresso(
                identificador_do_perfil=self._perfil,
                identificador_da_sessao=self._sessao,
                identificador_do_turno=self._turno,
                etapa=EtapaDeProgresso.CONSULTA_FONTE,
                estado=estado,
                componente=componente,
                mensagem_curta=mensagem_curta,
            )
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        nome = str(serialized.get("name") or kwargs.get("name") or "ferramenta")
        self._nomes_por_execucao[str(run_id)] = nome
        self._emitir(
            EstadoDeProgresso.INICIO,
            componente=nome,
            mensagem_curta=f"Consultando fonte: {nome}",
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        nome = self._nomes_por_execucao.pop(
            str(run_id), str(kwargs.get("name") or "ferramenta")
        )
        self._emitir(
            EstadoDeProgresso.CONCLUSAO,
            componente=nome,
            mensagem_curta=f"Consulta concluída: {nome}",
        )

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        nome = self._nomes_por_execucao.pop(
            str(run_id), str(kwargs.get("name") or "ferramenta")
        )
        self._emitir(
            EstadoDeProgresso.FALHA,
            componente=nome,
            mensagem_curta=f"Falha ao consultar fonte: {nome}",
        )


class RegistradorDeExecucaoDoAgente(BaseCallbackHandler):
    """`BaseCallbackHandler` que registra inicio, fim, ferramenta, latencia e falhas."""

    def __init__(
        self,
        identificador_da_sessao: str = "sessao_padrao",
        segredos_a_ocultar: tuple[str, ...] = (),
        logger_destino: logging.Logger | None = None,
    ) -> None:
        super().__init__()
        self.identificador_da_sessao = identificador_da_sessao
        self._segredos_a_ocultar = segredos_a_ocultar
        self._logger = logger_destino or registrador_padrao
        self._instantes_de_inicio: dict[str, float] = {}
        self.eventos: list[EventoDeExecucao] = []

    def _registrar(self, evento: EventoDeExecucao) -> None:
        self.eventos.append(evento)
        self._logger.info(
            "sessao=%s execucao=%s tipo=%s componente=%s latencia_ms=%s falha=%s detalhe=%s",
            evento.identificador_da_sessao,
            evento.identificador_da_execucao,
            evento.tipo_do_evento,
            evento.nome_do_componente,
            evento.latencia_em_milissegundos,
            evento.tipo_de_falha or "nenhuma",
            evento.detalhe_sanitizado,
        )

    def _calcular_latencia_ms(self, run_id: UUID) -> float | None:
        inicio = self._instantes_de_inicio.pop(str(run_id), None)
        if inicio is None:
            return None
        return round((time.perf_counter() - inicio) * 1000.0, 2)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._instantes_de_inicio[str(run_id)] = time.perf_counter()
        nome = str(serialized.get("name") or serialized.get("id", ["modelo"])[-1])
        resumo = sanitizar_texto_de_evento(
            f"{len(prompts)} prompt(s) enviado(s)", self._segredos_a_ocultar
        )
        self._registrar(
            EventoDeExecucao(
                identificador_da_sessao=self.identificador_da_sessao,
                identificador_da_execucao=str(run_id),
                tipo_do_evento="modelo_inicio",
                nome_do_componente=nome,
                detalhe_sanitizado=resumo,
            )
        )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        latencia = self._calcular_latencia_ms(run_id)
        self._registrar(
            EventoDeExecucao(
                identificador_da_sessao=self.identificador_da_sessao,
                identificador_da_execucao=str(run_id),
                tipo_do_evento="modelo_fim",
                nome_do_componente="modelo_de_linguagem",
                latencia_em_milissegundos=latencia,
                detalhe_sanitizado=f"{len(response.generations)} geracao(oes)",
            )
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        latencia = self._calcular_latencia_ms(run_id)
        self._registrar(
            EventoDeExecucao(
                identificador_da_sessao=self.identificador_da_sessao,
                identificador_da_execucao=str(run_id),
                tipo_do_evento="modelo_erro",
                nome_do_componente="modelo_de_linguagem",
                latencia_em_milissegundos=latencia,
                tipo_de_falha=type(error).__name__,
                detalhe_sanitizado=sanitizar_texto_de_evento(str(error), self._segredos_a_ocultar),
            )
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._instantes_de_inicio[str(run_id)] = time.perf_counter()
        nome = str(serialized.get("name") or "ferramenta")
        self._registrar(
            EventoDeExecucao(
                identificador_da_sessao=self.identificador_da_sessao,
                identificador_da_execucao=str(run_id),
                tipo_do_evento="ferramenta_inicio",
                nome_do_componente=nome,
                detalhe_sanitizado=sanitizar_texto_de_evento(input_str, self._segredos_a_ocultar),
            )
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        latencia = self._calcular_latencia_ms(run_id)
        self._registrar(
            EventoDeExecucao(
                identificador_da_sessao=self.identificador_da_sessao,
                identificador_da_execucao=str(run_id),
                tipo_do_evento="ferramenta_fim",
                nome_do_componente=str(kwargs.get("name") or "ferramenta"),
                latencia_em_milissegundos=latencia,
                detalhe_sanitizado=sanitizar_texto_de_evento(str(output), self._segredos_a_ocultar),
            )
        )

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        latencia = self._calcular_latencia_ms(run_id)
        self._registrar(
            EventoDeExecucao(
                identificador_da_sessao=self.identificador_da_sessao,
                identificador_da_execucao=str(run_id),
                tipo_do_evento="ferramenta_erro",
                nome_do_componente=str(kwargs.get("name") or "ferramenta"),
                latencia_em_milissegundos=latencia,
                tipo_de_falha=type(error).__name__,
                detalhe_sanitizado=sanitizar_texto_de_evento(str(error), self._segredos_a_ocultar),
            )
        )
