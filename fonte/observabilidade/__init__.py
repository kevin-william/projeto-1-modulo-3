"""Observabilidade estruturada e callbacks de auditoria sem exposicao de segredos."""

from fonte.observabilidade.registrador_de_execucao import (
    EventoDeExecucao,
    RegistradorDeExecucaoDoAgente,
    sanitizar_texto_de_evento,
)

__all__ = [
    "EventoDeExecucao",
    "RegistradorDeExecucaoDoAgente",
    "sanitizar_texto_de_evento",
]
