"""Fronteira tipada para delegar a agentes especializados pelo grafo pai."""

from collections.abc import Callable
from typing import Generic, TypeVar

from langsmith import traceable
from pydantic import BaseModel

Entrada = TypeVar("Entrada", bound=BaseModel)
Saida = TypeVar("Saida", bound=BaseModel)


class AgentTool(Generic[Entrada, Saida]):
    """Valida entrada e retorno, mantendo a execução privada no especialista."""

    def __init__(
        self,
        nome: str,
        entrada: type[Entrada],
        saida: type[Saida],
        executar: Callable[[Entrada], Saida],
    ) -> None:
        self._entrada = entrada
        self._saida = saida
        self._executar = traceable(
            executar, name=nome, run_type="tool",
            process_inputs=lambda _: {}, process_outputs=lambda _: {},
        )

    def invoke(self, entrada: Entrada | dict) -> Saida:
        validada = self._entrada.model_validate(entrada)
        return self._saida.model_validate(self._executar(validada))
