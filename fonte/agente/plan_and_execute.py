"""Planejamento explícito de consultas documentais compostas."""

from collections.abc import Callable
import re
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fonte.memoria.reconhecedor_de_intencao import ReconhecedorDeIntencao


class SubtarefaDocumental(BaseModel):
    identificador: int
    consulta: str


class ResultadoDaSubtarefa(BaseModel):
    tarefa: SubtarefaDocumental
    tentativa: int
    resposta: str
    aprovado: bool
    fonte_indisponivel: bool = False
    ferramentas: list[str]
    referencias: list[str]


class EstadoDoPlano(TypedDict, total=False):
    consulta: str
    plano: list[SubtarefaDocumental]
    resultados: list[ResultadoDaSubtarefa]
    indice: int
    tentativa: int
    resposta: str


def decompor_consulta(consulta: str) -> list[str]:
    partes = ReconhecedorDeIntencao().reconhecer(consulta).subperguntas_decompostas
    if partes:
        return partes
    encontro = re.fullmatch(
        r"(.+?\bintera(?:ção|cao) de )(.+)", consulta.strip(), flags=re.IGNORECASE
    )
    if encontro:
        prefixo, escopo = encontro.groups()
        pares = re.split(r"\s+e de\s+(?=[^.;?!]+\scom\s)", escopo, flags=re.IGNORECASE)
        if len(pares) > 1:
            return [prefixo + par for par in pares]
    return [consulta]


def construir_plan_and_execute(
    executar_subtarefa: Callable[[SubtarefaDocumental, int], ResultadoDaSubtarefa],
    *,
    limite_de_subtarefas: int = 6,
):
    """Compila planejador, executor e replanejador com uma repetição por falha de fonte."""
    if limite_de_subtarefas < 1:
        raise ValueError("O plano precisa permitir ao menos uma subtarefa.")

    def planejar(estado: EstadoDoPlano) -> EstadoDoPlano:
        if not estado["consulta"].strip():
            raise ValueError("A consulta é obrigatória.")
        partes = decompor_consulta(estado["consulta"])
        if len(partes) > limite_de_subtarefas:
            raise ValueError(f"Divida a consulta em até {limite_de_subtarefas} subtarefas.")
        return {
            "plano": [SubtarefaDocumental(identificador=i, consulta=parte)
                      for i, parte in enumerate(partes, start=1)],
            "resultados": [],
            "indice": 0,
            "tentativa": 1,
        }

    def executar(estado: EstadoDoPlano) -> EstadoDoPlano:
        tarefa = estado["plano"][estado["indice"]]
        resultado = executar_subtarefa(tarefa, estado["tentativa"])
        if resultado.tarefa != tarefa or resultado.tentativa != estado["tentativa"]:
            raise ValueError("O resultado da execução não corresponde à subtarefa ativa.")
        return {"resultados": [*estado["resultados"], resultado]}

    def replanejar(estado: EstadoDoPlano) -> EstadoDoPlano:
        resultado = estado["resultados"][-1]
        if resultado.fonte_indisponivel and not resultado.aprovado and resultado.tentativa == 1:
            return {"tentativa": 2}
        return {"indice": estado["indice"] + 1, "tentativa": 1}

    def proxima_acao(estado: EstadoDoPlano) -> Literal["executar", "finalizar"]:
        return "executar" if estado["indice"] < len(estado["plano"]) else "finalizar"

    def finalizar(estado: EstadoDoPlano) -> EstadoDoPlano:
        por_tarefa = {
            resultado.tarefa.identificador: resultado.resposta for resultado in estado["resultados"]
        }
        return {"resposta": "\n\n".join(por_tarefa.values())}

    grafo = StateGraph(EstadoDoPlano)
    grafo.add_node("planejar", planejar)
    grafo.add_node("executar", executar)
    grafo.add_node("replanejar", replanejar)
    grafo.add_node("finalizar", finalizar)
    grafo.add_edge(START, "planejar")
    grafo.add_edge("planejar", "executar")
    grafo.add_edge("executar", "replanejar")
    grafo.add_conditional_edges("replanejar", proxima_acao)
    grafo.add_edge("finalizar", END)
    return grafo.compile().with_config(recursion_limit=4 * limite_de_subtarefas + 2)
