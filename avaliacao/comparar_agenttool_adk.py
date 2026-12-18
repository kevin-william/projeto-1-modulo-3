"""Compara a mesma auditoria encapsulada como ferramenta em LangGraph e Google ADK."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError
from typing_extensions import TypedDict

from avaliacao.executar_avaliacao_langsmith import salvar_relatorio_json
from fonte.agente.agent_tool import AgentTool
from fonte.verificacao.auditoria_de_instrucoes import EntradaDoAuditor, VotoDeAgente, executar_auditoria


class EstadoDaComparacao(TypedDict, total=False):
    pedido: dict
    resultado: dict


def executar_langgraph(pedido: dict) -> dict:
    ferramenta = AgentTool("auditor_de_instrucoes", EntradaDoAuditor, VotoDeAgente, executar_auditoria)

    def delegar(estado: EstadoDaComparacao) -> EstadoDaComparacao:
        try:
            resultado = ferramenta.invoke(estado["pedido"]).model_dump(mode="json")
        except ValidationError:
            resultado = {"erro": "contrato_invalido"}
        return {"resultado": resultado}

    grafo = StateGraph(EstadoDaComparacao)
    grafo.add_node("delegar", delegar)
    grafo.add_edge(START, "delegar")
    grafo.add_edge("delegar", END)
    return grafo.compile().invoke({"pedido": pedido})["resultado"]


async def executar_adk(pedido: dict) -> dict:
    from google.adk.agents import BaseAgent
    from google.adk.events import Event
    from google.adk.runners import InMemoryRunner
    from google.adk.tools import AgentTool as AdkAgentTool, ToolContext
    from google.genai import types

    class AuditorDocumental(BaseAgent):
        async def _run_async_impl(self, ctx):
            try:
                entrada = EntradaDoAuditor.model_validate_json(ctx.user_content.parts[0].text)
                resultado = executar_auditoria(entrada).model_dump_json()
            except ValidationError:
                resultado = '{"erro":"contrato_invalido"}'
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part.from_text(text=resultado)]),
            )

    auditor = AuditorDocumental(name="auditor", description="Verifica fidelidade ao escopo documental.")
    ferramenta = AdkAgentTool(agent=auditor)

    class Supervisor(BaseAgent):
        async def _run_async_impl(self, ctx):
            resultado = await ferramenta.run_async(
                args={"request": ctx.user_content.parts[0].text}, tool_context=ToolContext(ctx),
            )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part.from_text(text=resultado)]),
            )

    supervisor = Supervisor(name="supervisor")
    runner = InMemoryRunner(agent=supervisor, app_name="comparacao_documental")
    try:
        sessao = await runner.session_service.create_session(
            app_name="comparacao_documental", user_id="avaliador-sintetico",
        )
        mensagem = types.Content(
            role="user", parts=[types.Part.from_text(text=json.dumps(pedido, ensure_ascii=False))],
        )
        async for evento in runner.run_async(user_id=sessao.user_id, session_id=sessao.id, new_message=mensagem):
            if evento.author == supervisor.name and evento.content:
                return json.loads(evento.content.parts[0].text)
        raise RuntimeError("O supervisor ADK não devolveu a auditoria.")
    finally:
        await runner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=Path("saida/comparacao_agenttool_adk.json"))
    opcoes = parser.parse_args()
    base = {
        "consulta": "Consulte exclusivamente a openFDA.",
        "proposta": "Proposta documental de teste.",
        "ferramentas": ["consultar_bula_openfda"],
        "referencias": ["Bula sintética"],
    }
    resultados = []
    for nome, pedido in [
        ("fiel", base),
        ("fonte_fora_do_escopo", base | {"ferramentas": ["consultar_dados_estruturados_de_medicamentos"]}),
        ("entrada_invalida", {"consulta": base["consulta"]}),
    ]:
        inicio = perf_counter()
        langgraph = executar_langgraph(pedido)
        tempo_langgraph = round((perf_counter() - inicio) * 1000, 1)
        inicio = perf_counter()
        adk = asyncio.run(executar_adk(pedido))
        resultados.append({
            "caso": nome, "langgraph": langgraph, "google_adk": adk,
            "latencia_langgraph_ms": tempo_langgraph, "latencia_google_adk_ms": round((perf_counter() - inicio) * 1000, 1),
        })
        if langgraph != adk:
            raise RuntimeError(f"Os frameworks divergiram no caso {nome}.")
    salvar_relatorio_json({"casos": resultados}, opcoes.saida)
    print("Três casos equivalentes validados nos dois frameworks.")


if __name__ == "__main__":
    main()
