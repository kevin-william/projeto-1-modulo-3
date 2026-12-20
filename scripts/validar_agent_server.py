"""Exercita runs, threads e retomada no Agent Server."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from langgraph_sdk import get_sync_client


def validar(url: str, *, api_key: str | None = None, exigir_pgvector: bool = False) -> dict:
    cliente = get_sync_client(url=url, api_key=api_key)
    assistente = "supervisor_documental"
    entrada = {"consulta": "Consulte a bula de etoricoxibe.", "solicitar_revisao": False}

    thread_normal = cliente.threads.create()["thread_id"]
    normal = cliente.runs.create(thread_normal, assistente, input=entrada, multitask_strategy="reject")
    cliente.runs.join(thread_normal, normal["run_id"])
    final_normal = cliente.threads.get_state(thread_normal)["values"]
    if not final_normal.get("resposta") or not final_normal.get("tarefa_a2a"):
        raise RuntimeError("O servidor não publicou a resposta com delegação A2A.")
    if final_normal["resposta"].get("verificada") is not True:
        raise RuntimeError("O Agent Server não retornou resposta verificada no cenário positivo.")
    if exigir_pgvector:
        referencias = final_normal["resposta"].get("referencias", [])
        if not referencias or any(not ref.startswith("Supabase PGVector (") for ref in referencias):
            raise RuntimeError("O Agent Server não apresentou referências do Supabase PGVector.")

    thread_revisao = cliente.threads.create()["thread_id"]
    pausa = cliente.runs.create(
        thread_revisao, assistente, input={**entrada, "solicitar_revisao": True},
        multitask_strategy="reject",
    )
    cliente.runs.join(thread_revisao, pausa["run_id"])
    estado_pendente = cliente.threads.get_state(thread_revisao)
    if not estado_pendente["next"] or estado_pendente["values"].get("resposta") is not None:
        raise RuntimeError("A publicação não aguardou revisão.")
    retomada = cliente.runs.create(
        thread_revisao, assistente,
        command={"resume": {"acao": "aprovar", "justificativa": "Validação do Agent Server."}},
    )
    cliente.runs.join(thread_revisao, retomada["run_id"])
    final_revisao = cliente.threads.get_state(thread_revisao)["values"]
    if final_revisao["resposta"]["estado_da_revisao"] != "aprovada":
        raise RuntimeError("A revisão não foi aplicada.")
    return {
        "normal": {"thread": thread_normal, "run": normal["run_id"], "resultado": final_normal},
        "revisao": {
            "thread": thread_revisao, "run_inicial": pausa["run_id"], "run_retomado": retomada["run_id"],
            "resultado": final_revisao,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:2024")
    parser.add_argument("--autenticar", action="store_true", help="Lê a chave local para o endpoint hospedado.")
    parser.add_argument("--exigir-pgvector", action="store_true")
    parser.add_argument("--saida", type=Path, default=Path("saida/validacao_agent_server.json"))
    opcoes = parser.parse_args()
    chave = None
    if opcoes.autenticar:
        endereco = urlsplit(opcoes.url)
        if endereco.scheme != "https" or not endereco.hostname or endereco.username:
            parser.error("A autenticação exige a URL HTTPS do Agent Server hospedado.")
        load_dotenv(override=False)
        chave = os.getenv("LANGGRAPH_API_KEY") or os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGGRAPH_HOST_API_KEY")
        if not chave:
            parser.error("Configure LANGGRAPH_API_KEY ou uma chave LangSmith com acesso aos runs.")
    resultado = validar(opcoes.url, api_key=chave, exigir_pgvector=opcoes.exigir_pgvector)
    opcoes.saida.parent.mkdir(parents=True, exist_ok=True)
    opcoes.saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Consulta normal e retomada de revisão validadas.")


if __name__ == "__main__":
    main()
