"""Registra traces reais do supervisor documental com Supabase PGVector no LangSmith."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.tracers.context import collect_runs
from langsmith import Client, tracing_context

from aplicacao_streamlit import montar_contexto_da_interface
from fonte.agente.coordenacao_documental import EstadoDaCoordenacao
from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.configuracao.contratos_de_dominio import DecisaoDeRevisao, EstadoDaRevisao


def executar_e_registrar(caminho_saida: Path) -> dict:
    load_dotenv(override=False)
    config = carregar_configuracao_do_sistema()
    if config.chave_de_api_langsmith is None:
        raise ValueError("LANGSMITH_API_KEY é obrigatória para registrar traces no LangSmith.")
    if config.chave_de_api_opencode_go is None:
        raise ValueError("OPENCODE_GO_API_KEY é obrigatória para registrar traces reais.")
    if not config.supabase_url or config.supabase_chave is None or not config.supabase_acervo:
        raise ValueError("Configure SUPABASE_URL, SUPABASE_SECRET_KEY e SUPABASE_ACERVO.")

    from fonte.verificacao.verificador_factual import preflight_snapshot_nli_local
    preflight_snapshot_nli_local(config)

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = config.chave_de_api_langsmith.get_secret_value()
    os.environ["LANGSMITH_ENDPOINT"] = config.endereco_langsmith
    os.environ["LANGSMITH_PROJECT"] = config.nome_do_projeto_langsmith

    config_pgvector = config.model_copy(update={
        "modo_de_execucao_do_modelo": "opencode_go",
        "modo_de_verificacao_factual": "real",
        "modo_da_api_externa": "real",
        "modo_do_indice_vetorial": "integral",
        "backend_do_indice_vetorial": "pgvector",
        "rastreamento_langsmith_ativo": True,
    })

    with TemporaryDirectory(prefix="trace_producao_pgvector_", ignore_cleanup_errors=True) as temporario:
        contexto = montar_contexto_da_interface(
            config_pgvector.model_copy(
                update={"caminho_do_banco_de_dados_sqlite": Path(temporario) / "trace.sqlite3"}
            ),
            persistencia_local_do_grafo=True,
        )
        try:
            orquestrador = contexto.orquestrador

            with tracing_context(project_name=config.nome_do_projeto_langsmith, enabled=True):
                # 1. Consulta normal ao Supabase PGVector hospedado
                estados_normal: list[EstadoDaCoordenacao] = []
                sessao_normal = f"trace-pgvector-{uuid4().hex[:8]}"
                inicio = perf_counter()
                with collect_runs() as cb_normal:
                    resposta_normal = orquestrador.conversar_estruturado(
                        "perfil_sintetico_ana",
                        sessao_normal,
                        f"turno-{uuid4().hex[:8]}",
                        "Consulte a bula de etoricoxibe.",
                        observador_de_coordenacao=estados_normal.append,
                    )
                latencia_normal_ms = round((perf_counter() - inicio) * 1000, 1)
                run_normal = cb_normal.traced_runs[0] if cb_normal.traced_runs else None

                if not resposta_normal.verificada or not any(
                    ref.startswith("Supabase PGVector (") for ref in resposta_normal.referencias
                ):
                    raise RuntimeError("A consulta normal não retornou evidências verificadas do Supabase PGVector.")

                # 2. Consulta com pausa (interrupt) e retomada humana (resume)
                sessao_revisao = f"trace-revisao-{uuid4().hex[:8]}"
                with collect_runs() as cb_pausa:
                    resposta_pausa = orquestrador.conversar_estruturado(
                        "perfil_sintetico_ana",
                        sessao_revisao,
                        f"turno-{uuid4().hex[:8]}",
                        "Consulte a bula de etoricoxibe.",
                        solicitar_revisao=True,
                    )
                run_pausa = cb_pausa.traced_runs[0] if cb_pausa.traced_runs else None
                if resposta_pausa.estado_da_revisao != EstadoDaRevisao.AGUARDANDO or resposta_pausa.revisao_pendente is None:
                    raise RuntimeError("A consulta com revisão não pausou no checkpoint humano.")

                with collect_runs() as cb_retomada:
                    resposta_retomada = orquestrador.revisar_turno(
                        "perfil_sintetico_ana",
                        sessao_revisao,
                        resposta_pausa.revisao_pendente.identificador,
                        DecisaoDeRevisao(
                            acao="aprovar",
                            revisor="avaliador-sintetico",
                            justificativa="Validação rastreada no LangSmith após correção PGVector.",
                        ),
                    )
                run_retomada = cb_retomada.traced_runs[0] if cb_retomada.traced_runs else None
                if resposta_retomada.estado_da_revisao != EstadoDaRevisao.APROVADA:
                    raise RuntimeError("A retomada da revisão humana não concluiu com aprovação.")
        finally:
            contexto.fechar()

    cliente = Client(
        api_key=config.chave_de_api_langsmith.get_secret_value(),
        api_url=config.endereco_langsmith,
    )
    cliente.flush()
    projeto = cliente.read_project(project_name=config.nome_do_projeto_langsmith)

    estado_normal = estados_normal[0] if estados_normal else {}
    a2a_normal = estado_normal.get("delegacao_a2a")
    consenso_normal = estado_normal.get("consenso")

    relatorio = {
        "executado_em_utc": datetime.now(timezone.utc).isoformat(),
        "projeto_langsmith": config.nome_do_projeto_langsmith,
        "projeto_langsmith_url": projeto.url,
        "acervo_pgvector": config.supabase_acervo,
        "consulta_pgvector_pos_correcao": {
            "run_id": str(run_normal.id) if run_normal else None,
            "latencia_total_ms": latencia_normal_ms,
            "verificada": resposta_normal.verificada,
            "referencias": resposta_normal.referencias,
            "tarefa_a2a": a2a_normal.identificador_da_tarefa if a2a_normal else None,
            "trajetoria": estado_normal.get("trajetoria_observada", []),
            "consenso": consenso_normal.model_dump() if consenso_normal else None,
        },
        "revisao_humana_rastreada": {
            "run_id_pausa": str(run_pausa.id) if run_pausa else None,
            "run_id_retomada": str(run_retomada.id) if run_retomada else None,
            "estado_final": resposta_retomada.estado_da_revisao.value,
            "verificada": resposta_retomada.verificada,
        },
    }
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    caminho_saida.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return relatorio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=Path("saida/evidencia_tracing_pgvector_langsmith.json"))
    opcoes = parser.parse_args()
    relatorio = executar_e_registrar(opcoes.saida)
    print(f"Traces registrados em {relatorio['projeto_langsmith']} ({relatorio['projeto_langsmith_url']})")
    print(f"Run PGVector: {relatorio['consulta_pgvector_pos_correcao']['run_id']} ({relatorio['consulta_pgvector_pos_correcao']['latencia_total_ms']} ms)")


if __name__ == "__main__":
    main()
