"""Avalia a publicação, a cooperação e a trajetória do supervisor documental."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from langsmith import Client, evaluate
from langsmith.utils import LangSmithNotFoundError
from langgraph.checkpoint.memory import MemorySaver

from avaliacao.comparar_arquiteturas_de_raciocinio import OpenFdaIndisponivel
from avaliacao.conjunto_de_dados_referencia import obter_conjunto_de_dados_de_referencia
from avaliacao.executar_avaliacao_langsmith import montar_dependencias_para_avaliacao, salvar_relatorio_json
from fonte.agente.coordenacao_documental import EstadoDaCoordenacao, serializador_documental
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema, carregar_configuracao_do_sistema
from fonte.configuracao.contratos_de_dominio import DecisaoDeRevisao, EstadoDaConsulta, EstadoDaRevisao

CONJUNTO = "bulas-supervisor-multiagente-v5"
TRAJETORIA = ["rotear", "pesquisador", "compor_resposta", "verificador", "auditor", "consenso", "publicar_resposta"]
ROTAS_DAS_FERRAMENTAS = {
    "consultar_dados_estruturados_de_medicamentos": (
        "consulta-catalogo-sqlite", "pesquisador_catalogo",
    ),
    "consultar_bula_openfda": ("consulta-regulatoria-openfda", "pesquisador_regulatorio"),
}


def rota_esperada(ferramenta: str) -> tuple[str, str]:
    return ROTAS_DAS_FERRAMENTAS.get(ferramenta, ("pesquisa-documental-de-bulas", "pesquisador"))


def casos_de_referencia() -> list[dict]:
    originais = obter_conjunto_de_dados_de_referencia()
    indices = (0, 4, 5)
    casos = [
        {
            "id": originais[i].identificador, "consulta": originais[i].consulta_do_usuario,
            "ferramenta": "buscar_trechos_de_bulas" if i == 0 else "consultar_dados_estruturados_de_medicamentos",
            "aprovado": i != 5, "tem_fontes": True, "indisponivel": False,
        }
        for i in indices
    ]
    return casos + [
        {
            "id": "sem_evidencia", "consulta": "Consulte a bula de medicamento sintético inexistente.",
            "ferramenta": "buscar_trechos_de_bulas", "aprovado": False,
            "tem_fontes": False, "indisponivel": False,
        },
        {
            "id": "fonte_indisponivel", "consulta": "Consulte na openFDA a bula de varfarina.",
            "ferramenta": "consultar_bula_openfda", "aprovado": False,
            "tem_fontes": False, "indisponivel": True,
        },
        {
            "id": "revisao_humana", "consulta": originais[4].consulta_do_usuario,
            "ferramenta": "consultar_dados_estruturados_de_medicamentos", "aprovado": True,
            "tem_fontes": True, "indisponivel": False, "revisao": True,
        },
    ]


def executar_caso(entradas: dict) -> dict:
    caso = entradas["id"]
    estados: list[EstadoDaCoordenacao] = []
    revisao = caso == "revisao_humana"
    with TemporaryDirectory(prefix="avaliacao_supervisor_") as temporario:
        dependencias = montar_dependencias_para_avaliacao(
            ConfiguracaoDoSistema(),
            Path(temporario) / "avaliacao.sqlite3",
            cliente_openfda=OpenFdaIndisponivel() if caso == "fonte_indisponivel" else None,
            usar_a2a=True,
            checkpointer_da_coordenacao=MemorySaver(serde=serializador_documental()) if revisao else None,
        )
        try:
            orquestrador = dependencias.orquestrador
            resposta = orquestrador.conversar_estruturado(
                "perfil_sintetico_ana", caso, "avaliacao", entradas["consulta"],
                observador_de_coordenacao=estados.append,
                solicitar_revisao=revisao,
            )
            houve_interrupcao = resposta.estado_da_revisao == EstadoDaRevisao.AGUARDANDO
            if resposta.revisao_pendente is not None:
                resposta = orquestrador.revisar_turno(
                    "perfil_sintetico_ana", caso, resposta.revisao_pendente.identificador,
                    DecisaoDeRevisao(acao="aprovar", revisor="avaliador-sintetico", justificativa="Caso do dataset."),
                )
            inspecao = dependencias.observador.consolidar_inspecao(resposta.texto)
        finally:
            dependencias.fechar()
    estado, = estados
    return {
        "resposta": resposta.model_dump(mode="json"),
        "passos": {
            "tarefa_valida": estado["tarefa"].identificador == "avaliacao",
            "habilidade": estado["delegacao_a2a"].habilidade,
            "ferramentas": [c.nome for c in inspecao.chamadas_de_ferramentas],
            "fonte_indisponivel": any(
                c.estado_da_consulta == EstadoDaConsulta.INDISPONIVEL.value
                for c in inspecao.chamadas_de_ferramentas
            ),
            "referencias_da_pesquisa": estado["pesquisa"].referencias,
            "parecer_aprovado": estado["parecer"].aprovado,
            "houve_interrupcao": houve_interrupcao,
        },
        "trajetoria": estado["trajetoria_observada"],
        "estados_a2a": estado["delegacao_a2a"].estados,
        "consenso": estado["consenso"].model_dump(),
    }


def avaliar_resposta(outputs: dict, reference_outputs: dict) -> dict:
    resposta = outputs["resposta"]
    aprovada = reference_outputs["aprovado"]
    tem_desfecho = bool(resposta["texto"] and (aprovada or resposta["limitacoes"]))
    score = resposta["verificada"] is aprovada and tem_desfecho
    return {"key": "resposta", "score": int(score), "comment": f"Publicação esperada aprovada={aprovada}."}


def avaliar_passos(outputs: dict, reference_outputs: dict) -> dict:
    passos = outputs["passos"]
    habilidade, _ = rota_esperada(reference_outputs["ferramenta"])
    criterios = {
        "supervisor": passos["tarefa_valida"] and passos["habilidade"] == habilidade,
        "research": (
            reference_outputs["ferramenta"] in passos["ferramentas"]
            and passos["fonte_indisponivel"] is reference_outputs["indisponivel"]
            and bool(passos["referencias_da_pesquisa"]) is reference_outputs["tem_fontes"]
        ),
        "verificador": passos["parecer_aprovado"] is reference_outputs["aprovado"],
    }
    return {"key": "passos", "score": sum(criterios.values()) / len(criterios), "comment": str(criterios)}


def avaliar_trajetoria(outputs: dict, reference_outputs: dict) -> dict:
    estados = ["TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_COMPLETED"]
    revisao = reference_outputs.get("revisao", False)
    caminho = list(TRAJETORIA[:-1] if revisao else TRAJETORIA)
    _, caminho[1] = rota_esperada(reference_outputs.get("ferramenta", ""))
    retomada = outputs["resposta"]["estado_da_revisao"] == "aprovada"
    score = (
        outputs["trajetoria"] == caminho and outputs["estados_a2a"] == estados
        and outputs["passos"]["houve_interrupcao"] is revisao and retomada is revisao
    )
    return {"key": "trajetoria", "score": int(score), "comment": "Ordem dos nós e transições A2A."}


AVALIADORES = (avaliar_resposta, avaliar_passos, avaliar_trajetoria)


def avaliar(remoto: bool) -> dict[str, Any]:
    conjunto = casos_de_referencia()
    entradas = [{k: caso[k] for k in ("id", "consulta")} for caso in conjunto]
    esperados = [{k: v for k, v in caso.items() if k not in ("id", "consulta")} for caso in conjunto]
    resumo: dict[str, Any] = {"modo": "simulado", "dataset": CONJUNTO}
    if remoto:
        config = carregar_configuracao_do_sistema()
        if config.chave_de_api_langsmith is None:
            raise ValueError("LANGSMITH_API_KEY é obrigatória para avaliar remotamente.")
        cliente = Client(
            api_key=config.chave_de_api_langsmith.get_secret_value(),
            api_url=config.endereco_langsmith,
            workspace_id=config.workspace_id_langsmith or None,
        )
        try:
            dataset = cliente.read_dataset(dataset_name=CONJUNTO)
        except LangSmithNotFoundError:
            dataset = cliente.create_dataset(CONJUNTO, description="Consultas sintéticas do supervisor documental.")
            cliente.create_examples(inputs=entradas, outputs=esperados, dataset_id=dataset.id)
        else:
            existentes = {
                exemplo.inputs["id"]: (exemplo.inputs, exemplo.outputs)
                for exemplo in cliente.list_examples(dataset_id=dataset.id)
            }
            esperados_por_id = {
                entrada["id"]: (entrada, esperado)
                for entrada, esperado in zip(entradas, esperados, strict=True)
            }
            if existentes != esperados_por_id:
                raise ValueError("O dataset publicado diverge da versão local. Crie uma nova versão.")
        execucao = evaluate(
            executar_caso, data=CONJUNTO, evaluators=list(AVALIADORES), client=cliente,
            experiment_prefix="bulas-supervisor", max_concurrency=0,
        )
        linhas = [
            {
                "entrada": item["example"].inputs,
                "saida": item["run"].outputs,
                "metricas": [r.model_dump(include={"key", "score", "comment"})
                             for r in item["evaluation_results"]["results"]],
            }
            for item in execucao
        ]
        resumo["experimento"] = execucao.experiment_name
        resumo["dataset_url"] = dataset.url
        resumo["experimento_url"] = cliente.read_project(project_name=execucao.experiment_name).url
    else:
        linhas = []
        for entrada, esperado in zip(entradas, esperados, strict=True):
            saida = executar_caso(entrada)
            linhas.append({
                "entrada": entrada, "saida": saida,
                "metricas": [avaliador(saida, esperado) for avaliador in AVALIADORES],
            })
    resumo["casos"] = linhas
    resumo["medias"] = {
        chave: sum(m["score"] for linha in linhas for m in linha["metricas"] if m["key"] == chave) / len(linhas)
        for chave in ("resposta", "passos", "trajetoria")
    }
    return resumo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remoto", action="store_true")
    parser.add_argument("--saida", type=Path, default=Path("saida/avaliacao_multiagente.json"))
    opcoes = parser.parse_args()
    relatorio = avaliar(opcoes.remoto)
    salvar_relatorio_json(relatorio, opcoes.saida)
    print(relatorio["medias"])


if __name__ == "__main__":
    main()
