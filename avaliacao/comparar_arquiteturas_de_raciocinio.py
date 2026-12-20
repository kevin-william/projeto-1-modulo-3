"""Compara ReAct e Plan-and-Execute usando a configuracao real do ambiente."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

from avaliacao.executar_avaliacao_langsmith import (
    ContadorDeInvocacoesDeModelo,
    criar_funcao_alvo_do_agente,
    montar_dependencias_para_avaliacao,
    salvar_relatorio_json,
)
from fonte.agente.plan_and_execute import (
    ResultadoDaSubtarefa,
    SubtarefaDocumental,
    construir_plan_and_execute,
    decompor_consulta,
)
from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)


class OpenFdaIndisponivel:
    """Intervencao controlada para induzir indisponibilidade HTTP 503 na comparacao."""

    def consultar_bula(self, nome_do_medicamento: str) -> ResultadoDeConsultaDeFonte:
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.INDISPONIVEL,
            origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
            mensagem_de_diagnostico="Indisponibilidade induzida para comparação.",
        )


def comparar() -> dict:
    manifesto = json.loads(
        Path(__file__).with_name("linha_de_base_langgraph.json").read_text(encoding="utf-8")
    )
    casos = [
        caso for caso in manifesto["cenarios_fixados_para_comparacao"]
        if caso["id"] in {"busca_simples", "varios_pares", "fonte_indisponivel"}
    ]
    configuracao = carregar_configuracao_do_sistema()

    def executar_caso(caso: dict, arquitetura: str, diretorio: Path) -> dict:
        contador = ContadorDeInvocacoesDeModelo()
        dependencias = montar_dependencias_para_avaliacao(
            configuracao,
            diretorio / f"{caso['id']}-{arquitetura}.sqlite3",
            cliente_openfda=OpenFdaIndisponivel() if caso["id"] == "fonte_indisponivel" else None,
        )
        try:
            executar_turno = criar_funcao_alvo_do_agente(dependencias)

            def executar(tarefa: SubtarefaDocumental, tentativa: int) -> ResultadoDaSubtarefa:
                saida = executar_turno({"consulta_do_usuario": tarefa.consulta})
                inspecao = dependencias.observador.consolidar_inspecao(saida["resposta"])
                return ResultadoDaSubtarefa(
                    tarefa=tarefa,
                    tentativa=tentativa,
                    resposta=saida["resposta"],
                    aprovado=saida["aprovado_na_verificacao"],
                    fonte_indisponivel=any(
                        chamada.estado_da_consulta == EstadoDaConsulta.INDISPONIVEL.value
                        for chamada in inspecao.chamadas_de_ferramentas
                    ),
                    ferramentas=saida["ferramentas_acionadas"],
                    referencias=saida["referencias_citadas"],
                )

            consulta = caso["consulta"]
            inicio = perf_counter()
            if arquitetura == "plan_and_execute":
                estado = construir_plan_and_execute(executar).invoke(
                    {"consulta": consulta}, config={"callbacks": [contador]}
                )
                resultados = estado["resultados"]
                resposta = estado["resposta"]
            else:
                resultados = [executar(SubtarefaDocumental(identificador=1, consulta=consulta), 1)]
                resposta = resultados[0].resposta
            finais = {resultado.tarefa.identificador: resultado for resultado in resultados}
            partes_esperadas = set(decompor_consulta(consulta))
            return {
                "resposta": resposta,
                "consultas_esperadas": len(partes_esperadas),
                "consultas_com_resposta_verificada": sum(
                    r.aprovado and r.tarefa.consulta in partes_esperadas for r in finais.values()
                ),
                "chamadas_ao_modelo": contador.total_de_invocacoes,
                "chamadas_de_ferramenta": sum(len(r.ferramentas) for r in resultados),
                "latencia_ms": round((perf_counter() - inicio) * 1000, 1),
                "etapas": [r.model_dump() for r in resultados],
            }
        finally:
            dependencias.fechar()

    with tempfile.TemporaryDirectory(prefix="comparacao_raciocinio_") as temporario:
        diretorio = Path(temporario)
        return {
            "modo": "real",
            "backend_do_indice_vetorial": configuracao.backend_do_indice_vetorial,
            "casos": [
                {
                    "id": caso["id"],
                    "react": executar_caso(caso, "react", diretorio),
                    "plan_and_execute": executar_caso(caso, "plan_and_execute", diretorio),
                }
                for caso in casos
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=Path("saida/comparacao_raciocinio.json"))
    argumentos = parser.parse_args()
    relatorio = comparar()
    salvar_relatorio_json(relatorio, argumentos.saida)
    for caso in relatorio["casos"]:
        for arquitetura in ("react", "plan_and_execute"):
            resultado = caso[arquitetura]
            print(
                f"{caso['id']} / {arquitetura} | "
                f"verificadas={resultado['consultas_com_resposta_verificada']}/"
                f"{resultado['consultas_esperadas']} | modelo={resultado['chamadas_ao_modelo']} | "
                f"ferramentas={resultado['chamadas_de_ferramenta']} | "
                f"{resultado['latencia_ms']} ms"
            )


if __name__ == "__main__":
    main()
