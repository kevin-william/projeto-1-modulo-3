from fonte.agente.plan_and_execute import ResultadoDaSubtarefa, construir_plan_and_execute


def test_plano_separa_pares_e_repete_apenas_fonte_indisponivel():
    chamadas = []

    def executar(tarefa, tentativa):
        chamadas.append((tarefa.identificador, tentativa, tarefa.consulta))
        indisponivel = tarefa.identificador == 1 and tentativa == 1
        return ResultadoDaSubtarefa(
            tarefa=tarefa,
            tentativa=tentativa,
            resposta="Fonte indisponível." if indisponivel else f"Resultado {tarefa.identificador}.",
            aprovado=not indisponivel,
            fonte_indisponivel=indisponivel,
            ferramentas=["consultar_bula_openfda"],
            referencias=[] if indisponivel else [f"bula-{tarefa.identificador}"],
        )

    consulta = (
        "Consulte na openFDA sobre interação de varfarina com ibuprofeno "
        "e de omeprazol com clopidogrel."
    )
    resultado = construir_plan_and_execute(executar).invoke({"consulta": consulta})

    assert [(i, tentativa) for i, tentativa, _ in chamadas] == [(1, 1), (1, 2), (2, 1)]
    assert all("na openFDA" in pergunta for _, _, pergunta in chamadas)
    assert resultado["resposta"] == "Resultado 1.\n\nResultado 2."
    assert resultado["resultados"][0].referencias == []
