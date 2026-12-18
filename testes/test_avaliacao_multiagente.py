from avaliacao.avaliar_multiagente import TRAJETORIA, avaliar, avaliar_trajetoria


def test_avaliacao_executa_resposta_passos_trajetoria_e_retomada():
    relatorio = avaliar(remoto=False)
    assert relatorio["medias"] == {"resposta": 1.0, "passos": 1.0, "trajetoria": 1.0}
    assert len(relatorio["casos"]) == 6
    revisao = next(c["saida"] for c in relatorio["casos"] if c["entrada"]["id"] == "revisao_humana")
    assert revisao["passos"]["houve_interrupcao"]
    assert revisao["resposta"]["estado_da_revisao"] == "aprovada"


def test_trajetoria_incompleta_e_penalizada():
    resultado = avaliar_trajetoria(
        {
            "trajetoria": TRAJETORIA[:-1],
            "estados_a2a": ["TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_COMPLETED"],
            "resposta": {"estado_da_revisao": "sem_revisao_humana"},
            "passos": {"houve_interrupcao": False},
        },
        {},
    )
    assert resultado["score"] == 0
