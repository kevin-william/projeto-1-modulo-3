import pytest

from avaliacao.avaliar_multiagente import TRAJETORIA, avaliar, avaliar_trajetoria


def test_avaliacao_executa_resposta_passos_trajetoria_e_retomada(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from fonte.verificacao.verificador_factual import VerificadorFactualPorInferencia
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from testes.dubles.avaliacao_e_verificacao_de_teste import (
        InferenciaDeterministicaDeTeste,
        JuizSemanticoDeTeste,
    )
    from testes.suporte_real import criar_indice_faiss_integral_temporario

    dir_indice = tmp_path / "idx_multi"
    criar_indice_faiss_integral_temporario(
        dir_indice,
        [
            {
                "span_id": "etori-1",
                "id_bula": "bula-etori",
                "nome_arquivo": "etoricoxibe.pdf",
                "medicamento_normalizado": "etoricoxibe",
                "texto": "Em estudos clinicos com etoricoxibe, foi observada maior incidencia de reacoes adversas nos pacientes mais idosos.",
            },
            {
                "span_id": "varf-1",
                "id_bula": "bula-varf",
                "nome_arquivo": "varfarina.pdf",
                "medicamento_normalizado": "varfarina",
                "texto": "A varfarina aumenta o risco de sangramento com ibuprofeno.",
            },
        ],
    )
    monkeypatch.setattr(
        "avaliacao.avaliar_multiagente.ConfiguracaoDoSistema",
        lambda **_kw: ConfiguracaoDoSistema(caminho_do_indice_vetorial_integral=dir_indice),
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda *_a, **_kw: AdaptadorModeloSimulado(),
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.construir_verificador_factual",
        lambda *_a, **_kw: VerificadorFactualPorInferencia(InferenciaDeterministicaDeTeste()),
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.JuizSemanticoComModelo",
        lambda *_a, **_kw: JuizSemanticoDeTeste(),
    )
    relatorio = avaliar(remoto=False)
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
