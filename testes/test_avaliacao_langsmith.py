"""Testes automatizados dos avaliadores e executor local/remoto do LangSmith."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from avaliacao.avaliadores_langsmith import (
    JuizSemanticoComModelo,
    JuizSemanticoDeterministico,
    avaliar_corretude_semantica,
    avaliar_trajetoria_de_ferramentas,
    avaliar_verificacao_factual,
)
from avaliacao.conjunto_de_dados_referencia import (
    VERSAO_DO_CONJUNTO_DE_DADOS,
    obter_conjunto_de_dados_de_referencia,
)
from avaliacao.executar_avaliacao_langsmith import (
    ErroDeConfiguracaoLangSmith,
    executar_avaliacao_local,
    executar_avaliacao_remota_langsmith,
)
from fonte.adaptadores.adaptador_modelo_simulado import AdaptadorModeloSimulado
from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    carregar_configuracao_do_sistema,
)


@pytest.mark.unitario
def test_avaliador_de_trajetoria_pontua_exata_parcial_ordem_e_ausencia() -> None:
    """Pontuacao maxima para trajetoria correta e reducao com diagnostico nas falhas."""
    exemplo = {
        "outputs": {
            "ferramentas_esperadas": ["buscar_trechos_de_bulas"],
            "exigir_ordem_das_ferramentas": True,
        }
    }
    exata = avaliar_trajetoria_de_ferramentas(
        {"outputs": {"ferramentas_acionadas": ["buscar_trechos_de_bulas"]}}, exemplo
    )
    assert exata["key"] == "intermediate_step_correctness"
    assert exata["score"] == 1.0

    ausente = avaliar_trajetoria_de_ferramentas(
        {"outputs": {"ferramentas_acionadas": []}}, exemplo
    )
    assert ausente["score"] == 0.0
    assert "ausente" in ausente["comment"].lower()

    errada = avaliar_trajetoria_de_ferramentas(
        {"outputs": {"ferramentas_acionadas": ["consultar_bula_openfda"]}}, exemplo
    )
    assert errada["score"] == 0.0
    assert "divergente" in errada["comment"].lower()

    exemplo_ordenado = {
        "outputs": {
            "ferramentas_esperadas": [
                "consultar_dados_estruturados_de_medicamentos",
                "consultar_bula_openfda",
            ],
            "exigir_ordem_das_ferramentas": True,
        }
    }
    fora_de_ordem = avaliar_trajetoria_de_ferramentas(
        {
            "outputs": {
                "ferramentas_acionadas": [
                    "consultar_bula_openfda",
                    "consultar_dados_estruturados_de_medicamentos",
                ]
            }
        },
        exemplo_ordenado,
    )
    assert fora_de_ordem["score"] == 0.75
    assert "ordem" in fora_de_ordem["comment"].lower()


@pytest.mark.unitario
def test_avaliador_semantico_e_verificacao_factual_com_juiz_deterministico_e_modelo() -> None:
    """Valida juiz deterministico offline, juiz LLM com roteiro e selo factual."""
    exemplo = {
        "inputs": {"consulta_do_usuario": "Interacao entre varfarina e ibuprofeno."},
        "outputs": {
            "resposta_de_referencia": "Varfarina com ibuprofeno aumenta risco de hemorragia.",
            "aprovacao_esperada": True,
            "classificacao_factual_esperada": "sustentacao",
        },
    }
    execucao = {
        "outputs": {
            "resposta": "Varfarina com ibuprofeno aumenta risco de hemorragia.",
            "aprovado_na_verificacao": True,
            "classificacao_factual": "sustentacao",
            "coerencia_logica": True,
        }
    }
    resultado_deterministico = avaliar_corretude_semantica(
        execucao, exemplo, juiz_semantico=JuizSemanticoDeterministico()
    )
    assert resultado_deterministico["score"] == 1.0
    assert resultado_deterministico["metadata"]["tipo_de_juiz"] == "deterministico_simulado"

    modelo_juiz = AdaptadorModeloSimulado(
        respostas_roteirizadas=[
            json.dumps(
                {"pontuacao": 0.92, "justificativa": "Resposta precisa e aderente."},
                ensure_ascii=False,
            )
        ]
    )
    resultado_llm = avaliar_corretude_semantica(
        execucao,
        exemplo,
        juiz_semantico=JuizSemanticoComModelo(modelo_juiz, "juiz-teste-llm"),
    )
    assert resultado_llm["score"] == 0.92
    assert resultado_llm["metadata"]["tipo_de_juiz"] == "modelo_de_linguagem_real"

    selo = avaliar_verificacao_factual(execucao, exemplo)
    assert selo["score"] == 1.0

    selo_ausente = avaliar_verificacao_factual({"outputs": {"resposta": "texto"}}, exemplo)
    assert selo_ausente["score"] == 0.0


@pytest.mark.integracao_local
def test_executar_avaliacao_local_exporta_relatorio_json_completo(tmp_path: Path) -> None:
    """Execucao local sem rede percorre o conjunto de referencia e gera JSON estruturado."""
    destino = tmp_path / "relatorio_avaliacao_langsmith.json"
    relatorio = executar_avaliacao_local(caminho_saida=destino)

    assert destino.is_file()
    carregado = json.loads(destino.read_text(encoding="utf-8"))
    assert carregado["modo_de_execucao"] == "simulado_local"
    assert carregado["versao_do_conjunto_de_dados"] == VERSAO_DO_CONJUNTO_DE_DADOS
    assert carregado["juiz_semantico"]["tipo"] == "deterministico_simulado"
    assert carregado["identificador_do_experimento_langsmith"] is None
    assert carregado["metricas_agregadas"]["total_de_casos"] == len(
        obter_conjunto_de_dados_de_referencia()
    )
    assert carregado["metricas_agregadas"]["media_trajetoria_de_ferramentas"] == 1.0
    assert carregado["metricas_agregadas"]["media_verificacao_factual"] == 1.0
    assert carregado["metricas_agregadas"]["media_corretude_semantica"] >= 0.7

    caso_contradicao = next(
        item
        for item in carregado["resultados_por_caso"]
        if item["identificador"] == "caso_06_verificacao_contradicao_varfarina"
    )
    assert caso_contradicao["saidas_obtidas"]["aprovado_na_verificacao"] is False
    assert caso_contradicao["saidas_obtidas"]["classificacao_factual"] == "contradicao"
    assert caso_contradicao["avaliacoes"]["verificacao_factual"]["score"] == 1.0
    assert relatorio["metricas_agregadas"] == carregado["metricas_agregadas"]


@pytest.mark.unitario
def test_modo_remoto_sem_chave_langsmith_falha_com_erro_orientativo() -> None:
    """Ausencia de LANGSMITH_API_KEY no modo remoto levanta erro orientativo claro."""
    configuracao_sem_chave = ConfiguracaoDoSistema(chave_de_api_langsmith=None)
    with pytest.raises(ErroDeConfiguracaoLangSmith, match="LANGSMITH_API_KEY"):
        executar_avaliacao_remota_langsmith(
            configuracao=configuracao_sem_chave,
            caminho_saida=None,
        )


@pytest.mark.integracao_real
@pytest.mark.langsmith
def test_integracao_real_langsmith_isolada_com_servicos_simulados(tmp_path: Path) -> None:
    """Valida a publicacao de dataset e experimento no LangSmith isolando demais servicos."""
    configuracao = carregar_configuracao_do_sistema().model_copy(
        update={
            "modo_de_execucao_do_modelo": "simulado",
            "modo_da_api_externa": "simulado",
            "modo_do_indice_vetorial": "amostra",
            "modo_de_verificacao_factual": "simulado",
        }
    )
    if configuracao.chave_de_api_langsmith is None:
        pytest.skip("LANGSMITH_API_KEY nao configurada no ambiente.")

    destino = tmp_path / "langsmith_isolado.json"
    relatorio = executar_avaliacao_remota_langsmith(
        configuracao=configuracao,
        casos=obter_conjunto_de_dados_de_referencia()[:2],
        caminho_saida=destino,
        prefixo_do_experimento="validacao-isolada-langsmith",
    )
    assert relatorio["modo_de_execucao"] == "remoto_langsmith"
    assert relatorio["identificador_do_experimento_langsmith"]
    assert relatorio["metricas_agregadas"]["total_de_casos"] == 2
    assert destino.is_file()
