"""Validacao estrutural dos cinco cadernos Jupyter da entrega."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

CADERNOS_ESPERADOS = (
    "01_cadeia_executavel_mvp.ipynb",
    "02_agente_react_ferramentas_confiabilidade.ipynb",
    "03_memoria_curto_longo_prazo_chatbot.ipynb",
    "04_ferramentas_externas_sql_rag_diagnostico.ipynb",
    "05_agente_integrador_verificacao_langsmith.ipynb",
)

TERMOS_OBSOLETOS_EM_CODIGO = (
    "AdaptadorModeloSimulado",
    "ClienteOpenFdaSimuladoLocal",
    "ModeloSimuladoParaInterface",
    "ModeloSimuladoParaAvaliacao",
    "JuizSemanticoDeterministico",
    "InferenciaDeterministica",
    "MODO_DE_EXECUCAO_DO_MODELO",
    "MODO_DA_API_EXTERNA",
    "MODO_DE_VERIFICACAO_FACTUAL",
    "MODO_DO_INDICE_VETORIAL",
    "CAMINHO_DO_INDICE_FAISS_AMOSTRA",
    "gerar_amostra_portatil_faiss",
)


@pytest.mark.unitario
def test_cinco_cadernos_existem_com_nbformat_valido_e_sem_outputs_antigos() -> None:
    pasta = Path("cadernos")
    encontrados = sorted(p.name for p in pasta.glob("*.ipynb"))
    assert encontrados == list(CADERNOS_ESPERADOS)

    for nome in CADERNOS_ESPERADOS:
        dados = json.loads((pasta / nome).read_text(encoding="utf-8"))
        assert dados["nbformat"] == 4
        assert dados["cells"]
        for indice, celula in enumerate(dados["cells"]):
            if celula.get("cell_type") == "code":
                assert celula.get("outputs", []) == [], f"{nome}[{indice}] tem outputs antigos"
                assert celula.get("execution_count") is None, (
                    f"{nome}[{indice}] tem execution_count antigo"
                )
                codigo = "".join(celula.get("source", []))
                for termo in TERMOS_OBSOLETOS_EM_CODIGO:
                    assert termo not in codigo, f"{nome}[{indice}] contem '{termo}'"
