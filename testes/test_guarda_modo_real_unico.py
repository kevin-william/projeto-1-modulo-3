"""Guarda de regressao para impedir reintroducao de modos simulados e amostra no codigo ativo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent

ARTEFATOS_REMOVIDOS = (
    "fonte/adaptadores/adaptador_modelo_simulado.py",
    "scripts/gerar_amostra_portatil_faiss.py",
    "dados/indice_vetorial_amostra/amostra_bulas.faiss",
    "dados/indice_vetorial_amostra/amostra_bulas_chunks.json",
    "dados/indice_vetorial_amostra/amostra_bulas_manifesto.json",
)

CLASSES_SIMULADAS_PROIBIDAS = (
    "AdaptadorModeloSimulado",
    "ClienteOpenFdaSimuladoLocal",
    "ClienteProtocoloInternoSimuladoLocal",
    "ModeloSimuladoParaInterface",
    "ModeloSimuladoParaAvaliacao",
    "JuizSemanticoDeterministico",
    "InferenciaDeterministica",
    "DADOS_SIMULADOS_OPENFDA",
)

CHAVES_ENV_LEGADAS_PROIBIDAS = (
    "MODO_DE_EXECUCAO_DO_MODELO",
    "MODO_DA_API_EXTERNA",
    "MODO_DE_VERIFICACAO_FACTUAL",
    "MODO_DO_INDICE_VETORIAL",
    "CAMINHO_DO_INDICE_FAISS_AMOSTRA",
)


@pytest.mark.unitario
def test_artefatos_simulados_e_amostra_permanecem_ausentes() -> None:
    for relativo in ARTEFATOS_REMOVIDOS:
        assert not (RAIZ / relativo).exists(), f"Artefato legado reintroduzido: {relativo}"


@pytest.mark.unitario
def test_codigo_executavel_nao_reintroduz_classes_simuladas() -> None:
    arquivos: list[Path] = [RAIZ / "aplicacao_streamlit.py"]
    for pasta in ("fonte", "scripts", "avaliacao"):
        arquivos.extend(sorted((RAIZ / pasta).rglob("*.py")))

    for arquivo in arquivos:
        conteudo = arquivo.read_text(encoding="utf-8")
        relativo = arquivo.relative_to(RAIZ)
        for simbolo in CLASSES_SIMULADAS_PROIBIDAS:
            assert simbolo not in conteudo, f"{relativo} referencia simbolo legado '{simbolo}'"


@pytest.mark.unitario
def test_env_example_e_langgraph_json_sem_chaves_legadas() -> None:
    env_example = (RAIZ / ".env.example").read_text(encoding="utf-8")
    for chave in CHAVES_ENV_LEGADAS_PROIBIDAS:
        assert f"{chave}=" not in env_example, f".env.example contem chave legada '{chave}'"

    langgraph_cfg = json.loads((RAIZ / "langgraph.json").read_text(encoding="utf-8"))
    chaves_lg = set(langgraph_cfg.get("env", {}).keys())
    for chave in CHAVES_ENV_LEGADAS_PROIBIDAS:
        assert chave not in chaves_lg, f"langgraph.json contem chave legada '{chave}'"


@pytest.mark.unitario
def test_cadernos_sem_imports_ou_chaves_legadas_ativas() -> None:
    for caderno in sorted((RAIZ / "cadernos").glob("*.ipynb")):
        nb = json.loads(caderno.read_text(encoding="utf-8"))
        for idx, celula in enumerate(nb["cells"]):
            if celula.get("cell_type") != "code":
                continue
            src = "".join(celula.get("source", []))
            for termo in (*CLASSES_SIMULADAS_PROIBIDAS, *CHAVES_ENV_LEGADAS_PROIBIDAS):
                assert termo not in src, f"{caderno.name}[{idx}] contem '{termo}'"
