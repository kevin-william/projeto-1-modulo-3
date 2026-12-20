"""Testes do contrato fail-fast para variaveis legadas removidas na T08."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    ErroDeConfiguracaoLegada,
    carregar_configuracao_do_sistema,
)


@pytest.mark.unitario
def test_configuracao_nao_expoe_campos_legados_removidos() -> None:
    campos = set(ConfiguracaoDoSistema.model_fields)
    for removido in (
        "modo_de_execucao_do_modelo",
        "modo_da_api_externa",
        "modo_de_verificacao_factual",
        "modo_do_indice_vetorial",
        "caminho_do_indice_vetorial_amostra",
    ):
        assert removido not in campos


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("variavel", "valor_compativel"),
    [
        ("MODO_DE_EXECUCAO_DO_MODELO", "opencode_go"),
        ("MODO_DA_API_EXTERNA", "real"),
        ("MODO_DE_VERIFICACAO_FACTUAL", "real"),
        ("MODO_DO_INDICE_VETORIAL", "integral"),
    ],
)
def test_variaveis_legadas_aceitam_ausente_vazio_e_compativel_com_aviso(
    variavel: str, valor_compativel: str
) -> None:
    with warnings.catch_warnings(record=True) as capturados:
        warnings.simplefilter("always")
        carregar_configuracao_do_sistema(ambiente={}, carregar_arquivo_env=False)
        carregar_configuracao_do_sistema(ambiente={variavel: "   "}, carregar_arquivo_env=False)
    assert not capturados

    with pytest.warns(DeprecationWarning, match=variavel):
        carregar_configuracao_do_sistema(
            ambiente={variavel: f"  {valor_compativel.upper()}  "},
            carregar_arquivo_env=False,
        )


@pytest.mark.unitario
@pytest.mark.parametrize(
    "variavel",
    [
        "MODO_DE_EXECUCAO_DO_MODELO",
        "MODO_DA_API_EXTERNA",
        "MODO_DE_VERIFICACAO_FACTUAL",
        "MODO_DO_INDICE_VETORIAL",
    ],
)
def test_variaveis_legadas_rejeitam_valor_invalido_sem_ecoar_conteudo(variavel: str) -> None:
    segredo = "valor-arbitrario-sensivel-xyz"
    with pytest.raises(ErroDeConfiguracaoLegada) as erro:
        carregar_configuracao_do_sistema(
            ambiente={variavel: segredo},
            carregar_arquivo_env=False,
        )
    mensagem = str(erro.value)
    assert variavel in mensagem
    assert segredo not in mensagem


@pytest.mark.unitario
def test_caminho_amostra_legado_e_ignorado_com_aviso() -> None:
    with pytest.warns(DeprecationWarning, match="CAMINHO_DO_INDICE_FAISS_AMOSTRA"):
        carregar_configuracao_do_sistema(
            ambiente={"CAMINHO_DO_INDICE_FAISS_AMOSTRA": "dados/indice_vetorial_amostra"},
            carregar_arquivo_env=False,
        )


@pytest.mark.integracao_local
def test_precedencia_ambiente_sobre_env_e_respeitada_na_validacao_legada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("MODO_DE_EXECUCAO_DO_MODELO=simulado\n", encoding="utf-8")
    monkeypatch.delenv("MODO_DE_EXECUCAO_DO_MODELO", raising=False)
    with pytest.raises(ErroDeConfiguracaoLegada, match="MODO_DE_EXECUCAO_DO_MODELO"):
        carregar_configuracao_do_sistema(carregar_arquivo_env=True)

    # Ambiente sobrepoe .env
    monkeypatch.setenv("MODO_DE_EXECUCAO_DO_MODELO", "opencode_go")
    with pytest.warns(DeprecationWarning, match="MODO_DE_EXECUCAO_DO_MODELO"):
        carregar_configuracao_do_sistema(carregar_arquivo_env=True)


@pytest.mark.integracao_local
def test_workspace_id_langsmith_propaga_do_env_e_respeita_precedencia_do_ambiente(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LANGSMITH_WORKSPACE_ID=ws-do-env\n", encoding="utf-8")
    monkeypatch.delenv("LANGSMITH_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("LANGSMITH_TENANT_ID", raising=False)

    cfg_env = carregar_configuracao_do_sistema(carregar_arquivo_env=True)
    assert cfg_env.workspace_id_langsmith == "ws-do-env"
    assert os.environ.get("LANGSMITH_WORKSPACE_ID") == "ws-do-env"

    monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "ws-do-ambiente")
    cfg_amb = carregar_configuracao_do_sistema(carregar_arquivo_env=True)
    assert cfg_amb.workspace_id_langsmith == "ws-do-ambiente"
    assert os.environ.get("LANGSMITH_WORKSPACE_ID") == "ws-do-ambiente"

    # Ambiente explicito em dict nao altera os.environ
    cfg_dict = carregar_configuracao_do_sistema(
        ambiente={"LANGSMITH_WORKSPACE_ID": "ws-explicito"},
        carregar_arquivo_env=False,
    )
    assert cfg_dict.workspace_id_langsmith == "ws-explicito"
    assert os.environ.get("LANGSMITH_WORKSPACE_ID") == "ws-do-ambiente"
