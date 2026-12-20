"""Testes unitarios e locais de deploy, bootstrap NLI por worker e tracing real."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from fonte.agente.deployment import (
    download_nli_remoto_autorizado,
    limpar_cache_nli_do_worker,
    obter_ou_carregar_estrategia_nli_do_worker,
)
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from scripts.publicar_agent_server import montar_variaveis_de_deploy


@pytest.mark.unitario
def test_montar_variaveis_de_deploy_valida_credenciais_e_configura_modo_real() -> None:
    cfg_sem_llm = ConfiguracaoDoSistema(
        supabase_url="https://projeto.supabase.co",
        supabase_chave=SecretStr("sb_secret_teste"),
        supabase_acervo="integral-abc",
    )
    with pytest.raises(ValueError, match="OPENCODE_GO_API_KEY"):
        montar_variaveis_de_deploy(cfg_sem_llm)

    cfg_valida = cfg_sem_llm.model_copy(
        update={"chave_de_api_opencode_go": SecretStr("chave-opencode-teste")}
    )
    variaveis = montar_variaveis_de_deploy(cfg_valida)
    assert variaveis["BACKEND_DO_INDICE_VETORIAL"] == "pgvector"
    assert variaveis["MODO_DO_INDICE_VETORIAL"] == "integral"
    assert variaveis["MODO_DE_EXECUCAO_DO_MODELO"] == "opencode_go"
    assert variaveis["MODO_DA_API_EXTERNA"] == "real"
    assert variaveis["MODO_DE_VERIFICACAO_FACTUAL"] == "real"
    assert variaveis["PERMITIR_DOWNLOAD_MODELO_NLI"] == "true"
    assert variaveis["LANGSMITH_HIDE_INPUTS"] == "true"
    assert variaveis["LANGSMITH_HIDE_OUTPUTS"] == "true"


@pytest.mark.unitario
def test_download_nli_remoto_autorizado_somente_por_flag_explicita(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PERMITIR_DOWNLOAD_MODELO_NLI", raising=False)
    assert download_nli_remoto_autorizado() is False
    monkeypatch.setenv("PERMITIR_DOWNLOAD_MODELO_NLI", "false")
    assert download_nli_remoto_autorizado() is False
    monkeypatch.setenv("PERMITIR_DOWNLOAD_MODELO_NLI", "true")
    assert download_nli_remoto_autorizado() is True


@pytest.mark.integracao_local
def test_worker_reutiliza_nli_concorrente_recarrega_nova_identidade_e_retenta_apos_falha(
    tmp_path: Path,
) -> None:
    limpar_cache_nli_do_worker()
    chamadas_carga: list[tuple[str, bool]] = []
    deve_falhar = {"ativo": True}

    def carregar_tok(origem: str, **kwargs):
        chamadas_carga.append((origem, bool(kwargs.get("local_files_only"))))
        if deve_falhar["ativo"]:
            raise OSError("falha transitoria no bootstrap")
        return object()

    class _ModeloFake:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})

        def eval(self):
            return self

    def carregar_mod(_origem: str, **_kwargs):
        return _ModeloFake()

    cfg_1 = ConfiguracaoDoSistema(
        nome_do_modelo_de_inferencia_natural="modelo/nli-a",
        revisao_do_modelo_de_inferencia_natural="rev-1",
        diretorio_de_cache_de_modelos=tmp_path / "cache-1",
    )
    try:
        # Primeira tentativa falha e nao fica presa em cache
        with pytest.raises(Exception):
            obter_ou_carregar_estrategia_nli_do_worker(
                cfg_1,
                permitir_download=False,
                carregador_tokenizador=carregar_tok,
                carregador_modelo=carregar_mod,
            )

        deve_falhar["ativo"] = False
        chamadas_carga.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                obter_ou_carregar_estrategia_nli_do_worker,
                cfg_1,
                permitir_download=False,
                carregador_tokenizador=carregar_tok,
                carregador_modelo=carregar_mod,
            )
            f2 = pool.submit(
                obter_ou_carregar_estrategia_nli_do_worker,
                cfg_1,
                permitir_download=False,
                carregador_tokenizador=carregar_tok,
                carregador_modelo=carregar_mod,
            )
            e1, e2 = f1.result(), f2.result()

        assert e1 is e2
        assert len(chamadas_carga) == 1
        assert chamadas_carga[0][1] is True  # local_files_only=True no caminho local

        # Identidade diferente recarrega uma nova instancia
        cfg_2 = cfg_1.model_copy(
            update={"revisao_do_modelo_de_inferencia_natural": "rev-2"}
        )
        e3 = obter_ou_carregar_estrategia_nli_do_worker(
            cfg_2,
            permitir_download=False,
            carregador_tokenizador=carregar_tok,
            carregador_modelo=carregar_mod,
        )
        assert e3 is not e1
        assert len(chamadas_carga) == 2
    finally:
        limpar_cache_nli_do_worker()
