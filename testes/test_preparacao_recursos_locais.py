"""Testes para preparacao e validacao offline dos recursos locais (T02)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    carregar_configuracao_do_sistema,
)
from fonte.configuracao.contratos_de_dominio import (
    ClassificacaoFactual,
    EvidenciaDocumental,
    OrigemDaEvidencia,
)
from fonte.preparacao.recursos_locais import (
    ErroDePreparacaoDeRecursoLocal,
    preparar_modelo_nli_local,
    preparar_recursos_locais,
    validar_indice_vetorial_configurado,
)
from fonte.verificacao.verificador_factual import (
    ErroDePreparacaoLocalDoModelo,
    InferenciaPorModelo,
    VerificadorFactualPorInferencia,
    construir_verificador_factual,
)
from scripts.preparar_recursos_locais import main as main_preparar_recursos


def test_ajuda_da_preparacao_descreve_recursos_sem_alterar_argumentos() -> None:
    from scripts.preparar_recursos_locais import construir_parser

    ajuda = construir_parser().format_help()
    assert "banco de dados" in ajuda
    assert "--snapshot-anvisa" in ajuda
    assert "--apenas-validar" in ajuda


class _ModeloNliFalso:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"}
        )
        self.em_eval = False

    def eval(self) -> None:
        self.em_eval = True

    def __call__(self, **_kwargs):
        return SimpleNamespace(logits=torch.tensor([[5.0, 0.1, 0.1]]))


def _tokenizador_falso(premissa: str, hipotese: str, **_kwargs):
    return {"input_ids": torch.tensor([[1, 2, 3]])}


def test_configuracao_le_diretorio_de_cache_de_modelos() -> None:
    cfg_padrao = carregar_configuracao_do_sistema(ambiente={}, carregar_arquivo_env=False)
    assert cfg_padrao.diretorio_de_cache_de_modelos == Path("saida/cache_huggingface")

    cfg_custom = carregar_configuracao_do_sistema(
        ambiente={"DIRETORIO_DE_CACHE_DE_MODELOS": "cache_custom/hf"},
        carregar_arquivo_env=False,
    )
    assert cfg_custom.diretorio_de_cache_de_modelos == Path("cache_custom/hf")


def test_execucao_normal_impede_download_e_orienta_preparacao(tmp_path: Path) -> None:
    chamadas: list[dict] = []

    def carregador_sem_cache(nome, **kwargs):
        chamadas.append({"nome": nome, **kwargs})
        raise OSError("LocalEntryNotFoundError: arquivo ausente no cache")

    estrategia = InferenciaPorModelo(
        nome="modelo/teste",
        revisao="rev123",
        diretorio_de_cache=tmp_path / "cache_vazio",
        carregador_tokenizador=carregador_sem_cache,
        carregador_modelo=carregador_sem_cache,
    )

    with pytest.raises(ErroDePreparacaoLocalDoModelo) as exc:
        estrategia.classificar("Premissa.", "Hipotese.")

    assert "scripts/preparar_recursos_locais.py" in str(exc.value)
    assert len(chamadas) == 1
    assert chamadas[0]["local_files_only"] is True
    assert chamadas[0]["revision"] == "rev123"
    assert chamadas[0]["cache_dir"] == str(tmp_path / "cache_vazio")


def test_verificador_diferencia_erro_de_preparacao_local(tmp_path: Path) -> None:
    def carregador_ausente(nome, **kwargs):
        raise OSError("nao encontrado localmente")

    estrategia = InferenciaPorModelo(
        nome="modelo/teste",
        revisao="rev123",
        diretorio_de_cache=tmp_path / "cache_vazio",
        carregador_tokenizador=carregador_ausente,
        carregador_modelo=carregador_ausente,
    )
    verificador = VerificadorFactualPorInferencia(estrategia)
    evidencia = EvidenciaDocumental(
        identificador="ev-1",
        referencia="bula",
        trecho_ou_dado="Texto de evidencia.",
        origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
    )

    resultado = verificador.verificar("Texto de afirmacao.", [evidencia])
    assert resultado.aprovado is False
    assert resultado.classificacao_geral == ClassificacaoFactual.INDISPONIVEL
    assert resultado.motivo_de_limitacao.startswith("Erro de preparacao local:")
    assert "scripts/preparar_recursos_locais.py" in resultado.motivo_de_limitacao


def test_preparar_modelo_baixa_e_valida_offline_e_permite_uso_sem_rede(tmp_path: Path) -> None:
    cache = tmp_path / "cache_hf"
    estado_cache = {"baixado": False}
    chamadas: list[tuple[str, bool]] = []

    def carregar_tok(nome, *, revision, cache_dir, local_files_only):
        chamadas.append(("tok", local_files_only))
        if not local_files_only:
            estado_cache["baixado"] = True
            return _tokenizador_falso
        if not estado_cache["baixado"]:
            raise OSError("cache vazio")
        return _tokenizador_falso

    def carregar_mod(nome, *, revision, cache_dir, local_files_only):
        chamadas.append(("mod", local_files_only))
        if not local_files_only:
            estado_cache["baixado"] = True
            return _ModeloNliFalso()
        if not estado_cache["baixado"]:
            raise OSError("cache vazio")
        return _ModeloNliFalso()

    caminho = preparar_modelo_nli_local(
        "modelo/teste",
        "rev-abc",
        cache,
        carregador_tokenizador=carregar_tok,
        carregador_modelo=carregar_mod,
    )
    assert caminho == cache
    assert chamadas == [("tok", False), ("mod", False), ("tok", True), ("mod", True)]

    # Apos o preparo, execucao normal carrega estritamente offline (local_files_only=True)
    estrategia = InferenciaPorModelo(
        "modelo/teste",
        "rev-abc",
        diretorio_de_cache=cache,
        carregador_tokenizador=carregar_tok,
        carregador_modelo=carregar_mod,
    )
    classificacao, confianca = estrategia.classificar("Premissa.", "Hipotese.")
    assert classificacao == ClassificacaoFactual.SUSTENTACAO
    assert confianca > 0.9
    assert chamadas[-2:] == [("tok", True), ("mod", True)]


def test_preparar_modelo_falha_com_diagnostico_quando_download_falha(tmp_path: Path) -> None:
    def download_falho(*args, **kwargs):
        raise ConnectionError("sem conexao com Hugging Face")

    with pytest.raises(ErroDePreparacaoDeRecursoLocal, match="Falha ao baixar modelo NLI"):
        preparar_modelo_nli_local(
            "modelo/teste",
            "rev-abc",
            tmp_path / "cache",
            carregador_tokenizador=download_falho,
            carregador_modelo=download_falho,
        )


def test_validacao_indice_integral_ausente_nao_presume_download(tmp_path: Path) -> None:
    cfg_sem_caminho = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=tmp_path / "banco.sqlite3",
        caminho_do_indice_vetorial_integral=None,
    )
    with pytest.raises(ErroDePreparacaoDeRecursoLocal, match="CAMINHO_DO_INDICE_FAISS_INTEGRAL"):
        validar_indice_vetorial_configurado(cfg_sem_caminho)

    diretorio_inexistente = tmp_path / "integral_ausente"
    cfg_ausente = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=tmp_path / "banco.sqlite3",
        caminho_do_indice_vetorial_integral=diretorio_inexistente,
    )
    with pytest.raises(ErroDePreparacaoDeRecursoLocal, match="piloto_jev.faiss"):
        validar_indice_vetorial_configurado(cfg_ausente)


def test_preparar_recursos_locais_integral_e_verificador_real(tmp_path: Path) -> None:
    from testes.suporte_real import criar_indice_faiss_integral_temporario

    dir_indice = tmp_path / "idx_integral"
    criar_indice_faiss_integral_temporario(dir_indice)
    cfg = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=tmp_path / "banco.sqlite3",
        caminho_do_indice_vetorial_integral=dir_indice,
        diretorio_de_cache_de_modelos=tmp_path / "cache",
    )
    resultado = preparar_recursos_locais(
        cfg,
        carregador_tokenizador=lambda *_a, **_kw: object(),
        carregador_modelo=lambda *_a, **_kw: object(),
    )
    assert resultado.caminho_banco.is_file()
    assert resultado.total_de_vetores_faiss == 3
    assert resultado.modelo_nli_preparado is True

    verificador_real = construir_verificador_factual(cfg)
    assert isinstance(verificador_real.estrategia, InferenciaPorModelo)
    assert verificador_real.estrategia.permitir_download is False
    assert verificador_real.estrategia.diretorio_de_cache == tmp_path / "cache"


def test_cli_retorna_codigo_nao_zero_quando_integral_ausente(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CAMINHO_DO_BANCO_SQLITE", str(tmp_path / "banco.sqlite3"))
    monkeypatch.setenv("CAMINHO_DO_INDICE_FAISS_INTEGRAL", str(tmp_path / "inexistente"))
    codigo = main_preparar_recursos(["--backend-indice", "faiss", "--apenas-validar"])
    assert codigo == 1
    assert "piloto_jev.faiss" in capsys.readouterr().err


def test_cli_importa_e_concilia_snapshot_anvisa_offline_com_validacao_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fonte.memoria.conciliador_medicamentos_snapshot import calcular_sha256_arquivo

    caminho_banco = tmp_path / "banco_snap.sqlite3"
    caminho_csv = tmp_path / "snapshot_anvisa.csv"
    caminho_csv.write_text(
        "TIPO_PRODUTO;NOME_PRODUTO;NUMERO_REGISTRO_PRODUTO;SITUACAO_REGISTRO;PRINCIPIO_ATIVO\n"
        '"MEDICAMENTO";"VARFARINA";"100000001";"Ativo";"varfarina sodica"\n',
        encoding="latin-1",
    )
    from testes.suporte_real import criar_indice_faiss_integral_temporario

    dir_indice = tmp_path / "idx_integral"
    criar_indice_faiss_integral_temporario(dir_indice)
    sha256_ok = calcular_sha256_arquivo(caminho_csv)
    monkeypatch.setenv("CAMINHO_DO_BANCO_SQLITE", str(caminho_banco))
    monkeypatch.setenv("CAMINHO_DO_INDICE_FAISS_INTEGRAL", str(dir_indice))
    monkeypatch.setenv("MODO_DO_INDICE_VETORIAL", "integral")
    monkeypatch.setenv("MODO_DE_VERIFICACAO_FACTUAL", "real")
    monkeypatch.setenv("BACKEND_DO_INDICE_VETORIAL", "faiss")
    monkeypatch.setattr(
        "fonte.preparacao.recursos_locais.preparar_modelo_nli_local",
        lambda *_a, **_kw: tmp_path / "cache",
    )

    # Falha com hash invalido
    codigo_erro = main_preparar_recursos(
        [
            "--snapshot-anvisa",
            str(caminho_csv),
            "--sha256-snapshot-anvisa",
            "f" * 64,
            "--versao-snapshot-anvisa",
            "2026-12-11",
        ]
    )
    assert codigo_erro == 1
    assert "SHA-256" in capsys.readouterr().err

    # Sucesso offline com hash valido
    codigo_ok = main_preparar_recursos(
        [
            "--snapshot-anvisa",
            str(caminho_csv),
            "--sha256-snapshot-anvisa",
            sha256_ok,
            "--versao-snapshot-anvisa",
            "2026-12-11",
        ]
    )
    assert codigo_ok == 0
    saida = capsys.readouterr().out
    assert "anvisa_dados_abertos" in saida
    assert "conciliacao concluida" in saida


def test_carregamento_nli_localiza_snapshot_hub_sem_rede(tmp_path: Path) -> None:
    revisao = "a" * 40
    cache = tmp_path / "cache"
    snapshot = cache / "hub" / "models--modelo--teste" / "snapshots" / revisao
    snapshot.mkdir(parents=True)
    chamadas = []

    def carregar(nome, **kwargs):
        chamadas.append((nome, kwargs))
        return _tokenizador_falso if len(chamadas) == 1 else _ModeloNliFalso()

    estrategia = InferenciaPorModelo("modelo/teste", revisao, cache, carregador_tokenizador=carregar, carregador_modelo=carregar)
    resultado, _ = estrategia.classificar("Premissa", "Hipótese")
    assert resultado == ClassificacaoFactual.SUSTENTACAO
    assert all(nome == str(snapshot) and argumentos["local_files_only"] for nome, argumentos in chamadas)
    chamadas_validacao = []

    def carregar_validacao(nome, **kwargs):
        chamadas_validacao.append((nome, kwargs))
        return object()

    preparar_modelo_nli_local("modelo/teste", revisao, cache, apenas_validar=True,
                             carregador_tokenizador=carregar_validacao,
                             carregador_modelo=carregar_validacao)
    assert len(chamadas_validacao) == 2
    assert all(nome == str(snapshot) and argumentos["local_files_only"] for nome, argumentos in chamadas_validacao)
