"""Testes para cache de Nivel 2 (manifesto verificavel do indice FAISS integral)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fonte.cache import (
    gerar_e_salvar_manifesto_faiss,
    resolver_caminho_do_manifesto,
    validar_manifesto_faiss,
)
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.ferramentas.ferramenta_busca_vetorial import (
    BuscadorVetorialFaiss,
    ErroDeManifestoDeIndiceFaiss,
    resolver_arquivos_do_indice,
)
from fonte.preparacao.recursos_locais import (
    ErroDePreparacaoDeRecursoLocal,
    validar_indice_vetorial_configurado,
)
from testes.suporte_real import criar_indice_faiss_integral_sem_manifesto_temporario


def test_validacao_offline_exige_manifesto(tmp_path: Path) -> None:
    diretorio = tmp_path / "sem_manifesto"
    criar_indice_faiss_integral_sem_manifesto_temporario(diretorio)
    cfg = ConfiguracaoDoSistema(caminho_do_indice_vetorial_integral=diretorio)
    with pytest.raises(ErroDePreparacaoDeRecursoLocal, match="[Mm]anifesto"):
        validar_indice_vetorial_configurado(cfg, atualizar_manifesto=False)
    validar_indice_vetorial_configurado(cfg, atualizar_manifesto=True)
    assert validar_indice_vetorial_configurado(cfg, atualizar_manifesto=False)[1] == 3


@pytest.mark.integracao_local
def test_manifesto_valido_reaproveita_indice_sem_duplicar_arquivos(tmp_path: Path) -> None:
    diretorio = tmp_path / "integral"
    criar_indice_faiss_integral_sem_manifesto_temporario(diretorio)
    arquivos_antes = sorted(p.name for p in diretorio.iterdir())
    assert arquivos_antes == ["piloto_jev.faiss", "piloto_jev_chunks.json"]

    cfg = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=tmp_path / "banco.sqlite3",
        caminho_do_indice_vetorial_integral=diretorio,
    )
    dir_validado, total = validar_indice_vetorial_configurado(cfg, atualizar_manifesto=True)
    assert dir_validado == diretorio
    assert total == 3

    arquivos_depois = sorted(p.name for p in diretorio.iterdir())
    assert arquivos_depois == [
        "piloto_jev.faiss",
        "piloto_jev_chunks.json",
        "piloto_jev_manifesto.json",
    ]

    eventos: list[tuple[str, str]] = []
    buscador = BuscadorVetorialFaiss(
        diretorio,
        modo_do_indice="integral",
        exigir_manifesto=True,
        ao_consultar_cache=lambda nivel, status: eventos.append((nivel, status)),
    )
    assert buscador.manifesto_validado is not None
    assert buscador.manifesto_validado.quantidade_de_vetores == 3
    assert eventos == [("nivel_2_indice", "hit")]


@pytest.mark.integracao_local
def test_manifesto_invalida_alteracao_de_fonte_dimensao_versao_e_arquivo_faltante(
    tmp_path: Path,
) -> None:
    diretorio = tmp_path / "integral_mutado"
    criar_indice_faiss_integral_sem_manifesto_temporario(diretorio)
    caminho_faiss, caminho_json = resolver_arquivos_do_indice(diretorio, "integral")
    gerar_e_salvar_manifesto_faiss(
        diretorio,
        "integral",
        caminho_faiss=caminho_faiss,
        caminho_metadados=caminho_json,
        quantidade_de_vetores=3,
    )
    caminho_manifesto = resolver_caminho_do_manifesto(diretorio, "integral")

    # 1. Dimensao incompativel no manifesto
    dados = json.loads(caminho_manifesto.read_text(encoding="utf-8"))
    caminho_manifesto.write_text(json.dumps(dict(dados, dimensao=512)), encoding="utf-8")
    with pytest.raises(ErroDeManifestoDeIndiceFaiss, match="dimensao incompativel"):
        BuscadorVetorialFaiss(diretorio, modo_do_indice="integral")

    # 2. Versao do formato incompativel
    caminho_manifesto.write_text(json.dumps(dict(dados, versao_do_formato="9.9.9")), encoding="utf-8")
    with pytest.raises(ErroDeManifestoDeIndiceFaiss, match="versao do formato incompativel"):
        BuscadorVetorialFaiss(diretorio, modo_do_indice="integral")

    # 3. Alteracao no arquivo de metadados (hash SHA-256 diverge)
    caminho_manifesto.write_text(json.dumps(dados), encoding="utf-8")
    caminho_json.write_text(caminho_json.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ErroDeManifestoDeIndiceFaiss, match="Hash SHA-256"):
        BuscadorVetorialFaiss(diretorio, modo_do_indice="integral")

    # 4. Arquivo de metadados ausente
    caminho_json.unlink()
    resultado_ausente = validar_manifesto_faiss(
        diretorio,
        "integral",
        caminho_faiss=caminho_faiss,
        caminho_metadados=caminho_json,
    )
    assert resultado_ausente.valido is False
    assert resultado_ausente.estado == "invalido"


@pytest.mark.integracao_local
def test_exigir_manifesto_falha_quando_manifesto_ausente_e_integral_nao_inventa_download(
    tmp_path: Path,
) -> None:
    diretorio = tmp_path / "sem_manifesto"
    criar_indice_faiss_integral_sem_manifesto_temporario(diretorio)
    eventos: list[tuple[str, str]] = []
    with pytest.raises(ErroDeManifestoDeIndiceFaiss, match="preparar_recursos_locais.py"):
        BuscadorVetorialFaiss(
            diretorio,
            modo_do_indice="integral",
            exigir_manifesto=True,
            ao_consultar_cache=lambda nivel, status: eventos.append((nivel, status)),
        )
    assert eventos == [("nivel_2_indice", "miss")]

    cfg_integral = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=tmp_path / "banco.sqlite3",
        caminho_do_indice_vetorial_integral=tmp_path / "integral_inexistente",
    )
    with pytest.raises(ErroDePreparacaoDeRecursoLocal, match="piloto_jev.faiss"):
        validar_indice_vetorial_configurado(cfg_integral)
