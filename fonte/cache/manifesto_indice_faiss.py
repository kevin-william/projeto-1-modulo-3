"""Manifesto verificavel de Nivel 2 para validar e reaproveitar indices FAISS existentes (T09)."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from fonte.adaptadores.vetorizador_compativel import (
    DIMENSAO_DO_VETOR,
    NOME_DO_MODELO_DE_VETORES,
)

VERSAO_FORMATO_MANIFESTO_FAISS = "1.0.0"
VERSAO_SEGMENTADOR_PADRAO = "chunks-v1"
TIPO_DE_INDICE_ESPERADO = "IndexFlatIP"


class ManifestoDeIndiceFaiss(BaseModel):
    """Contrato do manifesto verificavel para artefatos de busca vetorial FAISS."""

    versao_do_formato: str = VERSAO_FORMATO_MANIFESTO_FAISS
    modo_do_indice: Literal["amostra", "integral"]
    versao_do_segmentador: str = VERSAO_SEGMENTADOR_PADRAO
    identificador_do_vetorizador: str = NOME_DO_MODELO_DE_VETORES
    dimensao: int = Field(default=DIMENSAO_DO_VETOR, gt=0)
    tipo_de_indice: str = TIPO_DE_INDICE_ESPERADO
    quantidade_de_vetores: int = Field(..., gt=0)
    arquivo_faiss: str = Field(..., min_length=1)
    sha256_faiss: str = Field(..., min_length=64, max_length=64)
    arquivo_metadados: str = Field(..., min_length=1)
    sha256_metadados: str = Field(..., min_length=64, max_length=64)
    gerado_em_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(frozen=True)
class ResultadoDeValidacaoDeManifesto:
    """Resultado estruturado da validacao do manifesto de Nivel 2."""

    valido: bool
    estado: Literal["hit", "ausente", "invalido"]
    caminho_manifesto: Path
    manifesto: ManifestoDeIndiceFaiss | None = None
    motivo: str = ""


def resolver_caminho_do_manifesto(
    diretorio_do_indice: Path,
    modo_do_indice: Literal["amostra", "integral"],
) -> Path:
    """Retorna o caminho do manifesto verificavel sem duplicar os arquivos FAISS."""
    nome = (
        "piloto_jev_manifesto.json"
        if modo_do_indice == "integral"
        else "amostra_bulas_manifesto.json"
    )
    return Path(diretorio_do_indice) / nome


def calcular_sha256_arquivo(caminho: Path) -> str:
    """Calcula SHA-256 em blocos para validar integridade sem carregar tudo em memoria."""
    digest = hashlib.sha256()
    with Path(caminho).open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(65536), b""):
            digest.update(bloco)
    return digest.hexdigest()


def gerar_e_salvar_manifesto_faiss(
    diretorio_do_indice: Path,
    modo_do_indice: Literal["amostra", "integral"],
    *,
    caminho_faiss: Path,
    caminho_metadados: Path,
    quantidade_de_vetores: int,
    versao_do_segmentador: str = VERSAO_SEGMENTADOR_PADRAO,
    identificador_do_vetorizador: str = NOME_DO_MODELO_DE_VETORES,
    dimensao: int = DIMENSAO_DO_VETOR,
) -> ManifestoDeIndiceFaiss:
    """Gera e grava atomicamente o manifesto verificavel ao lado do indice existente."""
    manifesto = ManifestoDeIndiceFaiss(
        modo_do_indice=modo_do_indice,
        versao_do_segmentador=versao_do_segmentador,
        identificador_do_vetorizador=identificador_do_vetorizador,
        dimensao=dimensao,
        tipo_de_indice=TIPO_DE_INDICE_ESPERADO,
        quantidade_de_vetores=quantidade_de_vetores,
        arquivo_faiss=caminho_faiss.name,
        sha256_faiss=calcular_sha256_arquivo(caminho_faiss),
        arquivo_metadados=caminho_metadados.name,
        sha256_metadados=calcular_sha256_arquivo(caminho_metadados),
    )
    caminho_manifesto = resolver_caminho_do_manifesto(diretorio_do_indice, modo_do_indice)
    caminho_temporario = caminho_manifesto.with_suffix(".json.tmp")
    caminho_temporario.write_text(
        manifesto.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    os.replace(caminho_temporario, caminho_manifesto)
    return manifesto


def validar_manifesto_faiss(
    diretorio_do_indice: Path,
    modo_do_indice: Literal["amostra", "integral"],
    *,
    caminho_faiss: Path,
    caminho_metadados: Path,
    versao_do_formato_esperada: str = VERSAO_FORMATO_MANIFESTO_FAISS,
    versao_do_segmentador_esperada: str = VERSAO_SEGMENTADOR_PADRAO,
    identificador_do_vetorizador_esperado: str = NOME_DO_MODELO_DE_VETORES,
    dimensao_esperada: int = DIMENSAO_DO_VETOR,
) -> ResultadoDeValidacaoDeManifesto:
    """Valida manifesto contra hashes, formato, segmentador, vetorizador e dimensao."""
    caminho_manifesto = resolver_caminho_do_manifesto(diretorio_do_indice, modo_do_indice)
    if not caminho_manifesto.is_file():
        return ResultadoDeValidacaoDeManifesto(
            valido=False,
            estado="ausente",
            caminho_manifesto=caminho_manifesto,
            motivo=f"Manifesto '{caminho_manifesto.name}' ausente.",
        )

    try:
        manifesto = ManifestoDeIndiceFaiss.model_validate_json(
            caminho_manifesto.read_text(encoding="utf-8")
        )
    except (ValueError, ValidationError) as erro:
        return ResultadoDeValidacaoDeManifesto(
            valido=False,
            estado="invalido",
            caminho_manifesto=caminho_manifesto,
            motivo=f"Manifesto FAISS corrompido ou fora do esquema ({type(erro).__name__}).",
        )

    verificacoes = [
        (
            manifesto.versao_do_formato == versao_do_formato_esperada,
            f"versao do formato incompativel ({manifesto.versao_do_formato} != {versao_do_formato_esperada})",
        ),
        (
            manifesto.modo_do_indice == modo_do_indice,
            f"modo do indice incompativel ({manifesto.modo_do_indice} != {modo_do_indice})",
        ),
        (
            manifesto.versao_do_segmentador == versao_do_segmentador_esperada,
            f"versao do segmentador incompativel ({manifesto.versao_do_segmentador} != {versao_do_segmentador_esperada})",
        ),
        (
            manifesto.identificador_do_vetorizador == identificador_do_vetorizador_esperado,
            f"vetorizador incompativel ({manifesto.identificador_do_vetorizador} != {identificador_do_vetorizador_esperado})",
        ),
        (
            manifesto.dimensao == dimensao_esperada,
            f"dimensao incompativel ({manifesto.dimensao} != {dimensao_esperada})",
        ),
        (
            manifesto.tipo_de_indice == TIPO_DE_INDICE_ESPERADO,
            f"tipo de indice incompativel ({manifesto.tipo_de_indice} != {TIPO_DE_INDICE_ESPERADO})",
        ),
        (
            manifesto.arquivo_faiss == caminho_faiss.name and caminho_faiss.is_file(),
            f"arquivo FAISS '{caminho_faiss.name}' ausente ou divergente",
        ),
        (
            manifesto.arquivo_metadados == caminho_metadados.name and caminho_metadados.is_file(),
            f"arquivo de metadados '{caminho_metadados.name}' ausente ou divergente",
        ),
    ]
    for ok, motivo in verificacoes:
        if not ok:
            return ResultadoDeValidacaoDeManifesto(
                valido=False,
                estado="invalido",
                caminho_manifesto=caminho_manifesto,
                manifesto=manifesto,
                motivo=f"Manifesto FAISS incompativel: {motivo}.",
            )

    if calcular_sha256_arquivo(caminho_faiss) != manifesto.sha256_faiss:
        return ResultadoDeValidacaoDeManifesto(
            valido=False,
            estado="invalido",
            caminho_manifesto=caminho_manifesto,
            manifesto=manifesto,
            motivo=f"Hash SHA-256 do arquivo '{caminho_faiss.name}' diverge do manifesto.",
        )

    if calcular_sha256_arquivo(caminho_metadados) != manifesto.sha256_metadados:
        return ResultadoDeValidacaoDeManifesto(
            valido=False,
            estado="invalido",
            caminho_manifesto=caminho_manifesto,
            manifesto=manifesto,
            motivo=f"Hash SHA-256 do arquivo '{caminho_metadados.name}' diverge do manifesto.",
        )

    return ResultadoDeValidacaoDeManifesto(
        valido=True,
        estado="hit",
        caminho_manifesto=caminho_manifesto,
        manifesto=manifesto,
    )
