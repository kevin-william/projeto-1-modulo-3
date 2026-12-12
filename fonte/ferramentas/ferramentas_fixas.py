"""Ferramentas deterministicas (hardcoded) para o dominio de bulas e interacoes."""

from __future__ import annotations

import json
import re
import unicodedata

from langchain_core.tools import BaseTool, tool

from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)

SINONIMOS_DE_MEDICAMENTOS: dict[str, str] = {
    "aas": "acido acetilsalicilico",
    "aspirina": "acido acetilsalicilico",
    "warfarina": "varfarina",
    "varfarina sodica": "varfarina",
    "losartana potassica": "losartana",
    "dipirona monoidratada": "dipirona",
    "bissulfato de clopidogrel": "clopidogrel",
}

CONTRAINDICACOES_BASICAS_CONHECIDAS: dict[str, tuple[str, str, str]] = {
    "ibuprofeno::varfarina": (
        "grave",
        "Bula profissional varfarina sodica - secao Interacoes Medicamentosas",
        "Associacao de anticoagulante cumarinico com ibuprofeno eleva o risco de sangramento gastrointestinal.",
    ),
    "acido acetilsalicilico::varfarina": (
        "grave",
        "Bula profissional varfarina sodica - secao Interacoes Medicamentosas",
        "Salicilatos potencializam o risco hemorragico quando usados com varfarina.",
    ),
    "clopidogrel::omeprazol": (
        "grave",
        "Bula profissional clopidogrel - secao Interacoes Medicamentosas",
        "Omeprazol reduz a ativacao do clopidogrel via inibicao de CYP2C19.",
    ),
}


def normalizar_texto_de_medicamento(nome_bruto: str) -> str:
    """Normaliza acentos, espacos, caixa e sinonimos comuns de um medicamento."""
    sem_acentos = (
        unicodedata.normalize("NFKD", nome_bruto)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    texto_limpo = re.sub(r"[^a-z0-9\s]", " ", sem_acentos)
    texto_limpo = re.sub(r"\s+", " ", texto_limpo).strip()
    return SINONIMOS_DE_MEDICAMENTOS.get(texto_limpo, texto_limpo)


def gerar_chave_canonica_do_par(medicamento_a: str, medicamento_b: str) -> str:
    """Gera chave simetrica ordenada alfabeticamente para um par de medicamentos."""
    primeiro = normalizar_texto_de_medicamento(medicamento_a)
    segundo = normalizar_texto_de_medicamento(medicamento_b)
    ordenados = sorted([primeiro, segundo])
    return f"{ordenados[0]}::{ordenados[1]}"


@tool
def normalizar_nome_de_medicamento(nome_do_medicamento: str) -> str:
    """[Hardcoded] Normaliza o nome de um medicamento para forma padronizada sem acentos."""
    return normalizar_texto_de_medicamento(nome_do_medicamento)


@tool
def gerar_pares_canonicos_de_medicamentos(medicamentos: list[str]) -> list[str]:
    """[Hardcoded] Gera pares canonicos unicos entre dois ou mais medicamentos informados."""
    normalizados: list[str] = []
    for item in medicamentos:
        nome = normalizar_texto_de_medicamento(item)
        if nome and nome not in normalizados:
            normalizados.append(nome)
    if len(normalizados) < 2:
        return []
    pares: list[str] = []
    for indice_a in range(len(normalizados)):
        for indice_b in range(indice_a + 1, len(normalizados)):
            chave = gerar_chave_canonica_do_par(
                normalizados[indice_a], normalizados[indice_b]
            )
            if chave not in pares:
                pares.append(chave)
    return sorted(pares)


@tool
def verificar_contraindicacao_basica(
    medicamento_origem: str,
    medicamento_destino: str,
) -> str:
    """[Hardcoded] Verifica contraindicacao basica deterministica para um par de medicamentos."""
    chave = gerar_chave_canonica_do_par(medicamento_origem, medicamento_destino)
    registro = CONTRAINDICACOES_BASICAS_CONHECIDAS.get(chave)
    if registro is None:
        resultado = ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
            origem=OrigemDaEvidencia.REGRA_INTERNA,
            evidencias=[],
            mensagem_de_diagnostico=f"Nenhuma contraindicacao basica registrada para '{chave}'.",
        )
        return resultado.model_dump_json()

    gravidade, referencia, resumo = registro
    resultado = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
        origem=OrigemDaEvidencia.REGRA_INTERNA,
        evidencias=[
            EvidenciaDocumental(
                identificador=f"regra-basica-{chave}",
                referencia=referencia,
                trecho_ou_dado=f"Gravidade {gravidade}: {resumo}",
                origem=OrigemDaEvidencia.REGRA_INTERNA,
            )
        ],
    )
    return resultado.model_dump_json()


def obter_ferramentas_fixas() -> list[BaseTool]:
    """Retorna a lista de ferramentas deterministicas (hardcoded) do dominio."""
    return [
        normalizar_nome_de_medicamento,
        gerar_pares_canonicos_de_medicamentos,
        verificar_contraindicacao_basica,
    ]
