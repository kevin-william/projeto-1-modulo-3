"""Redação conservadora a partir de registros e trechos já selecionados."""

import json
import re

from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, NivelDeGravidade, OrigemDaEvidencia
from fonte.ferramentas.escopo_de_evidencias import _menciona_algum_nome, _termos_para_interacao


def redigir_interacao_do_catalogo(evidencias: list[EvidenciaDocumental]) -> str | None:
    """Separa o padrão afirmativo de dois efeitos do resumo do catálogo."""
    if len(evidencias) != 1:
        return None
    try:
        registro = json.loads(evidencias[0].trecho_ou_dado)
    except (ValueError, TypeError):
        return None
    if not isinstance(registro, dict):
        return None
    origem = registro.get("medicamento_origem")
    destino = registro.get("medicamento_destino")
    gravidade = registro.get("nivel_de_gravidade")
    resumo = registro.get("resumo_clinico")
    if not all(isinstance(campo, str) and campo.strip() for campo in (origem, destino, gravidade, resumo)):
        return None
    if gravidade not in {nivel.value for nivel in NivelDeGravidade}:
        return None
    efeitos = re.fullmatch(
        r"(O uso concomitante de [^.!?;]+?) aumenta (o risco de [^.!?;]+?) e potencializa (o efeito [^.!?;]+)\.",
        resumo.strip(),
    )
    if not efeitos or efeitos[1].endswith((" nao", " não")):
        return None
    sujeito, primeiro, segundo = efeitos.groups()
    return (
        f"A interação entre {origem} e {destino} está registrada no banco com gravidade classificada como {gravidade}. "
        f"{sujeito} aumenta {primeiro}. {sujeito} potencializa {segundo}."
    )


def selecionar_frase_da_bula(
    evidencias: list[EvidenciaDocumental], medicamento: str,
) -> str | None:
    """Seleciona uma frase inteira que menciona o medicamento e preserva o contexto."""
    termos = _termos_para_interacao(medicamento)
    for item in evidencias:
        if item.origem not in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL):
            continue
        texto = " ".join(item.trecho_ou_dado.split())
        for frase in re.split(r"(?<=[.!?])\s+", texto):
            if (
                35 <= len(frase) <= 360 and frase[0].isupper() and frase.endswith(".")
                and ";" not in frase and _menciona_algum_nome(frase, termos)
            ):
                return frase
    return None
