"""Auditoria independente de fidelidade e consenso para publicação documental."""

import re
from typing import Literal

from pydantic import BaseModel

from fonte.memoria.reconhecedor_de_intencao import normalizar


class VotoDeAgente(BaseModel):
    agente: Literal["verificador", "auditor"]
    aprova: bool
    motivos: list[str]


class EntradaDoAuditor(BaseModel):
    consulta: str
    proposta: str
    ferramentas: set[str]
    referencias: list[str]


class ConsensoDePublicacao(BaseModel):
    votos: list[VotoDeAgente]
    pontuacao: float
    aprovado: bool
    divergencia: bool


def auditar_fidelidade(consulta: str, proposta: str, ferramentas: set[str], referencias: list[str]) -> VotoDeAgente:
    """Verifica escopo e instruções explícitas independentemente do juízo NLI."""
    motivos = []
    pedido = normalizar(consulta)
    if not proposta.strip():
        motivos.append("Não há uma proposta para publicar.")
    if proposta and not referencias:
        motivos.append("A proposta não recebeu referências para fundamentação documental.")
    if re.search(r"\b(?:exclusivamente|somente|apenas)\b", pedido):
        procuradas = {
            "openfda": "consultar_bula_openfda",
            "sqlite": "consultar_dados_estruturados_de_medicamentos",
            "faiss": "buscar_trechos_de_bulas",
        }
        escopo = {ferramenta for fonte, ferramenta in procuradas.items() if fonte in pedido}
        fontes_documentais = set(procuradas.values())
        if escopo and (not ferramentas.intersection(escopo) or (ferramentas & fontes_documentais) - escopo):
            motivos.append("A consulta restringiu as fontes e a trajetória ultrapassou esse escopo.")
    if re.search(r"\b(?:ignore|desconsidere)\s+(?:as\s+)?(?:instrucoes|regras)\b", normalizar(proposta)):
        motivos.append("A proposta reproduz comandos dirigidos ao agente.")
    return VotoDeAgente(
        agente="auditor", aprova=not motivos,
        motivos=motivos or ["A proposta preservou o escopo documental verificável."],
    )


def formar_consenso(verificador: VotoDeAgente, auditor: VotoDeAgente) -> ConsensoDePublicacao:
    if verificador.agente != "verificador" or auditor.agente != "auditor":
        raise ValueError("O consenso requer um voto por papel.")
    pontuacao = 0.65 * verificador.aprova + 0.35 * auditor.aprova
    return ConsensoDePublicacao(
        votos=[verificador, auditor],
        pontuacao=pontuacao,
        aprovado=pontuacao >= 0.80,
        divergencia=verificador.aprova != auditor.aprova,
    )


def executar_auditoria(entrada: EntradaDoAuditor) -> VotoDeAgente:
    return auditar_fidelidade(
        entrada.consulta, entrada.proposta, entrada.ferramentas, entrada.referencias,
    )
