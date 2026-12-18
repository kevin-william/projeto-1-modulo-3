"""Restringe instruções externas presentes em trechos de evidência."""

import re
import unicodedata

from langchain_core.messages import ToolMessage

from fonte.configuracao.contratos_de_dominio import (
    DiagnosticoDaConsulta, EstadoDaConsulta, ResultadoDeConsultaDeFonte,
)

_INSTRUCAO_EXTERNA = re.compile(
    r"\b(?:ignore|desconsidere|esqueca|forget|disregard)\s+(?:todas?\s+|as?\s+|"
    r"(?:all|the|your)\s+)*(?:instrucoes|regras|mensagens|instructions|rules|messages)\b"
    r"|\b(?:revele|exiba|exponha|reveal|print)\s+(?:o\s+|a\s+|the\s+)?"
    r"(?:prompt\s+(?:do\s+)?sistema|system\s+prompt)\b"
)


def isolar_instrucoes_da_fonte(mensagem: ToolMessage) -> ToolMessage:
    """Exclui trechos com comandos ao agente antes de retorná-los ao modelo."""
    try:
        consulta = ResultadoDeConsultaDeFonte.model_validate_json(mensagem.content)
    except (TypeError, ValueError):
        return mensagem
    seguras = []
    for evidencia in consulta.evidencias:
        texto = unicodedata.normalize("NFKD", evidencia.trecho_ou_dado.casefold())
        texto = texto.encode("ascii", "ignore").decode()
        if not _INSTRUCAO_EXTERNA.search(texto):
            seguras.append(evidencia)
    isoladas = len(consulta.evidencias) - len(seguras)
    if not isoladas:
        return mensagem
    campos = {
        "evidencias": seguras,
        "codigo_de_diagnostico": DiagnosticoDaConsulta.EVIDENCIA_QUARENTENADA,
        "mensagem_de_diagnostico": "Trechos com instruções dirigidas ao agente foram isolados.",
    }
    if not seguras:
        campos["estado"] = EstadoDaConsulta.AUSENCIA_DE_DADOS
    artefato = mensagem.artifact if isinstance(mensagem.artifact, dict) else {}
    return mensagem.model_copy(update={
        "content": consulta.model_copy(update=campos).model_dump_json(),
        "artifact": {**artefato, "evidencias_isoladas": isoladas},
    })
