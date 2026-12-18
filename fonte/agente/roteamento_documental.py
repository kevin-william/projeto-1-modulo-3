"""Seleção explícita de especialistas por capacidade documental."""

import re
from typing import Literal

from pydantic import BaseModel

from fonte.agente.consultas_documentais_do_turno import solicitou_catalogo_sqlite

DestinoDocumental = Literal["pesquisador", "pesquisador_catalogo", "pesquisador_regulatorio", "verificador"]
CAPACIDADES = {
    "pesquisa-documental-de-bulas": "pesquisador",
    "consulta-catalogo-sqlite": "pesquisador_catalogo",
    "consulta-regulatoria-openfda": "pesquisador_regulatorio",
    "verificar-escopo": "verificador",
}


class DecisaoDeRoteamento(BaseModel):
    capacidade: str
    destino: DestinoDocumental
    motivo: str


def rotear_consulta(consulta: str, pares: list[tuple[str, str]] | None) -> DecisaoDeRoteamento:
    if pares == []:
        capacidade, motivo = "verificar-escopo", "Faltam medicamentos para resolver o par do perfil."
    elif solicitou_catalogo_sqlite(consulta):
        capacidade, motivo = "consulta-catalogo-sqlite", "A consulta pede o catálogo estruturado."
    elif re.search(r"\bopenfda\b|\bconsultar_bula_openfda\b", consulta, re.I) and not re.search(
        r"\bfaiss\b|\bsqlite\b|\bbuscar_trechos_de_bulas\b", consulta, re.I,
    ):
        capacidade, motivo = "consulta-regulatoria-openfda", "A consulta pede dados regulatórios da openFDA."
    else:
        capacidade, motivo = "pesquisa-documental-de-bulas", "A consulta pede pesquisa documental."
    return DecisaoDeRoteamento(capacidade=capacidade, destino=CAPACIDADES[capacidade], motivo=motivo)
