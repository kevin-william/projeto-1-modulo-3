"""Valida a identidade documental das evidencias."""

import json
import re

from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, OrigemDaEvidencia
from fonte.ferramentas.ferramenta_api_externa import traduzir_medicamento_para_openfda
from fonte.ferramentas.ferramenta_busca_vetorial import _base_monocomponente, _normalizar_nome_exato


def _menciona_algum_nome(texto: str, nomes: set[str]) -> bool:
    normalizado = _normalizar_nome_exato(texto)
    return any(re.search(r"(?<!\w)" + re.escape(nome) + r"(?!\w)", normalizado) for nome in nomes)


def _corresponde_ao_pedido_openfda(evidencia: EvidenciaDocumental, termos: set[str]) -> bool:
    referencia = evidencia.referencia
    consulta = re.search(r"(?:^| \| )termo=([^|]+)", referencia)
    if consulta and _normalizar_nome_exato(consulta.group(1)) not in termos:
        return False
    identidade = re.findall(r"(?:^| \| )(?:generic_name|substance_name)=([^|]+)", referencia)
    if identidade:
        return any(_menciona_algum_nome(nome, termos) for nome in identidade)
    return _menciona_algum_nome(referencia + " " + evidencia.trecho_ou_dado, termos)


def _termos_para_interacao(nome: str) -> set[str]:
    base = _base_monocomponente(nome)
    return {nome, base} if base else {nome}


def evidencia_corresponde_a_bula(
    evidencia: EvidenciaDocumental, medicamento: str, termo_mencionado: str,
) -> bool:
    if evidencia.origem not in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL):
        return False
    marcador = re.search(r"(?:^| \| )medicamento=([^|]+)", evidencia.referencia)
    nome = _normalizar_nome_exato(marcador.group(1)) if marcador else ""
    return bool(
        _termos_para_interacao(nome) & _termos_para_interacao(medicamento)
        and _menciona_algum_nome(evidencia.trecho_ou_dado, _termos_para_interacao(termo_mencionado))
    )


def evidencia_corresponde_a_interacao(
    evidencia: EvidenciaDocumental, pares: list[tuple[str, str]]
) -> bool:
    origem = evidencia.origem
    if origem == OrigemDaEvidencia.CATALOGO_SQLITE:
        try:
            linha = json.loads(evidencia.trecho_ou_dado)
        except (ValueError, TypeError):
            return False
        if not isinstance(linha, dict):
            return False
        par_sql = {
            _normalizar_nome_exato(str(linha.get(campo, "")))
            for campo in ("medicamento_origem", "medicamento_destino")
        }
        return len(par_sql) == 2 and any(
            par_sql & _termos_para_interacao(a) and par_sql & _termos_para_interacao(b)
            and par_sql <= _termos_para_interacao(a) | _termos_para_interacao(b)
            for a, b in pares
        )

    if origem in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL):
        marcador = re.search(r"(?:^| \| )medicamento=([^|]+)", evidencia.referencia)
        nome = _normalizar_nome_exato(marcador.group(1)) if marcador else ""
        nomes_da_bula = _termos_para_interacao(nome)
        return any(
            (nomes_da_bula & _termos_para_interacao(a) and
             _menciona_algum_nome(evidencia.trecho_ou_dado, _termos_para_interacao(b)))
            or (nomes_da_bula & _termos_para_interacao(b) and
                _menciona_algum_nome(evidencia.trecho_ou_dado, _termos_para_interacao(a)))
            for a, b in pares
        )

    if origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA:
        for a, b in pares:
            termos_a = _termos_para_interacao(a) | {traduzir_medicamento_para_openfda(a)}
            termos_b = _termos_para_interacao(b) | {traduzir_medicamento_para_openfda(b)}
            for principal, outro in ((termos_a, termos_b), (termos_b, termos_a)):
                if (_corresponde_ao_pedido_openfda(evidencia, principal)
                        and _menciona_algum_nome(evidencia.trecho_ou_dado, outro)):
                    return True
        return False

    texto_fonte = f"{evidencia.identificador} {evidencia.referencia} {evidencia.trecho_ou_dado}"
    return any(
        _menciona_algum_nome(texto_fonte, _termos_para_interacao(a))
        and _menciona_algum_nome(texto_fonte, _termos_para_interacao(b))
        for a, b in pares
    )
