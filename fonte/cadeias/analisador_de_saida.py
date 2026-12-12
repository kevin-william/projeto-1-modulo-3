"""Analisadores de saida estruturada em JSON baseados em Pydantic."""

from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser

from fonte.configuracao.contratos_de_dominio import AnaliseDeInteracaoEstruturada


def criar_analisador_de_analise_estruturada() -> PydanticOutputParser[AnaliseDeInteracaoEstruturada]:
    """Cria o `PydanticOutputParser` vinculado ao contrato `AnaliseDeInteracaoEstruturada`."""
    return PydanticOutputParser(pydantic_object=AnaliseDeInteracaoEstruturada)


def analisar_texto_para_interacao_estruturada(
    texto_bruto: str,
) -> AnaliseDeInteracaoEstruturada:
    """Converte texto JSON em `AnaliseDeInteracaoEstruturada`, propagando falha de formato."""
    analisador = criar_analisador_de_analise_estruturada()
    return analisador.parse(texto_bruto)
