"""Roteamento dinamico de consultas via LCEL (equivalente moderno a `RouterChain`).

Em versoes legadas do LangChain, o roteamento entre especialistas dependia de
`RouterChain` / `MultiPromptChain`. Na arquitetura LCEL moderna, o roteamento e
composto de forma declarativa com `RunnableLambda` e classificacao por intencao,
mantendo rastreabilidade de cada rota no LangSmith.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

RotaDeConsulta = Literal[
    "interacao_medicamentosa",
    "posologia_e_bula",
    "advertencias_em_bula",
    "consulta_geral",
]

PALAVRAS_CHAVE_POR_ROTA: tuple[tuple[RotaDeConsulta, tuple[str, ...]], ...] = (
    (
        "interacao_medicamentosa",
        ("interacao", "interage", "junto", "associar", "combinar", "concomitante"),
    ),
    (
        "posologia_e_bula",
        ("posologia", "dose", "dosagem", "tomar", "quantas vezes", "como usar"),
    ),
    (
        "advertencias_em_bula",
        ("advertencia", "contraindicacao", "efeito colateral", "reacao adversa", "openfda"),
    ),
)

INSTRUCOES_POR_ROTA: dict[RotaDeConsulta, str] = {
    "interacao_medicamentosa": (
        "Especialista em interacoes medicamentosas: foque em pares de farmacos e riscos clinicos."
    ),
    "posologia_e_bula": (
        "Especialista em posologia de bula: foque em via de administracao, dose e orientacao."
    ),
    "advertencias_em_bula": (
        "Especialista em advertencias: foque em contraindicacoes, precaucoes e alertas regulatorios."
    ),
    "consulta_geral": (
        "Assistente geral de bulas: responda de forma informativa e aponte limitacoes."
    ),
}


def normalizar_consulta_para_roteamento(texto: str) -> str:
    """Normaliza acentos e caixa para classificacao deterministica de rotas."""
    tabela = str.maketrans("áàâãäéèêëíìîïóòôõöúùûüç", "aaaaaeeeeiiiiooooouuuuc")
    return texto.lower().translate(tabela)


def classificar_rota_da_consulta(consulta_do_usuario: str) -> RotaDeConsulta:
    """Seleciona dinamicamente a rota especializada conforme a intencao da consulta."""
    consulta_normalizada = normalizar_consulta_para_roteamento(consulta_do_usuario)
    for rota, palavras_chave in PALAVRAS_CHAVE_POR_ROTA:
        if any(palavra in consulta_normalizada for palavra in palavras_chave):
            return rota
    return "consulta_geral"


def construir_roteador_de_consultas(
    modelo_de_linguagem: BaseChatModel,
    registradores: list[BaseCallbackHandler] | None = None,
) -> Runnable[dict[str, Any], dict[str, str]]:
    """Constroi roteador dinamico LCEL equivalente ao antigo `RouterChain`."""
    interpretador_textual = StrOutputParser()
    cadeias_especialistas: dict[RotaDeConsulta, Runnable[dict[str, Any], str]] = {}

    for rota, instrucao in INSTRUCOES_POR_ROTA.items():
        template = ChatPromptTemplate.from_messages(
            [
                ("system", instrucao),
                ("human", "Consulta do usuario: {consulta_do_usuario}"),
            ]
        )
        cadeia = template | modelo_de_linguagem | interpretador_textual
        cadeias_especialistas[rota] = (
            cadeia.with_config({"callbacks": registradores}) if registradores else cadeia
        )

    def executar_roteamento(entrada: dict[str, Any]) -> dict[str, str]:
        consulta = str(entrada.get("consulta_do_usuario", ""))
        rota_selecionada = classificar_rota_da_consulta(consulta)
        resposta = cadeias_especialistas[rota_selecionada].invoke(
            {"consulta_do_usuario": consulta}
        )
        return {
            "rota_selecionada": rota_selecionada,
            "resposta": resposta,
        }

    return RunnableLambda(executar_roteamento)
