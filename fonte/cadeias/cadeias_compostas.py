"""Cadeias compostas em sequencia e em paralelo (`RunnableParallel`) via LCEL."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel

from fonte.cadeias.analisador_de_saida import AnalisadorDeSaidaComRecuperacao
from fonte.cadeias.modelos_de_prompt import (
    criar_template_de_analise_estruturada,
    criar_template_de_triagem_textual,
)


def construir_cadeia_sequencial_de_triagem_e_analise(
    modelo_de_linguagem: BaseChatModel,
    registradores: list[BaseCallbackHandler] | None = None,
) -> Runnable[dict[str, Any], dict[str, Any]]:
    """Encadeia triagem textual e analise estruturada em JSON sequencialmente via LCEL."""
    template_de_triagem = criar_template_de_triagem_textual()
    analisador_resiliente = AnalisadorDeSaidaComRecuperacao(modelo_de_correcao=modelo_de_linguagem)
    template_de_analise = criar_template_de_analise_estruturada(
        instrucoes_de_formato=analisador_resiliente.obter_instrucoes_de_formato()
    )
    interpretador_textual = StrOutputParser()

    etapa_de_triagem = template_de_triagem | modelo_de_linguagem | interpretador_textual
    etapa_de_analise = (
        template_de_analise
        | modelo_de_linguagem
        | RunnableLambda(analisador_resiliente.analisar)
    )

    def preparar_entrada_de_analise(dados: dict[str, Any]) -> dict[str, Any]:
        triagem = etapa_de_triagem.invoke(
            {"consulta_do_usuario": dados["consulta_do_usuario"]},
            config={"callbacks": registradores} if registradores else None,
        )
        analise = etapa_de_analise.invoke(
            {
                "contexto_clinico": f"{dados.get('contexto_clinico', '')} | Triagem: {triagem}",
                "consulta_do_usuario": dados["consulta_do_usuario"],
            },
            config={"callbacks": registradores} if registradores else None,
        )
        return {"triagem": triagem, "analise": analise}

    return RunnableLambda(preparar_entrada_de_analise)


def construir_cadeia_paralela_de_resumo_e_alertas(
    modelo_de_linguagem: BaseChatModel,
    registradores: list[BaseCallbackHandler] | None = None,
) -> Runnable[dict[str, Any], dict[str, str]]:
    """Executa em paralelo (`RunnableParallel`) resumo clinico e extracao de alertas."""
    interpretador_textual = StrOutputParser()

    prompt_resumo = ChatPromptTemplate.from_messages(
        [
            ("system", "Resuma de forma objetiva os farmacos e o contexto da consulta."),
            ("human", "Consulta: {consulta_do_usuario}"),
        ]
    )
    prompt_alertas = ChatPromptTemplate.from_messages(
        [
            ("system", "Liste os principais alertas de seguranca ou ausencia de dados."),
            ("human", "Consulta: {consulta_do_usuario}"),
        ]
    )

    cadeia_paralela = RunnableParallel(
        resumo_clinico=prompt_resumo | modelo_de_linguagem | interpretador_textual,
        alertas_de_seguranca=prompt_alertas | modelo_de_linguagem | interpretador_textual,
    )
    if registradores:
        return cadeia_paralela.with_config({"callbacks": registradores})
    return cadeia_paralela
