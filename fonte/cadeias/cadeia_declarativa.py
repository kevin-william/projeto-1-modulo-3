"""Composicao declarativa da cadeia MVP utilizando LCEL (operador pipe `|`)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from fonte.cadeias.analisador_de_saida import criar_analisador_de_analise_estruturada
from fonte.cadeias.modelos_de_prompt import criar_template_de_analise_estruturada
from fonte.configuracao.contratos_de_dominio import AnaliseDeInteracaoEstruturada


def construir_cadeia_declarativa_de_analise(
    modelo_de_linguagem: BaseChatModel,
) -> Runnable[dict[str, Any], AnaliseDeInteracaoEstruturada]:
    """Constroi a cadeia declarativa LCEL (`template | modelo | analisador`)."""
    analisador = criar_analisador_de_analise_estruturada()
    template = criar_template_de_analise_estruturada(
        instrucoes_de_formato=analisador.get_format_instructions()
    )
    # Valida a mensagem completa, inclusive quando a cadeia e consumida via stream.
    return template | modelo_de_linguagem | RunnableLambda(analisador.invoke)
