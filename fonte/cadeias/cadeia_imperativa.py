"""Composicao imperativa da cadeia MVP utilizando o decorador `@chain`."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, chain

from fonte.cadeias.analisador_de_saida import criar_analisador_de_analise_estruturada
from fonte.cadeias.modelos_de_prompt import criar_template_de_analise_estruturada
from fonte.configuracao.contratos_de_dominio import AnaliseDeInteracaoEstruturada


def construir_cadeia_imperativa_de_analise(
    modelo_de_linguagem: BaseChatModel,
) -> Runnable[dict[str, Any], AnaliseDeInteracaoEstruturada]:
    """Constroi uma cadeia imperativa `@chain` recebendo o modelo explicitamente."""
    analisador = criar_analisador_de_analise_estruturada()
    template = criar_template_de_analise_estruturada(
        instrucoes_de_formato=analisador.get_format_instructions()
    )

    @chain
    def cadeia_imperativa_de_analise(entrada: dict[str, Any]) -> AnaliseDeInteracaoEstruturada:
        mensagens_formatadas = template.invoke(entrada)
        resposta_do_modelo = modelo_de_linguagem.invoke(mensagens_formatadas)
        return analisador.invoke(resposta_do_modelo)

    return cadeia_imperativa_de_analise
