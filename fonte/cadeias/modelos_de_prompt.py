"""Templates reutilizaveis de prompt para o dominio de bulas e interacoes medicamentosas."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

MENSAGEM_DE_SISTEMA_ANALISE_BASICA = (
    "Voce e um assistente informativo especializado em bulas medicas e interacoes "
    "medicamentosas. Analise apenas os medicamentos informados pelo usuario, cite "
    "limitacoes quando faltar evidencia documental e nunca substitua orientacao medica.\n"
    "Responda exclusivamente em JSON valido seguindo as instrucoes abaixo:\n"
    "{instrucoes_de_formato}"
)


def criar_template_de_triagem_textual() -> PromptTemplate:
    """Constroi um `PromptTemplate` simples para triagem textual de uma consulta."""
    return PromptTemplate(
        input_variables=["consulta_do_usuario"],
        template=(
            "Classifique brevemente a consulta a seguir sobre medicamentos ou bulas "
            "identificando o tema principal e os farmacos citados.\n"
            "Consulta: {consulta_do_usuario}"
        ),
    )


def criar_template_de_analise_estruturada(
    instrucoes_de_formato: str = "",
) -> ChatPromptTemplate:
    """Constroi um `ChatPromptTemplate` para analise estruturada em JSON."""
    template = ChatPromptTemplate.from_messages(
        [
            ("system", MENSAGEM_DE_SISTEMA_ANALISE_BASICA),
            (
                "human",
                "Analise os medicamentos e a duvida apresentada pelo usuario.\n"
                "Contexto clinico informado: {contexto_clinico}\n"
                "Consulta do usuario: {consulta_do_usuario}",
            ),
        ]
    )
    if instrucoes_de_formato:
        return template.partial(instrucoes_de_formato=instrucoes_de_formato)
    return template
