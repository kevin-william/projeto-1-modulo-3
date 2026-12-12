"""Ferramentas semanticas que dependem de interpretacao do modelo de linguagem."""

from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, ValidationError

from fonte.cadeias.analisador_de_saida import extrair_bloco_json_de_texto
from fonte.configuracao.contratos_de_dominio import (
    EntidadesExtraidasDaConsulta,
    IntencaoDaConsulta,
    NivelDeGravidade,
)
from fonte.ferramentas.ferramentas_fixas import normalizar_texto_de_medicamento

MEDICAMENTOS_REFERENCIA_SEMANTICA: tuple[str, ...] = (
    "varfarina",
    "ibuprofeno",
    "acido acetilsalicilico",
    "omeprazol",
    "clopidogrel",
    "dipirona",
    "paracetamol",
    "etoricoxibe",
    "desloratadina",
    "losartana",
)


class ClassificacaoDeGravidadeClinica(BaseModel):
    """Saida estruturada da ferramenta semantica de classificacao de relato."""

    nivel_de_gravidade: NivelDeGravidade
    justificativa_curta: str = Field(..., min_length=1)


def extrair_entidades_de_forma_resiliente(
    modelo_de_linguagem: BaseChatModel,
    relato_clinico: str,
) -> EntidadesExtraidasDaConsulta:
    """Usa o modelo injetado para extrair entidades, garantindo contrato valido."""
    mensagens = [
        SystemMessage(
            content=(
                "Extraia em JSON valido os campos: intencao, medicamentos, sintomas, "
                "alergias, perfil_mencionado e subperguntas_decompostas."
            )
        ),
        HumanMessage(content=f"Relato clinico: {relato_clinico}"),
    ]
    resposta = modelo_de_linguagem.invoke(mensagens)
    texto_bruto = resposta.content if isinstance(resposta.content, str) else str(resposta.content)
    trecho_json = extrair_bloco_json_de_texto(texto_bruto)
    try:
        dados = json.loads(trecho_json)
        return EntidadesExtraidasDaConsulta.model_validate(dados)
    except (json.JSONDecodeError, ValidationError, TypeError):
        texto_normalizado = normalizar_texto_de_medicamento(relato_clinico)
        medicamentos = [
            nome for nome in MEDICAMENTOS_REFERENCIA_SEMANTICA if nome in texto_normalizado
        ]
        intencao = (
            IntencaoDaConsulta.INTERACAO_MEDICAMENTOSA
            if len(medicamentos) >= 2 or "interag" in texto_normalizado
            else IntencaoDaConsulta.CONSULTA_GERAL
        )
        return EntidadesExtraidasDaConsulta(
            intencao=intencao,
            medicamentos=medicamentos,
            subperguntas_decompostas=[relato_clinico.strip()] if relato_clinico.strip() else [],
        )


def classificar_relato_de_forma_resiliente(
    modelo_de_linguagem: BaseChatModel,
    relato_clinico: str,
) -> ClassificacaoDeGravidadeClinica:
    """Classifica a gravidade clinica de um relato usando o modelo injetado."""
    mensagens = [
        SystemMessage(
            content=(
                "Classifique o relato em JSON com nivel_de_gravidade "
                "(grave, moderada, leve, indeterminada) e justificativa_curta."
            )
        ),
        HumanMessage(content=f"Relato clinico: {relato_clinico}"),
    ]
    resposta = modelo_de_linguagem.invoke(mensagens)
    texto_bruto = resposta.content if isinstance(resposta.content, str) else str(resposta.content)
    trecho_json = extrair_bloco_json_de_texto(texto_bruto)
    try:
        dados = json.loads(trecho_json)
        if "nivel_de_gravidade" in dados and "justificativa_curta" in dados:
            return ClassificacaoDeGravidadeClinica.model_validate(dados)
        if "nivel_de_gravidade" in dados and "resumo_da_analise" in dados:
            return ClassificacaoDeGravidadeClinica(
                nivel_de_gravidade=NivelDeGravidade(dados["nivel_de_gravidade"]),
                justificativa_curta=str(dados["resumo_da_analise"]),
            )
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        pass

    texto_normalizado = normalizar_texto_de_medicamento(relato_clinico)
    if any(termo in texto_normalizado for termo in ("hemorragia", "sangramento", "grave")):
        return ClassificacaoDeGravidadeClinica(
            nivel_de_gravidade=NivelDeGravidade.GRAVE,
            justificativa_curta="Relato menciona sinal de risco clinico relevante (sangramento/grave).",
        )
    return ClassificacaoDeGravidadeClinica(
        nivel_de_gravidade=NivelDeGravidade.INDETERMINADA,
        justificativa_curta="Relato nao apresenta sinais suficientes para classificar gravidade.",
    )


def construir_ferramentas_semanticas(
    modelo_de_linguagem: BaseChatModel,
) -> list[BaseTool]:
    """Constroi ferramentas semanticas `@tool` ligadas ao modelo recebido por parametro."""

    @tool
    def extrair_entidades_clinicas_do_relato(relato_clinico: str) -> str:
        """[Semantica] Extrai intencao, medicamentos, sintomas e alergias de um relato em texto."""
        entidades = extrair_entidades_de_forma_resiliente(modelo_de_linguagem, relato_clinico)
        return entidades.model_dump_json()

    @tool
    def classificar_gravidade_do_relato_clinico(relato_clinico: str) -> str:
        """[Semantica] Classifica a gravidade clinica preliminar de um relato em linguagem natural."""
        classificacao = classificar_relato_de_forma_resiliente(modelo_de_linguagem, relato_clinico)
        return classificacao.model_dump_json()

    return [
        extrair_entidades_clinicas_do_relato,
        classificar_gravidade_do_relato_clinico,
    ]
