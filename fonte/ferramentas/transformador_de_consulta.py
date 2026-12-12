"""Transformacao de consulta (reescrita clinica e Multi-Query) para corrigir falhas de RAG."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import BuscadorVetorialDeBulas
from fonte.ferramentas.ferramentas_fixas import normalizar_texto_de_medicamento

EXPANSOES_CLINICAS_PARA_TERMOS_LEIGOS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "afinar o sangue",
        ("anticoagulante", "varfarina", "hemorragia", "sangramento"),
    ),
    (
        "dor no joelho",
        ("anti-inflamatorio", "ibuprofeno", "etoricoxibe", "analgesico"),
    ),
    (
        "dor de estomago",
        ("omeprazol", "inibidor da bomba de protons", "gastrite"),
    ),
    (
        "pressao alta",
        ("hipertensao", "losartana", "anti-hipertensivo"),
    ),
    (
        "alergia",
        ("anti-histaminico", "desloratadina", "hipersensibilidade"),
    ),
)


class ResultadoDeTransformacaoDeConsulta(BaseModel):
    """Registra a consulta original e as hipoteses de busca geradas por reescrita."""

    consulta_original: str
    hipoteses_de_busca: list[str] = Field(default_factory=list)
    consultas_multi_query: list[str] = Field(default_factory=list)


def transformar_consulta_clinica(consulta_original: str) -> ResultadoDeTransformacaoDeConsulta:
    """Preserva a consulta original e gera hipoteses tecnicas para Multi-Query."""
    consulta_limpa = consulta_original.strip()
    consulta_normalizada = normalizar_texto_de_medicamento(consulta_limpa)

    hipoteses: list[str] = []
    for expressao_leiga, termos_tecnicos in EXPANSOES_CLINICAS_PARA_TERMOS_LEIGOS:
        if expressao_leiga in consulta_normalizada:
            for termo in termos_tecnicos:
                if termo not in hipoteses:
                    hipoteses.append(termo)

    consultas_multi_query: list[str] = [consulta_limpa] if consulta_limpa else []
    if hipoteses:
        consulta_reescrita = f"{consulta_limpa} {' '.join(hipoteses)}".strip()
        consultas_multi_query.append(consulta_reescrita)
        if len(hipoteses) >= 2:
            consultas_multi_query.append(
                f"interacao medicamentosa {' '.join(hipoteses[:4])}"
            )

    return ResultadoDeTransformacaoDeConsulta(
        consulta_original=consulta_limpa,
        hipoteses_de_busca=hipoteses,
        consultas_multi_query=consultas_multi_query,
    )


def buscar_com_transformacao_de_consulta(
    buscador: BuscadorVetorialDeBulas,
    consulta_original: str,
    quantidade_de_resultados: int = 4,
) -> tuple[ResultadoDeConsultaDeFonte, ResultadoDeTransformacaoDeConsulta]:
    """Executa Multi-Query sobre `buscador`, preservando a consulta original e deduplicando."""
    transformacao = transformar_consulta_clinica(consulta_original)
    evidencias_por_id: dict[str, EvidenciaDocumental] = {}
    origem_observada = OrigemDaEvidencia.AMOSTRA_PORTATIL

    for consulta in transformacao.consultas_multi_query:
        resultado = buscador.buscar_trechos(consulta, quantidade_de_resultados)
        origem_observada = resultado.origem
        for evidencia in resultado.evidencias:
            if evidencia.identificador not in evidencias_por_id:
                evidencias_por_id[evidencia.identificador] = evidencia

    evidencias_finais = list(evidencias_por_id.values())[:quantidade_de_resultados]
    if not evidencias_finais:
        return (
            ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=origem_observada,
                evidencias=[],
                mensagem_de_diagnostico="Nenhuma evidencia recuperada mesmo apos transformacao.",
            ),
            transformacao,
        )

    return (
        ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=origem_observada,
            evidencias=evidencias_finais,
        ),
        transformacao,
    )
