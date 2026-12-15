"""Transformacao de consulta (reescrita clinica e Multi-Query) para corrigir falhas de RAG."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import BuscadorVetorialDeBulas
from fonte.ferramentas.ferramentas_fixas import normalizar_texto_de_medicamento

CONSTANTE_DE_FUSAO_POR_POSICAO = 60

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
                f"{consulta_limpa} interacao medicamentosa {' '.join(hipoteses[:4])}"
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
    """Combina os rankings por posicao reciproca, preservando a consulta original."""
    transformacao = transformar_consulta_clinica(consulta_original)
    if len(transformacao.consultas_multi_query) <= 1 or quantidade_de_resultados <= 0:
        resultado = buscador.buscar_trechos(consulta_original, quantidade_de_resultados)
        return resultado, transformacao

    evidencias_por_id: dict[str, EvidenciaDocumental] = {}
    pontuacoes_por_id: dict[str, float] = {}
    resultados: list[ResultadoDeConsultaDeFonte] = []

    for consulta in transformacao.consultas_multi_query:
        busca_com_escopo = getattr(buscador, "buscar_trechos_com_escopo", None)
        resultado = (
            busca_com_escopo(consulta, consulta_original, quantidade_de_resultados)
            if callable(busca_com_escopo)
            else buscador.buscar_trechos(consulta, quantidade_de_resultados)
        )
        resultados.append(resultado)
        identificadores_da_variante: set[str] = set()
        for posicao, evidencia in enumerate(resultado.evidencias, start=1):
            identificador = evidencia.identificador
            if identificador in identificadores_da_variante:
                continue
            identificadores_da_variante.add(identificador)
            evidencias_por_id.setdefault(identificador, evidencia)
            pontuacoes_por_id[identificador] = (
                pontuacoes_por_id.get(identificador, 0.0)
                + 1 / (CONSTANTE_DE_FUSAO_POR_POSICAO + posicao)
            )

    if not evidencias_por_id:
        for resultado in resultados:
            if resultado.estado == EstadoDaConsulta.INDISPONIVEL:
                return resultado, transformacao
        return resultados[0], transformacao

    identificadores_ordenados = sorted(
        pontuacoes_por_id, key=pontuacoes_por_id.__getitem__, reverse=True
    )
    return (
        ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=resultados[0].origem,
            evidencias=[
                evidencias_por_id[identificador]
                for identificador in identificadores_ordenados[:quantidade_de_resultados]
            ],
        ),
        transformacao,
    )
