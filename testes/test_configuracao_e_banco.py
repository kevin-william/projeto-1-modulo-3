"""Testes unitarios e de integracao local para configuracao, contratos e SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.configuracao.contratos_de_dominio import (
    AnaliseDeInteracaoEstruturada,
    EstadoDaConsulta,
    EvidenciaDocumental,
    NivelDeGravidade,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from scripts.inicializar_banco_de_dados import (
    INTERACOES_DE_REFERENCIA,
    MEDICAMENTOS_DE_REFERENCIA,
    inicializar_banco_de_dados,
)


@pytest.mark.unitario
def test_carregar_configuracao_com_valores_padrao() -> None:
    configuracao = carregar_configuracao_do_sistema(ambiente={}, carregar_arquivo_env=False)

    assert configuracao.modo_de_execucao_do_modelo == "simulado"
    assert configuracao.modo_do_indice_vetorial == "amostra"
    assert configuracao.modo_da_api_externa == "simulado"
    assert configuracao.rastreamento_langsmith_ativo is False
    assert configuracao.chave_de_api_opencode_go is None


@pytest.mark.unitario
def test_carregar_configuracao_aceita_variaveis_e_aliases_langsmith() -> None:
    ambiente_customizado = {
        "MODO_DE_EXECUCAO_DO_MODELO": "opencode_go",
        "OPENCODE_GO_API_KEY": "chave-teste-opencode",
        "OPENCODE_GO_PROTOCOL": "openai",
        "MODO_DO_INDICE_VETORIAL": "integral",
        "CAMINHO_DO_INDICE_FAISS_INTEGRAL": "dados/indice_externo",
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": "chave-teste-langsmith",
        "LANGCHAIN_PROJECT": "projeto-avaliacao",
    }

    configuracao = carregar_configuracao_do_sistema(
        ambiente=ambiente_customizado,
        carregar_arquivo_env=False,
    )

    assert configuracao.modo_de_execucao_do_modelo == "opencode_go"
    assert configuracao.chave_de_api_opencode_go is not None
    assert configuracao.chave_de_api_opencode_go.get_secret_value() == "chave-teste-opencode"
    assert configuracao.protocolo_opencode_go == "openai"
    assert configuracao.modo_do_indice_vetorial == "integral"
    assert configuracao.caminho_do_indice_vetorial_integral == Path("dados/indice_externo")
    assert configuracao.rastreamento_langsmith_ativo is True
    assert configuracao.chave_de_api_langsmith is not None
    assert configuracao.chave_de_api_langsmith.get_secret_value() == "chave-teste-langsmith"
    assert configuracao.nome_do_projeto_langsmith == "projeto-avaliacao"


@pytest.mark.unitario
def test_contratos_de_dominio_validam_evidencia_e_analise_estruturada() -> None:
    evidencia = EvidenciaDocumental(
        identificador="ev-01",
        referencia="Bula profissional varfarina sodica",
        trecho_ou_dado="Uso concomitante com ibuprofeno aumenta risco de sangramento.",
        origem=OrigemDaEvidencia.CATALOGO_SQLITE,
    )
    resultado = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
        origem=OrigemDaEvidencia.CATALOGO_SQLITE,
        evidencias=[evidencia],
    )
    analise = AnaliseDeInteracaoEstruturada(
        medicamentos_analisados=["varfarina", "ibuprofeno"],
        nivel_de_gravidade=NivelDeGravidade.GRAVE,
        resumo_da_analise="Aumento do risco hemorragico.",
        recomendacao_informativa="Consultar prescritor antes de associar os farmacos.",
        fontes_citadas=[evidencia.referencia],
    )

    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert len(resultado.evidencias) == 1
    assert analise.nivel_de_gravidade == NivelDeGravidade.GRAVE


@pytest.mark.unitario
def test_contratos_rejeitam_gravidade_invalida_e_lista_vazia() -> None:
    with pytest.raises(ValidationError):
        AnaliseDeInteracaoEstruturada(
            medicamentos_analisados=["varfarina"],
            nivel_de_gravidade="critica_inexistente",
            resumo_da_analise="Resumo",
            recomendacao_informativa="Orientacao",
        )

    with pytest.raises(ValidationError):
        AnaliseDeInteracaoEstruturada(
            medicamentos_analisados=["   "],
            nivel_de_gravidade=NivelDeGravidade.MODERADA,
            resumo_da_analise="Resumo",
            recomendacao_informativa="Orientacao",
        )


@pytest.mark.integracao_local
def test_inicializar_banco_de_dados_cria_tabelas_e_preserva_idempotencia(
    tmp_path: Path,
) -> None:
    caminho_temporario = tmp_path / "banco_teste.sqlite3"

    caminho_retornado = inicializar_banco_de_dados(caminho_temporario)
    assert caminho_retornado == caminho_temporario
    assert caminho_temporario.is_file()

    inicializar_banco_de_dados(caminho_temporario)

    conexao = sqlite3.connect(caminho_temporario)
    try:
        tabelas = {
            linha[0]
            for linha in conexao.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        assert {
            "medicamentos",
            "interacoes_registradas",
            "perfis_de_pacientes",
            "medicamentos_do_paciente",
            "historico_de_conversas",
        }.issubset(tabelas)

        total_medicamentos = conexao.execute("SELECT COUNT(*) FROM medicamentos;").fetchone()[0]
        total_interacoes = conexao.execute(
            "SELECT COUNT(*) FROM interacoes_registradas;"
        ).fetchone()[0]
        proveniencia = conexao.execute(
            """
            SELECT origem_da_evidencia, referencia_da_fonte, trecho_de_sustentacao
            FROM interacoes_registradas
            WHERE chave_canonica_do_par = 'ibuprofeno::varfarina';
            """
        ).fetchone()
    finally:
        conexao.close()

    assert total_medicamentos == len(MEDICAMENTOS_DE_REFERENCIA)
    assert total_interacoes == len(INTERACOES_DE_REFERENCIA)
    assert proveniencia is not None
    assert proveniencia[0] == "catalogo_sqlite"
    assert "varfarina" in proveniencia[1].lower()
    assert "hemorragia" in proveniencia[2].lower()
