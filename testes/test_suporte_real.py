"""Testes dos builders offline de ``testes.suporte_real``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from fonte.configuracao.contratos_de_dominio import (
    ClassificacaoFactual,
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
)
from fonte.ferramentas.ferramenta_busca_vetorial import (
    BuscadorVetorialFaiss,
    ErroDeManifestoDeIndiceFaiss,
)
from testes.suporte_real import (
    CHAVE_DE_TESTE_OPENCODE,
    criar_adaptador_opencode_go_controlado,
    criar_buscador_pgvector_controlado,
    criar_cliente_openfda_controlado,
    criar_indice_faiss_integral_sem_manifesto_temporario,
    criar_indice_faiss_integral_temporario,
    criar_manipulador_sequencial,
    criar_verificador_nli_controlado,
    resposta_anthropic_texto,
    resposta_anthropic_tool_use,
    resposta_openai_texto,
    resposta_openai_tool_calls,
    resposta_openfda_bula,
)


@tool
def consultar_bula_suporte(nome_do_medicamento: str) -> str:
    """Ferramenta sintetica para testar ida e volta nos adaptadores."""
    return f"bula de {nome_do_medicamento}"


@pytest.mark.unitario
@pytest.mark.parametrize("protocolo", ["anthropic", "openai"])
def test_adaptador_controlado_exercita_vinculo_de_ferramenta_e_inspecao(protocolo: str) -> None:
    respostas = (
        [
            resposta_anthropic_tool_use("consultar_bula_suporte", {"nome_do_medicamento": "varfarina"}),
            resposta_anthropic_texto("Resposta final verificada."),
        ]
        if protocolo == "anthropic"
        else [
            resposta_openai_tool_calls("consultar_bula_suporte", {"nome_do_medicamento": "varfarina"}),
            resposta_openai_texto("Resposta final verificada."),
        ]
    )
    manipulador = criar_manipulador_sequencial(respostas, rotulo=protocolo)

    with criar_adaptador_opencode_go_controlado(protocolo, manipulador) as ctx:
        modelo = ctx.adaptador.bind_tools([consultar_bula_suporte])
        mensagens = [SystemMessage(content="Seja objetivo."), HumanMessage(content="Varfarina?")]

        primeira = modelo.invoke(mensagens)
        assert primeira.tool_calls[0]["name"] == "consultar_bula_suporte"
        assert primeira.tool_calls[0]["args"] == {"nome_do_medicamento": "varfarina"}

        retorno = ToolMessage(
            content="bula de varfarina",
            tool_call_id=primeira.tool_calls[0]["id"],
            name="consultar_bula_suporte",
        )
        final = modelo.invoke([*mensagens, primeira, retorno])

        assert final.content == "Resposta final verificada."
        assert len(ctx.requisicoes) == 2
        corpo_primeira = json.loads(ctx.requisicoes[0].content)
        assert corpo_primeira["tools"]
        if protocolo == "anthropic":
            assert ctx.requisicoes[0].headers["x-api-key"] == CHAVE_DE_TESTE_OPENCODE
        else:
            assert ctx.requisicoes[0].headers["authorization"] == f"Bearer {CHAVE_DE_TESTE_OPENCODE}"

        with pytest.raises(AssertionError, match="chamada HTTP extra"):
            modelo.invoke(mensagens)


@pytest.mark.unitario
def test_cliente_openfda_controlado_retorna_dados_e_falha_503() -> None:
    manipulador = criar_manipulador_sequencial(
        [
            resposta_openfda_bula(boxed_warning=["Risk of bleeding."]),
            httpx.Response(503, json={"error": {"code": "SERVER_ERROR"}}),
        ],
        rotulo="openfda",
    )
    with criar_cliente_openfda_controlado(manipulador) as ctx:
        ok = ctx.cliente.consultar_bula("varfarina")
        falha = ctx.cliente.consultar_bula("varfarina")
        assert len(ctx.requisicoes) == 2

    assert ok.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert ok.origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA
    assert falha.estado == EstadoDaConsulta.INDISPONIVEL


@pytest.mark.unitario
def test_buscador_pgvector_controlado_executa_catalogo_e_busca() -> None:
    def rpc(nome: str, corpo: dict, _req: httpx.Request) -> httpx.Response:
        if nome == "catalogo_do_acervo_de_bulas":
            return httpx.Response(200, json=["varfarina"])
        if nome == "buscar_trechos_de_bulas":
            assert corpo["p_acervo"] == "integral-teste"
            return httpx.Response(
                200,
                json=[
                    {
                        "span_id": "pg-001",
                        "medicamento_normalizado": "varfarina",
                        "nome_arquivo": "varfarina.pdf",
                        "id_bula": "bula-pg-1",
                        "texto": "Varfarina apresenta risco de sangramento.",
                        "pontuacao": 0.91,
                    }
                ],
            )
        raise AssertionError(f"RPC inesperada: {nome}")

    with criar_buscador_pgvector_controlado(rpc) as ctx:
        resultado = ctx.buscador.buscar_trechos("varfarina", 2)
        assert len(ctx.requisicoes) == 2

    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.evidencias[0].identificador == "pg-001"
    assert "id_bula=bula-pg-1" in resultado.evidencias[0].referencia


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("rotulo", "classe_esperada", "aprovado_esperado"),
    [
        ("entailment", ClassificacaoFactual.SUSTENTACAO, True),
        ("contradiction", ClassificacaoFactual.CONTRADICAO, False),
        ("neutral", ClassificacaoFactual.NEUTRALIDADE, False),
    ],
)
def test_verificador_nli_controlado_classifica_tres_classes(
    rotulo: str, classe_esperada: ClassificacaoFactual, aprovado_esperado: bool
) -> None:
    evidencia = EvidenciaDocumental(
        identificador="ev-1",
        referencia="FAISS (acervo integral) | varfarina.pdf",
        trecho_ou_dado="Varfarina aumenta o risco de sangramento com ibuprofeno.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    verificador = criar_verificador_nli_controlado(rotulo)  # type: ignore[arg-type]

    resultado = verificador.verificar("Varfarina aumenta risco de sangramento.", [evidencia])

    assert resultado.classificacao_geral == classe_esperada
    assert resultado.aprovado is aprovado_esperado


@pytest.mark.unitario
def test_verificador_nli_controlado_expoe_falha_de_carga_como_indisponivel() -> None:
    evidencia = EvidenciaDocumental(
        identificador="ev-1",
        referencia="FAISS (acervo integral) | varfarina.pdf",
        trecho_ou_dado="Varfarina aumenta o risco de sangramento.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    verificador = criar_verificador_nli_controlado(
        falhar_ao_carregar=OSError("snapshot ausente")
    )

    resultado = verificador.verificar("Varfarina aumenta risco de sangramento.", [evidencia])

    assert resultado.aprovado is False
    assert resultado.classificacao_geral == ClassificacaoFactual.INDISPONIVEL


@pytest.mark.integracao_local
def test_indice_faiss_integral_temporario_com_e_sem_manifesto(tmp_path: Path) -> None:
    pasta_valida = tmp_path / "integral_ok"
    criar_indice_faiss_integral_temporario(pasta_valida)

    buscador = BuscadorVetorialFaiss(
        pasta_valida, modo_do_indice="integral", exigir_manifesto=True
    )
    assert buscador.manifesto_validado is not None
    resultado = buscador.buscar_trechos("varfarina", 2)
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.ACERVO_INTEGRAL
    assert "id_bula=bula-001" in resultado.evidencias[0].referencia

    pasta_sem_manifesto = tmp_path / "integral_sem_manifesto"
    criar_indice_faiss_integral_sem_manifesto_temporario(pasta_sem_manifesto)
    with pytest.raises(ErroDeManifestoDeIndiceFaiss):
        BuscadorVetorialFaiss(
            pasta_sem_manifesto, modo_do_indice="integral", exigir_manifesto=True
        )


@pytest.mark.integracao_local
def test_pytest_reconhece_marcador_pgvector_e_exclui_integracao_real_por_padrao() -> None:
    raiz = Path(__file__).resolve().parent.parent
    processo = subprocess.run(
        [sys.executable, "-m", "pytest", "--markers"],
        cwd=raiz,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "@pytest.mark.pgvector:" in processo.stdout
