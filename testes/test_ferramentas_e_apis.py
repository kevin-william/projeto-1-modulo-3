"""Testes das ferramentas fixas, semanticas, openFDA Drug Label e servico interno."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from fonte.adaptadores import AdaptadorModeloSimulado
from fonte.configuracao import (
    EntidadesExtraidasDaConsulta,
    EstadoDaConsulta,
    NivelDeGravidade,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import (
    ClienteApiExternaDeBulas,
    ClienteProtocoloInterno,
)
from fonte.ferramentas import (
    ClassificacaoDeGravidadeClinica,
    ClienteHttpProtocoloInterno,
    ClienteOpenFdaDrugLabel,
    ServidorDeProtocoloClinicoInterno,
    construir_ferramenta_openfda,
    construir_ferramenta_protocolo_interno,
    construir_ferramentas_semanticas,
    gerar_chave_canonica_do_par,
    gerar_pares_canonicos_de_medicamentos,
    normalizar_nome_de_medicamento,
    verificar_contraindicacao_basica,
)
from testes.dubles.dubles_de_dominio import (
    DubleDeClienteApiExternaDeBulas,
    DubleDeClienteProtocoloInterno,
)


@pytest.mark.unitario
def test_ferramentas_fixas_normalizam_geram_pares_e_verificam_contraindicacao() -> None:
    assert normalizar_nome_de_medicamento.invoke({"nome_do_medicamento": "Ácido Acetilsalicílico"}) == (
        "acido acetilsalicilico"
    )
    assert gerar_chave_canonica_do_par("Varfarina", "Ibuprofeno") == (
        gerar_chave_canonica_do_par("ibuprofeno", "varfarina")
    )
    assert gerar_pares_canonicos_de_medicamentos.invoke({"medicamentos": ["varfarina"]}) == []

    pares = gerar_pares_canonicos_de_medicamentos.invoke(
        {"medicamentos": ["Ibuprofeno", "Varfarina", "ibuprofeno"]}
    )
    assert pares == ["ibuprofeno::varfarina"]

    encontrado = ResultadoDeConsultaDeFonte.model_validate_json(
        verificar_contraindicacao_basica.invoke(
            {"medicamento_origem": "ibuprofeno", "medicamento_destino": "varfarina"}
        )
    )
    assert encontrado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert encontrado.origem == OrigemDaEvidencia.REGRA_INTERNA

    ausente = ResultadoDeConsultaDeFonte.model_validate_json(
        verificar_contraindicacao_basica.invoke(
            {"medicamento_origem": "desloratadina", "medicamento_destino": "dipirona"}
        )
    )
    assert ausente.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS


@pytest.mark.unitario
def test_ferramentas_semanticas_funcionam_com_modelo_simulado() -> None:
    modelo = AdaptadorModeloSimulado()
    ferramentas = construir_ferramentas_semanticas(modelo)
    mapa = {ferramenta.name: ferramenta for ferramenta in ferramentas}

    entidades_json = mapa["extrair_entidades_clinicas_do_relato"].invoke(
        {"relato_clinico": "Paciente usa varfarina e ibuprofeno e sente dor."}
    )
    entidades = EntidadesExtraidasDaConsulta.model_validate_json(entidades_json)
    assert "varfarina" in entidades.medicamentos
    assert "ibuprofeno" in entidades.medicamentos

    classificacao_json = mapa["classificar_gravidade_do_relato_clinico"].invoke(
        {"relato_clinico": "Uso conjunto de varfarina e ibuprofeno com risco de hemorragia."}
    )
    classificacao = ClassificacaoDeGravidadeClinica.model_validate_json(classificacao_json)
    assert classificacao.nivel_de_gravidade == NivelDeGravidade.GRAVE


@pytest.mark.unitario
def test_cliente_openfda_preserva_fonte_via_mock_transport() -> None:
    payload_valido = {
        "results": [
            {
                "id": "bula-fda-001",
                "effective_time": "20260201",
                "boxed_warning": ["WARNING: Risk of serious bleeding with NSAIDs."],
            }
        ]
    }
    cliente_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda requisicao: httpx.Response(200, json=payload_valido)
        )
    )
    cliente = ClienteOpenFdaDrugLabel(modo_de_execucao="real", cliente_http=cliente_http)
    assert isinstance(cliente, ClienteApiExternaDeBulas)

    resultado = cliente.consultar_bula("varfarina")
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA
    assert "bula-fda-001" in resultado.evidencias[0].referencia
    assert "20260201" in resultado.evidencias[0].referencia
    assert "boxed_warning" in resultado.evidencias[0].referencia


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("resposta_ou_erro", "estado_esperado"),
    [
        (httpx.Response(404, json={"error": {"code": "NOT_FOUND"}}), EstadoDaConsulta.AUSENCIA_DE_DADOS),
        (httpx.Response(429, json={"error": {"code": "RATE_LIMIT"}}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(503, json={"error": {"code": "SERVER_ERROR"}}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(200, content=b"nao-e-json"), EstadoDaConsulta.INDISPONIVEL),
        (httpx.ReadTimeout("tempo esgotado"), EstadoDaConsulta.INDISPONIVEL),
    ],
)
def test_cliente_openfda_distingue_ausencia_e_indisponibilidade(
    resposta_ou_erro: object, estado_esperado: EstadoDaConsulta
) -> None:
    def manipulador(requisicao: httpx.Request) -> httpx.Response:
        if isinstance(resposta_ou_erro, Exception):
            raise resposta_ou_erro
        return resposta_ou_erro

    cliente_http = httpx.Client(transport=httpx.MockTransport(manipulador))
    cliente = ClienteOpenFdaDrugLabel(modo_de_execucao="real", cliente_http=cliente_http)

    resultado = cliente.consultar_bula("varfarina")
    assert resultado.estado == estado_esperado
    assert resultado.mensagem_de_diagnostico


@pytest.mark.unitario
def test_ferramentas_de_apis_aceitam_dubles_tipados_por_parametro() -> None:
    duble_openfda = DubleDeClienteApiExternaDeBulas()
    duble_interno = DubleDeClienteProtocoloInterno()

    ferramenta_openfda = construir_ferramenta_openfda(duble_openfda)
    ferramenta_interna = construir_ferramenta_protocolo_interno(duble_interno)

    saida_openfda = ResultadoDeConsultaDeFonte.model_validate_json(
        ferramenta_openfda.invoke({"nome_do_medicamento": "varfarina"})
    )
    saida_interna = ResultadoDeConsultaDeFonte.model_validate_json(
        ferramenta_interna.invoke(
            {"medicamento_origem": "varfarina", "medicamento_destino": "ibuprofeno"}
        )
    )

    assert duble_openfda.medicamentos_consultados == ["varfarina"]
    assert saida_openfda.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert saida_interna.estado == EstadoDaConsulta.DADOS_ENCONTRADOS


@pytest.mark.integracao_local
def test_servidor_protocolo_interno_responde_em_loopback_e_encerra_limpo() -> None:
    servidor = ServidorDeProtocoloClinicoInterno(porta=0)
    endereco = servidor.iniciar()
    try:
        assert servidor.em_execucao is True
        cliente = ClienteHttpProtocoloInterno(endereco_base=endereco)
        assert isinstance(cliente, ClienteProtocoloInterno)

        encontrado = cliente.consultar_severidade("Ibuprofeno", "Varfarina")
        assert encontrado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
        assert encontrado.origem == OrigemDaEvidencia.REGRA_INTERNA
        assert "grave" in encontrado.evidencias[0].trecho_ou_dado.lower()

        ausente = cliente.consultar_severidade("desloratadina", "paracetamol")
        assert ausente.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    finally:
        servidor.encerrar()

    assert servidor.em_execucao is False


@pytest.mark.integracao_real
@pytest.mark.openfda
def test_consulta_real_ao_endpoint_openfda_drug_label() -> None:
    cliente = ClienteOpenFdaDrugLabel(modo_de_execucao="real")
    resultado = cliente.consultar_bula("varfarina")

    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA
    assert resultado.evidencias
    assert "openFDA Drug Label" in resultado.evidencias[0].referencia


@pytest.mark.integracao_local
def test_pytest_exclui_openfda_real_por_padrao_e_seleciona_por_marcador() -> None:
    raiz = Path(__file__).resolve().parent.parent
    coleta_padrao = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "testes/test_ferramentas_e_apis.py"],
        cwd=raiz,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    coleta_marcador = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "testes/test_ferramentas_e_apis.py",
            "-m",
            "openfda",
        ],
        cwd=raiz,
        capture_output=True,
        text=True,
        check=False,
    ).stdout

    assert "test_consulta_real_ao_endpoint_openfda_drug_label" not in coleta_padrao
    assert "test_consulta_real_ao_endpoint_openfda_drug_label" in coleta_marcador
