"""Testes das ferramentas fixas, semanticas, openFDA Drug Label e servico interno."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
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
@pytest.mark.parametrize("relato", ["Nao apresenta sangramento.", "Relata sangramento."])
def test_classificacao_invalida_nao_deduz_gravidade_por_palavra(relato: str) -> None:
    modelo = AdaptadorModeloSimulado(respostas_roteirizadas=["saida fora do esquema"])
    _, ferramenta = construir_ferramentas_semanticas(modelo)

    resultado = ClassificacaoDeGravidadeClinica.model_validate_json(
        ferramenta.invoke({"relato_clinico": relato})
    )

    assert resultado.nivel_de_gravidade == NivelDeGravidade.INDETERMINADA


@pytest.mark.unitario
def test_cliente_openfda_nao_aceita_modo_simulado_legado() -> None:
    with pytest.raises(TypeError):
        ClienteOpenFdaDrugLabel(modo_de_execucao="simulado")  # type: ignore[call-arg]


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
    cliente = ClienteOpenFdaDrugLabel(cliente_http=cliente_http)
    assert isinstance(cliente, ClienteApiExternaDeBulas)

    resultado = cliente.consultar_bula("varfarina")
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA
    assert "bula-fda-001" in resultado.evidencias[0].referencia
    assert "20260201" in resultado.evidencias[0].referencia
    assert "boxed_warning" in resultado.evidencias[0].referencia


def test_openfda_busca_secao_do_par_sem_trocar_a_secao_de_advertencias():
    def responder(requisicao):
        assert 'generic_name:"quetiapine"' in requisicao.url.params["search"]
        return httpx.Response(200, json={"results": [{
            "id": "bula-sintetica",
            "boxed_warning": ["Advertência individual do rótulo."],
            "drug_interactions": ["Contexto de teste. " * 80 + "Escitalopram é citado nesta seção sintética."],
        }]})

    with httpx.Client(transport=httpx.MockTransport(responder)) as http:
        cliente = ClienteOpenFdaDrugLabel(cliente_http=http)
        ferramenta = construir_ferramenta_openfda(cliente)
        do_par = ResultadoDeConsultaDeFonte.model_validate_json(ferramenta.invoke({
            "nome_do_medicamento": "hemifumarato de quetiapina",
            "outro_medicamento": "oxalato de escitalopram",
        }))
        assert do_par.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
        assert "secao=drug_interactions" in do_par.evidencias[0].referencia
        assert "Escitalopram é citado" in do_par.evidencias[0].trecho_ou_dado
        assert "secao=boxed_warning" in cliente.consultar_bula("quetiapina").evidencias[0].referencia
        assert cliente.consultar_interacao("quetiapina", "varfarina").codigo_de_diagnostico == "sem_trecho_do_par"


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("resposta_ou_erro", "estado_esperado"),
    [
        (httpx.Response(404, json={"error": {"code": "NOT_FOUND"}}), EstadoDaConsulta.AUSENCIA_DE_DADOS),
        (httpx.Response(429, json={"error": {"code": "RATE_LIMIT"}}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(503, json={"error": {"code": "SERVER_ERROR"}}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(200, content=b"nao-e-json"), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(200, json={}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(200, json={"results": "invalido"}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(200, json={"results": [None]}), EstadoDaConsulta.INDISPONIVEL),
        (httpx.Response(200, json={"results": [{}]}), EstadoDaConsulta.INDISPONIVEL),
        (
            httpx.Response(200, json={"results": [{"id": "bula-teste", "warnings": [42]}]}),
            EstadoDaConsulta.INDISPONIVEL,
        ),
        (httpx.Response(200, json={"results": []}), EstadoDaConsulta.AUSENCIA_DE_DADOS),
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
    cliente = ClienteOpenFdaDrugLabel(cliente_http=cliente_http)

    resultado = cliente.consultar_bula("varfarina")
    assert resultado.estado == estado_esperado
    assert resultado.mensagem_de_diagnostico


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("corpo", "estado_esperado"),
    [
        (b"nao-e-json", EstadoDaConsulta.INDISPONIVEL),
        (b"[]", EstadoDaConsulta.INDISPONIVEL),
        (b"{}", EstadoDaConsulta.INDISPONIVEL),
        (b'{"estado":"desconhecido"}', EstadoDaConsulta.INDISPONIVEL),
        (b'{"estado":"dados_encontrados"}', EstadoDaConsulta.INDISPONIVEL),
        (b'{"estado":"indisponivel"}', EstadoDaConsulta.INDISPONIVEL),
        (b'{"estado":"ausencia_de_dados"}', EstadoDaConsulta.AUSENCIA_DE_DADOS),
    ],
)
def test_cliente_interno_distingue_resposta_invalida_e_ausencia(
    corpo: bytes, estado_esperado: EstadoDaConsulta
) -> None:
    transporte = httpx.MockTransport(lambda _: httpx.Response(200, content=corpo))
    with httpx.Client(transport=transporte) as cliente_http:
        cliente = ClienteHttpProtocoloInterno("http://127.0.0.1", cliente_http=cliente_http)
        resultado = cliente.consultar_severidade("medicamento a", "medicamento b")

    assert resultado.estado == estado_esperado
    assert not resultado.evidencias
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
    cliente = ClienteOpenFdaDrugLabel()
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


@pytest.mark.integracao_local
@pytest.mark.parametrize(
    ("origem", "destino", "gravidade"),
    [
        ("ibuprofeno", "varfarina", "grave"),
        ("acido acetilsalicilico", "varfarina", "grave"),
        ("clopidogrel", "omeprazol", "grave"),
        ("etoricoxibe", "varfarina", "moderada"),
    ],
)
def test_servidor_protocolo_interno_atende_quatro_regras_por_contexto(
    origem: str, destino: str, gravidade: str
) -> None:
    servidor = ServidorDeProtocoloClinicoInterno(porta=0)
    with servidor as endereco:
        cliente = ClienteHttpProtocoloInterno(endereco_base=endereco)
        resultado = cliente.consultar_severidade(origem, destino)
        assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
        assert resultado.origem == OrigemDaEvidencia.REGRA_INTERNA
        assert f"gravidade {gravidade}" in resultado.evidencias[0].trecho_ou_dado.lower()
    assert servidor.em_execucao is False


@pytest.mark.integracao_local
def test_servidor_protocolo_interno_portas_efemeras_e_reuso_de_porta() -> None:
    primeiro = ServidorDeProtocoloClinicoInterno(porta=0)
    segundo = ServidorDeProtocoloClinicoInterno(porta=0)
    with primeiro as endereco_1, segundo as endereco_2:
        porta_1 = primeiro.porta_ativa
        assert endereco_1 != endereco_2
        assert porta_1 != segundo.porta_ativa
    # Apos encerrar, a porta anteriormente usada pode ser vinculada novamente.
    terceiro = ServidorDeProtocoloClinicoInterno(porta=porta_1)
    with terceiro:
        assert terceiro.porta_ativa == porta_1


@pytest.mark.integracao_local
def test_cliente_protocolo_interno_reporta_indisponibilidade_apos_fechamento() -> None:
    servidor = ServidorDeProtocoloClinicoInterno(porta=0)
    with servidor as endereco:
        pass
    cliente = ClienteHttpProtocoloInterno(endereco_base=endereco, tempo_limite_em_segundos=0.5)
    resultado = cliente.consultar_severidade("varfarina", "ibuprofeno")
    assert resultado.estado == EstadoDaConsulta.INDISPONIVEL
    assert resultado.origem == OrigemDaEvidencia.REGRA_INTERNA


@pytest.mark.integracao_local
def test_contextos_streamlit_compartilham_servidor_e_fecham_checkpointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import SecretStr
    from aplicacao_streamlit import (
        encerrar_servidor_de_protocolo_compartilhado,
        montar_contexto_da_interface,
        obter_endereco_do_protocolo_interno,
    )
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from testes.suporte_real import (
        criar_indice_faiss_integral_temporario,
        criar_verificador_nli_controlado,
    )

    dir_indice = tmp_path / "idx_integral"
    criar_indice_faiss_integral_temporario(dir_indice)
    monkeypatch.setattr(
        "aplicacao_streamlit.construir_verificador_factual",
        lambda *_args, **_kwargs: criar_verificador_nli_controlado("entailment"),
    )

    encerrar_servidor_de_protocolo_compartilhado()
    try:
        endereco_a = obter_endereco_do_protocolo_interno(porta=0)
        endereco_b = obter_endereco_do_protocolo_interno(porta=0)
        assert endereco_a == endereco_b

        dir_a = tmp_path / "sessao_a"
        dir_b = tmp_path / "sessao_b"
        cfg_a = ConfiguracaoDoSistema(
            caminho_do_banco_de_dados_sqlite=dir_a / "a.sqlite3",
            chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
            caminho_do_indice_vetorial_integral=dir_indice,
        )
        cfg_b = ConfiguracaoDoSistema(
            caminho_do_banco_de_dados_sqlite=dir_b / "b.sqlite3",
            chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
            caminho_do_indice_vetorial_integral=dir_indice,
        )
        ctx_a = montar_contexto_da_interface(cfg_a, persistencia_local_do_grafo=True)
        ctx_b = montar_contexto_da_interface(cfg_b, persistencia_local_do_grafo=True)
        try:
            ctx_a.fechar()
            # Fechar um contexto nao derruba o servidor compartilhado nem o outro contexto.
            cliente = ClienteHttpProtocoloInterno(endereco_base=endereco_a)
            assert cliente.consultar_severidade("ibuprofeno", "varfarina").estado == EstadoDaConsulta.DADOS_ENCONTRADOS
            assert ctx_b.orquestrador is not None
        finally:
            ctx_b.fechar()
    finally:
        encerrar_servidor_de_protocolo_compartilhado()


@pytest.mark.integracao_local
def test_montar_contexto_fecha_recursos_em_falha_parcial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import SecretStr
    import aplicacao_streamlit as app
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from testes.suporte_real import (
        criar_indice_faiss_integral_temporario,
        criar_verificador_nli_controlado,
    )

    dir_indice = tmp_path / "idx_integral"
    criar_indice_faiss_integral_temporario(dir_indice)
    monkeypatch.setattr(
        app,
        "construir_verificador_factual",
        lambda *_args, **_kwargs: criar_verificador_nli_controlado("entailment"),
    )

    def falhar_construcao(*_args, **_kwargs):
        raise RuntimeError("falha simulada na montagem")

    monkeypatch.setattr(app, "construir_agente_react", falhar_construcao)
    cfg = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=tmp_path / "falha.sqlite3",
        chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
        caminho_do_indice_vetorial_integral=dir_indice,
    )
    with pytest.raises(RuntimeError, match="falha simulada na montagem"):
        app.montar_contexto_da_interface(cfg, persistencia_local_do_grafo=True)


@pytest.mark.integracao_local
def test_openfda_real_chega_ao_transporte_no_fluxo_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import SecretStr
    from aplicacao_streamlit import montar_contexto_da_interface
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from testes.suporte_real import (
        criar_indice_faiss_integral_temporario,
        criar_manipulador_sequencial,
        criar_verificador_nli_controlado,
        resposta_anthropic_texto,
        resposta_anthropic_tool_use,
        resposta_openfda_bula,
    )

    dir_indice = tmp_path / "idx_integral"
    criar_indice_faiss_integral_temporario(dir_indice)
    requisicoes: list[httpx.Request] = []

    def responder_openfda(req: httpx.Request) -> httpx.Response:
        requisicoes.append(req)
        return resposta_openfda_bula(
            identificador="fda-real-offline-1",
            boxed_warning=["Risk of bleeding."],
            drug_interactions=["Avoid concomitant use with ibuprofen due to bleeding risk."],
        )

    monkeypatch.setattr(
        "aplicacao_streamlit.construir_verificador_factual",
        lambda *_args, **_kwargs: criar_verificador_nli_controlado("entailment"),
    )
    manipulador_llm = criar_manipulador_sequencial(
        [
            resposta_anthropic_tool_use(
                "consultar_bula_openfda", {"nome_do_medicamento": "varfarina"}
            ),
            resposta_anthropic_texto("Risk of bleeding."),
        ],
        repetir_ultima=True,
        rotulo="opencode_go",
    )
    with (
        httpx.Client(transport=httpx.MockTransport(responder_openfda)) as http_openfda,
        httpx.Client(transport=httpx.MockTransport(manipulador_llm)) as http_llm,
    ):
        cfg = ConfiguracaoDoSistema(
            caminho_do_banco_de_dados_sqlite=tmp_path / "openfda_real.sqlite3",
            chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
            caminho_do_indice_vetorial_integral=dir_indice,
        )
        ctx = montar_contexto_da_interface(
            cfg,
            persistencia_local_do_grafo=False,
            cliente_http_openfda=http_openfda,
            cliente_http_opencode_go=http_llm,
        )
        try:
            resposta = ctx.orquestrador.conversar_estruturado(
                "perfil_sintetico_ana",
                "sessao-openfda-real",
                "turno-1",
                "Consulte na openFDA a bula de varfarina.",
            )
        finally:
            ctx.fechar()

    assert len(requisicoes) == 1
    assert "warfarin" in requisicoes[0].url.params["search"]
    assert resposta.texto


@pytest.mark.unitario
def test_criar_cliente_openfda_real_usa_transporte_injetado_e_preserva_diagnosticos() -> None:
    from fonte.ferramentas.ferramenta_api_externa import criar_cliente_openfda_real
    from testes.suporte_real import resposta_openfda_bula

    def responder(_req: httpx.Request) -> httpx.Response:
        return resposta_openfda_bula(
            identificador="fda-par-1",
            drug_interactions=["Ibuprofen increases bleeding risk."],
        )

    with httpx.Client(transport=httpx.MockTransport(responder)) as http:
        cliente = criar_cliente_openfda_real(cliente_http=http)
        com_par = cliente.consultar_interacao("varfarina", "ibuprofeno")
        sem_par = cliente.consultar_interacao("varfarina", "omeprazol")

    assert com_par.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert "fda-par-1" in com_par.evidencias[0].referencia
    assert "(simulado)" not in com_par.evidencias[0].referencia
    assert sem_par.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    assert sem_par.codigo_de_diagnostico == "sem_trecho_do_par"
