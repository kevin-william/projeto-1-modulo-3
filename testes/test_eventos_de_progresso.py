"""Testes unitarios e de integracao para eventos reais de progresso no orquestrador (T03)."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.configuracao.contratos_de_dominio import RespostaDaConsulta
from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.observabilidade import (
    EstadoDeProgresso,
    EtapaDeProgresso,
    EventoDeProgresso,
)
from testes.dubles.dubles_de_dominio import (
    DubleDeGerenciadorDeJanelaDeContexto,
    DubleDeRepositorioDeMemoriaDeLongoPrazo,
    DubleDeRepositorioDeSessoes,
    DubleDeValidadorDeCoerencia,
    DubleDeVerificadorFactual,
)


class _AgenteComCallbacks:
    def __init__(
        self,
        *,
        chamar_ferramenta: bool = True,
        falhar_ferramenta: bool = False,
        falhar_agente: bool = False,
    ) -> None:
        self.chamar_ferramenta = chamar_ferramenta
        self.falhar_ferramenta = falhar_ferramenta
        self.falhar_agente = falhar_agente
        self.callbacks_recebidos: list = []

    def invoke(self, entrada, config=None):
        callbacks = (config or {}).get("callbacks", [])
        self.callbacks_recebidos = list(callbacks)
        if self.falhar_agente:
            raise RuntimeError("erro simulado no modelo")

        mensagens = []
        if self.chamar_ferramenta:
            run_id = uuid4()
            for cb in callbacks:
                cb.on_tool_start(
                    {"name": "buscar_trechos_de_bulas"},
                    '{"consulta": "varfarina segredo-sk_123456"}',
                    run_id=run_id,
                )
            if self.falhar_ferramenta:
                for cb in callbacks:
                    cb.on_tool_error(RuntimeError("timeout fonte"), run_id=run_id)
                raise RuntimeError("ferramenta falhou")
            resultado = ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
                origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
                evidencias=[
                    EvidenciaDocumental(
                        identificador="ev-1",
                        referencia="FAISS | Bula varfarina | medicamento=varfarina | similaridade=0.900",
                        trecho_ou_dado="A varfarina aumenta o risco de sangramento.",
                        origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
                    )
                ],
            )
            payload = resultado.model_dump_json()
            for cb in callbacks:
                cb.on_tool_end(payload, run_id=run_id)
            mensagens.append(
                ToolMessage(content=payload, name="buscar_trechos_de_bulas", tool_call_id="call-1")
            )

        mensagens.append(AIMessage(content="A varfarina aumenta o risco de sangramento."))
        return {"messages": mensagens}


@pytest.mark.unitario
def test_emite_eventos_em_ordem_real_com_identidade_e_sem_dados_pessoais() -> None:
    eventos: list[EventoDeProgresso] = []
    agente = _AgenteComCallbacks(chamar_ferramenta=True)
    orquestrador = OrquestradorDeConversa(
        repositorio_de_sessoes=DubleDeRepositorioDeSessoes(),
        repositorio_de_memoria=DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        gerenciador_de_janela=DubleDeGerenciadorDeJanelaDeContexto(),
        agente=agente,
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
        observador_de_progresso=eventos.append,
    )

    consulta_sensivel = "Tenho alergia a dipirona, CPF 123.456.789-00, segredo sk_123456. Bula de varfarina?"
    resposta = orquestrador.conversar("perfil_ana", "sessao_1", "turno_42", consulta_sensivel)

    assert resposta == "A varfarina aumenta o risco de sangramento."
    sequencia = [(e.etapa, e.estado, e.componente) for e in eventos]
    assert sequencia == [
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.INICIO, ""),
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.CONCLUSAO, ""),
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.INICIO, ""),
        (EtapaDeProgresso.CONSULTA_FONTE, EstadoDeProgresso.INICIO, "buscar_trechos_de_bulas"),
        (EtapaDeProgresso.CONSULTA_FONTE, EstadoDeProgresso.CONCLUSAO, "buscar_trechos_de_bulas"),
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.CONCLUSAO, ""),
        (EtapaDeProgresso.VERIFICACAO, EstadoDeProgresso.INICIO, ""),
        (EtapaDeProgresso.VERIFICACAO, EstadoDeProgresso.CONCLUSAO, ""),
        (EtapaDeProgresso.PERSISTENCIA, EstadoDeProgresso.INICIO, ""),
        (EtapaDeProgresso.PERSISTENCIA, EstadoDeProgresso.CONCLUSAO, ""),
    ]

    for evento in eventos:
        assert evento.identificador_do_perfil == "perfil_ana"
        assert evento.identificador_da_sessao == "sessao_1"
        assert evento.identificador_do_turno == "turno_42"
        datetime.fromisoformat(evento.horario_utc)
        serializado = evento.model_dump_json()
        assert "123.456.789-00" not in serializado
        assert "dipirona" not in serializado.lower()
        assert "sk_123456" not in serializado


@pytest.mark.parametrize("chamar_ferramenta", [True, False])
def test_saida_estruturada_chega_apos_coordenacao_e_verificacao(chamar_ferramenta):
    orquestrador = OrquestradorDeConversa(
        repositorio_de_sessoes=DubleDeRepositorioDeSessoes(),
        repositorio_de_memoria=DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        gerenciador_de_janela=DubleDeGerenciadorDeJanelaDeContexto(),
        agente=_AgenteComCallbacks(chamar_ferramenta=chamar_ferramenta),
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    eventos = []
    resultado = orquestrador.conversar_estruturado(
        "perfil_ana", "sessao", "turno", "Consulte a bula de varfarina.", eventos.append,
    )
    assert RespostaDaConsulta.model_validate_json(resultado.model_dump_json()) == resultado
    assert resultado.verificada is chamar_ferramenta
    assert bool(resultado.referencias) is chamar_ferramenta
    assert bool(resultado.limitacoes) is not chamar_ferramenta
    coordenacao = [e.componente for e in eventos if e.etapa == EtapaDeProgresso.COORDENACAO]
    assert coordenacao == ["delegacao", "retorno", "composicao"]
    assert eventos[-1].etapa == EtapaDeProgresso.PERSISTENCIA


@pytest.mark.unitario
def test_nao_infere_consulta_de_fonte_quando_ferramenta_nao_e_acionada() -> None:
    eventos: list[EventoDeProgresso] = []
    orquestrador = OrquestradorDeConversa(
        repositorio_de_sessoes=DubleDeRepositorioDeSessoes(),
        repositorio_de_memoria=DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        gerenciador_de_janela=DubleDeGerenciadorDeJanelaDeContexto(),
        agente=_AgenteComCallbacks(chamar_ferramenta=False),
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )

    orquestrador.conversar(
        "perfil_ana",
        "sessao_2",
        "turno_1",
        "Pergunta sem ferramenta",
        observador_de_progresso=eventos.append,
    )

    assert all(e.etapa != EtapaDeProgresso.CONSULTA_FONTE for e in eventos)
    assert eventos[-1].etapa == EtapaDeProgresso.PERSISTENCIA
    assert eventos[-1].estado == EstadoDeProgresso.CONCLUSAO


@pytest.mark.unitario
def test_emite_falha_em_erro_de_agente_ferramenta_e_persistencia() -> None:
    # 1. Falha no agente
    eventos_agente: list[EventoDeProgresso] = []
    orq_agente = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        _AgenteComCallbacks(falhar_agente=True),
        observador_de_progresso=eventos_agente.append,
    )
    with pytest.raises(RuntimeError, match="erro simulado"):
        orq_agente.conversar("p", "s", "t1", "Consulta")
    assert [(e.etapa, e.estado) for e in eventos_agente] == [
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.INICIO),
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.CONCLUSAO),
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.INICIO),
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.FALHA),
    ]

    # 2. Falha na ferramenta
    eventos_ferramenta: list[EventoDeProgresso] = []
    orq_ferramenta = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        _AgenteComCallbacks(chamar_ferramenta=True, falhar_ferramenta=True),
        observador_de_progresso=eventos_ferramenta.append,
    )
    with pytest.raises(RuntimeError, match="ferramenta falhou"):
        orq_ferramenta.conversar("p", "s", "t2", "Consulta")
    assert (EtapaDeProgresso.CONSULTA_FONTE, EstadoDeProgresso.FALHA) in [
        (e.etapa, e.estado) for e in eventos_ferramenta
    ]
    assert eventos_ferramenta[-1].etapa == EtapaDeProgresso.EXECUCAO_AGENTE
    assert eventos_ferramenta[-1].estado == EstadoDeProgresso.FALHA

    # 3. Falha na persistencia
    class SessoesComFalha(DubleDeRepositorioDeSessoes):
        def registrar_turno(self, *args, **kwargs):
            raise OSError("disco cheio")

    eventos_persistencia: list[EventoDeProgresso] = []
    orq_persistencia = OrquestradorDeConversa(
        SessoesComFalha(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        _AgenteComCallbacks(chamar_ferramenta=True),
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
        observador_de_progresso=eventos_persistencia.append,
    )
    with pytest.raises(OSError, match="disco cheio"):
        orq_persistencia.conversar("p", "s", "t3", "Consulta")
    assert eventos_persistencia[-2:] == [
        pytest.approx(eventos_persistencia[-2]),
        pytest.approx(eventos_persistencia[-1]),
    ]
    assert (eventos_persistencia[-2].etapa, eventos_persistencia[-2].estado) == (
        EtapaDeProgresso.PERSISTENCIA,
        EstadoDeProgresso.INICIO,
    )
    assert (eventos_persistencia[-1].etapa, eventos_persistencia[-1].estado) == (
        EtapaDeProgresso.PERSISTENCIA,
        EstadoDeProgresso.FALHA,
    )


@pytest.mark.unitario
def test_execucao_sem_observador_preserva_comportamento_anterior() -> None:
    agente = _AgenteComCallbacks(chamar_ferramenta=True)
    orquestrador = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        agente,
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = orquestrador.conversar("p", "s", "t1", "Consulta")
    assert resposta == "A varfarina aumenta o risco de sangramento."
    assert agente.callbacks_recebidos == []
