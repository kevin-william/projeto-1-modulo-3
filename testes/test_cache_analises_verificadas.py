"""Testes para cache de Nivel 3 (analises documentais verificadas — T10)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fonte.cache import (
    AnaliseDocumentalVerificada,
    EvidenciaDocumentalCacheada,
    RepositorioDeAnalisesVerificadasSqlite,
    VersoesDeProcessamento,
    extrair_escopo_documental_da_consulta,
    validar_elegibilidade_para_cache,
)
from fonte.configuracao.contratos_de_dominio import (
    EntidadesExtraidasDaConsulta,
    IntencaoDaConsulta,
    MensagemDaConversa,
    NivelDeGravidade,
    OrigemDaEvidencia,
    PapelDaMensagem,
)
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados


def _criar_analise(
    *,
    escopo: str = "interacao_par_simetrica",
    origem: str = "varfarina",
    destino: str = "ibuprofeno",
    simetrica: bool = True,
    origem_evidencia: OrigemDaEvidencia = OrigemDaEvidencia.CATALOGO_SQLITE,
    modo: str = "simulado",
    resumo: str = "O uso concomitante de varfarina e ibuprofeno aumenta o risco de sangramento.",
    aprovada: bool = True,
    coerente: bool = True,
    independente: bool = True,
    obtido_em: datetime | None = None,
) -> AnaliseDocumentalVerificada:
    agora = obtido_em or datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    return AnaliseDocumentalVerificada(
        escopo=escopo,  # type: ignore[arg-type]
        medicamento_origem=origem,
        medicamento_destino=destino,
        simetrica=simetrica,
        nivel_de_gravidade=NivelDeGravidade.GRAVE,
        resumo_documental=resumo,
        evidencias=[
            EvidenciaDocumentalCacheada(
                identificador="ev-1",
                referencia="Bula varfarina - Interacoes",
                trecho_ou_dado=resumo,
                origem=origem_evidencia,
                medicamento_origem=origem,
                medicamento_destino=destino,
                obtido_em_utc=agora.isoformat(),
            )
        ],
        versoes=VersoesDeProcessamento(
            modo_de_execucao=modo,  # type: ignore[arg-type]
            modelo_utilizado="deterministico-simulado",
            revisao_do_modelo="2",
        ),
        verificacao_factual_aprovada=aprovada,
        coerencia_aprovada=coerente,
        independente_de_perfil=independente,
        obtido_em_utc=agora.isoformat(),
    )


@pytest.mark.integracao_local
def test_hit_simetrico_preserva_direcao_das_evidencias_e_direcional_nao_inverte(
    tmp_path: Path,
) -> None:
    instante = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    repo = RepositorioDeAnalisesVerificadasSqlite(
        tmp_path / "analises.sqlite3", relogio_utc=lambda: instante
    )

    analise_simetrica = _criar_analise(
        escopo="interacao_par_simetrica",
        origem="varfarina",
        destino="ibuprofeno",
        simetrica=True,
        obtido_em=instante,
    )
    assert repo.registrar(analise_simetrica) is True

    # Consulta com ordem invertida (ibuprofeno, varfarina) da hit em escopo simetrico
    recuperada = repo.consultar(
        escopo="interacao_par_simetrica",
        medicamento_origem="ibuprofeno",
        medicamento_destino="varfarina",
        simetrica=True,
        versoes=analise_simetrica.versoes,
    )
    assert recuperada is not None
    # Direcao de cada evidencia e preservada exatamente como registrada
    assert recuperada.evidencias[0].medicamento_origem == "varfarina"
    assert recuperada.evidencias[0].medicamento_destino == "ibuprofeno"

    # Consulta direcional ("o que a bula de A diz sobre B?") NAO compartilha chave invertida
    analise_direcional = _criar_analise(
        escopo="consulta_direcional_bula",
        origem="varfarina",
        destino="ibuprofeno",
        simetrica=False,
        obtido_em=instante,
    )
    assert repo.registrar(analise_direcional) is True
    assert (
        repo.consultar(
            escopo="consulta_direcional_bula",
            medicamento_origem="varfarina",
            medicamento_destino="ibuprofeno",
            simetrica=False,
            versoes=analise_direcional.versoes,
        )
        is not None
    )
    assert (
        repo.consultar(
            escopo="consulta_direcional_bula",
            medicamento_origem="ibuprofeno",
            medicamento_destino="varfarina",
            simetrica=False,
            versoes=analise_direcional.versoes,
        )
        is None
    )


@pytest.mark.integracao_local
def test_expiracao_openfda_24h_invalida_analise_multifonte_e_isola_modo(tmp_path: Path) -> None:
    estado = {"agora": datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)}
    repo = RepositorioDeAnalisesVerificadasSqlite(
        tmp_path / "expiracao.sqlite3",
        ttl_openfda_horas=24.0,
        relogio_utc=lambda: estado["agora"],
    )

    analise_multifonte = _criar_analise(
        origem_evidencia=OrigemDaEvidencia.CATALOGO_SQLITE,
        modo="real",
        obtido_em=estado["agora"],
    )
    analise_multifonte.evidencias.append(
        EvidenciaDocumentalCacheada(
            identificador="openfda-1",
            referencia="openFDA Warfarin",
            trecho_ou_dado="Warning: bleeding risk.",
            origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
            medicamento_origem="varfarina",
            medicamento_destino="ibuprofeno",
            obtido_em_utc=estado["agora"].isoformat(),
        )
    )
    assert repo.registrar(analise_multifonte) is True

    # Antes de 24h -> hit em modo real, miss em modo simulado
    estado["agora"] = estado["agora"] + timedelta(hours=23)
    assert (
        repo.consultar(
            escopo="interacao_par_simetrica",
            medicamento_origem="varfarina",
            medicamento_destino="ibuprofeno",
            simetrica=True,
            versoes=analise_multifonte.versoes,
        )
        is not None
    )
    assert (
        repo.consultar(
            escopo="interacao_par_simetrica",
            medicamento_origem="varfarina",
            medicamento_destino="ibuprofeno",
            simetrica=True,
            versoes=analise_multifonte.versoes.model_copy(
                update={"modo_de_execucao": "simulado"}
            ),
        )
        is None
    )

    # Apos 24h -> evidencia openFDA expirou, toda analise multifonte e invalidada
    estado["agora"] = estado["agora"] + timedelta(hours=2)
    assert (
        repo.consultar(
            escopo="interacao_par_simetrica",
            medicamento_origem="varfarina",
            medicamento_destino="ibuprofeno",
            simetrica=True,
            versoes=analise_multifonte.versoes,
        )
        is None
    )
    assert repo.contar_entradas() == 0


@pytest.mark.integracao_local
def test_rejeita_respostas_personalizadas_nao_verificadas_e_limitadas(tmp_path: Path) -> None:
    repo = RepositorioDeAnalisesVerificadasSqlite(tmp_path / "gate.sqlite3")

    casos_rejeitados = [
        _criar_analise(independente=False),
        _criar_analise(aprovada=False),
        _criar_analise(coerente=False),
        _criar_analise(resumo="Limitação: fonte indisponível."),
        _criar_analise(resumo="Para o seu perfil com sua alergia, evite ibuprofeno."),
    ]
    for caso in casos_rejeitados:
        elegivel, _ = validar_elegibilidade_para_cache(caso)
        assert elegivel is False
        assert repo.registrar(caso) is False

    assert repo.contar_entradas() == 0


@pytest.mark.unitario
def test_extracao_de_escopo_documental_exclui_consultas_pessoais() -> None:
    entidades = EntidadesExtraidasDaConsulta(
        intencao=IntencaoDaConsulta.INTERACAO_MEDICAMENTOSA,
        medicamentos=["varfarina", "ibuprofeno"],
    )
    escopo_sim = extrair_escopo_documental_da_consulta(
        "Qual a interação entre varfarina e ibuprofeno?", entidades
    )
    assert escopo_sim is not None
    assert escopo_sim.escopo == "interacao_par_simetrica"
    assert escopo_sim.simetrica is True

    escopo_dir = extrair_escopo_documental_da_consulta(
        "O que a bula de varfarina diz sobre ibuprofeno?", entidades
    )
    assert escopo_dir is not None
    assert escopo_dir.escopo == "consulta_direcional_bula"
    assert escopo_dir.simetrica is False

    # Consultas com dados pessoais/perfil sao rejeitadas para cache compartilhado
    assert (
        extrair_escopo_documental_da_consulta(
            "Tenho alergia a dipirona. Qual a interação entre varfarina e ibuprofeno?",
            entidades,
        )
        is None
    )
    assert (
        extrair_escopo_documental_da_consulta(
            "Eu posso tomar ibuprofeno com minha varfarina?",
            entidades,
        )
        is None
    )


@pytest.mark.integracao_local
def test_limite_de_armazenamento_limpa_apenas_tabela_de_cache(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "limite_n3.sqlite3")
    sessoes = RepositorioDeSessoesSqlite(banco)
    sessoes.registrar_turno(
        "perfil_sintetico_ana",
        "streamlit:simulado:preservada",
        "t1",
        [
            MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="P"),
            MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo="R"),
        ],
    )
    repo = RepositorioDeAnalisesVerificadasSqlite(banco, limite_bytes=1200)
    for par in (("varfarina", "ibuprofeno"), ("clopidogrel", "omeprazol"), ("etoricoxibe", "losartana")):
        repo.registrar(_criar_analise(origem=par[0], destino=par[1]))

    assert repo.contar_entradas() < 3
    assert len(sessoes.listar_mensagens("perfil_sintetico_ana", "streamlit:simulado:preservada")) == 2
