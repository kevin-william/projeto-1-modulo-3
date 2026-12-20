"""Suite integrada de caracterizacao e regressao da arquitetura real-only."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from aplicacao_streamlit import montar_contexto_da_interface
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.observabilidade import EstadoDeProgresso, EtapaDeProgresso, EventoDeProgresso
from fonte.preparacao import preparar_recursos_locais
from fonte.verificacao.verificador_factual import (
    ErroDePreparacaoLocalDoModelo,
    EstrategiaDeInferenciaComCache,
    InferenciaPorModelo,
    VerificadorFactualPorInferencia,
)
from testes.dubles.adaptador_de_teste import ModeloSimuladoParaInterface
from testes.dubles.avaliacao_e_verificacao_de_teste import InferenciaDeterministicaDeTeste
from testes.suporte_real import criar_indice_faiss_integral_sem_manifesto_temporario


@pytest.mark.integracao_local
def test_fluxo_integrado_preparo_manifesto_progresso_sessoes_e_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida ponta a ponta: preparo integral, N2 manifesto, progresso, sessoes e cache N1."""
    banco = tmp_path / "integrado.sqlite3"
    dir_indice = tmp_path / "integral_local"
    criar_indice_faiss_integral_sem_manifesto_temporario(
        dir_indice,
        [
            {
                "span_id": "etori-1",
                "id_bula": "bula-etori",
                "nome_arquivo": "etoricoxibe.pdf",
                "medicamento_normalizado": "etoricoxibe",
                "texto": "Etoricoxibe com varfarina requer monitoramento da razao normalizada internacional.",
            },
            {
                "span_id": "varf-1",
                "id_bula": "bula-varf",
                "nome_arquivo": "varfarina.pdf",
                "medicamento_normalizado": "varfarina",
                "texto": "Varfarina apresenta risco de sangramento quando associada a anti-inflamatorios.",
            },
        ],
    )

    cfg = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=banco,
        caminho_do_indice_vetorial_integral=dir_indice,
        chave_de_api_opencode_go=SecretStr("chave-teste-offline"),
        diretorio_de_cache_de_modelos=tmp_path / "cache_hf_vazio",
        cache_habilitado=True,
    )

    # 1. Preparo gera manifesto N2 sem duplicar o FAISS
    preparo = preparar_recursos_locais(
        cfg,
        carregador_tokenizador=lambda *_a, **_kw: object(),
        carregador_modelo=lambda *_a, **_kw: object(),
    )
    assert preparo.caminho_banco == banco
    assert preparo.total_de_vetores_faiss == 2
    assert (dir_indice / "piloto_jev_manifesto.json").is_file()

    # 2. Execucao normal do modelo NLI real bloqueia download automatico quando cache esta vazio
    def carregador_vazio(nome, **kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("ausente no cache")

    nli_offline = InferenciaPorModelo(
        "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
        diretorio_de_cache=cfg.diretorio_de_cache_de_modelos,
        carregador_tokenizador=carregador_vazio,
        carregador_modelo=carregador_vazio,
    )
    with pytest.raises(ErroDePreparacaoLocalDoModelo, match="preparar_recursos_locais.py"):
        nli_offline.classificar("Premissa.", "Hipotese.")

    # 3. Grava uma sessao legada (sem prefixo streamlit:<modo>:) para comprovar preservacao
    repo_sessoes = RepositorioDeSessoesSqlite(banco)
    repo_sessoes.registrar_turno(
        "perfil_sintetico_ana",
        "sessao_legada_pre_v2",
        "t0",
        [
            MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="Pergunta legada"),
            MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo="Resposta legada"),
        ],
    )

    monkeypatch.setattr(
        "aplicacao_streamlit.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda *_a, **_kw: ModeloSimuladoParaInterface(),
    )
    monkeypatch.setattr(
        "aplicacao_streamlit.construir_verificador_factual",
        lambda _cfg, *, repositorio_cache_nli=None, ao_consultar_cache=None: VerificadorFactualPorInferencia(
            EstrategiaDeInferenciaComCache(
                InferenciaDeterministicaDeTeste(),
                repositorio_cache_nli,
                modo="real",
                ao_consultar_cache=ao_consultar_cache,
            )
        ),
    )

    # 4. Monta contexto integrado (dispara hit de manifesto N2)
    import httpx
    from testes.suporte_real import resposta_openfda_bula

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: resposta_openfda_bula(
                boxed_warning=["Etoricoxibe com varfarina requer monitoramento."]
            )
        )
    ) as http_openfda:
        contexto = montar_contexto_da_interface(cfg, cliente_http_openfda=http_openfda)
        try:
            assert contexto.rastreador_de_cache is not None
            assert contexto.rastreador_de_cache.resumo_de_metricas()["nivel_2_indice"]["hit"] == 1

            # 5. Primeiro turno documental: emite eventos reais de progresso e popula N1
            eventos_t1: list[EventoDeProgresso] = []
            consulta_doc = "O que diz a bula sobre a interação entre etoricoxibe e varfarina?"
            resposta_1 = contexto.orquestrador.conversar(
                identificador_do_perfil="perfil_sintetico_ana",
                identificador_da_sessao="streamlit:opencode_go:sessao_doc_1",
                identificador_do_turno="t1",
                consulta=consulta_doc,
                observador_de_progresso=eventos_t1.append,
            )
            assert not resposta_1.startswith("Limitação:")
            assert (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.INICIO) == (
                eventos_t1[0].etapa,
                eventos_t1[0].estado,
            )
            assert (EtapaDeProgresso.PERSISTENCIA, EstadoDeProgresso.CONCLUSAO) == (
                eventos_t1[-1].etapa,
                eventos_t1[-1].estado,
            )
            assert any(e.etapa == EtapaDeProgresso.CONSULTA_FONTE for e in eventos_t1)

            # 6. A mesma consulta em outra sessao reutiliza N1
            resposta_2 = contexto.orquestrador.conversar(
                identificador_do_perfil="perfil_sintetico_ana",
                identificador_da_sessao="streamlit:opencode_go:sessao_doc_2",
                identificador_do_turno="t1",
                consulta=consulta_doc,
            )
            assert resposta_2 == resposta_1
            metricas = contexto.rastreador_de_cache.resumo_de_metricas()
            assert metricas["nivel_1_nli"]["hit"] >= 1

            # 7. Listagem de sessoes exibe apenas sessoes do modo atual, preservando a legada
            sessoes_ana = repo_sessoes.listar_sessoes("perfil_sintetico_ana", "opencode_go")
            assert [s.identificador_da_sessao for s in sessoes_ana] == ["sessao_doc_2", "sessao_doc_1"]
            assert repo_sessoes.listar_sessoes("perfil_sintetico_carlos", "opencode_go") == []
            assert len(repo_sessoes.listar_mensagens("perfil_sintetico_ana", "sessao_legada_pre_v2")) == 2
        finally:
            contexto.fechar()
