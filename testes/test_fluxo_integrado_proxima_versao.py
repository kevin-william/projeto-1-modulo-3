"""Suite integrada de caracterizacao e regressao da proxima versao (T12)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from aplicacao_streamlit import montar_contexto_da_interface
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.observabilidade import EstadoDeProgresso, EtapaDeProgresso, EventoDeProgresso
from fonte.preparacao import preparar_recursos_locais
from fonte.verificacao.verificador_factual import (
    ErroDePreparacaoLocalDoModelo,
    InferenciaPorModelo,
)

DIRETORIO_AMOSTRA = Path("dados/indice_vetorial_amostra")


@pytest.mark.integracao_local
def test_fluxo_integrado_preparo_manifesto_progresso_sessoes_e_cache(tmp_path: Path) -> None:
    """Valida ponta a ponta: preparo offline, N2 manifesto, progresso, sessoes e cache N1/N3."""
    banco = tmp_path / "integrado.sqlite3"
    dir_amostra = tmp_path / "amostra_local"
    dir_amostra.mkdir(parents=True, exist_ok=True)
    for nome in ("amostra_bulas.faiss", "amostra_bulas_chunks.json"):
        shutil.copy2(DIRETORIO_AMOSTRA / nome, dir_amostra / nome)

    cfg = ConfiguracaoDoSistema(
        modo_de_execucao_do_modelo="simulado",
        caminho_do_banco_de_dados_sqlite=banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_amostra,
        modo_da_api_externa="simulado",
        modo_de_verificacao_factual="simulado",
        diretorio_de_cache_de_modelos=tmp_path / "cache_hf_vazio",
        cache_habilitado=True,
    )

    # 1. Preparo de recursos locais gera manifesto N2 sem duplicar o FAISS
    preparo = preparar_recursos_locais(cfg)
    assert preparo.caminho_banco == banco
    assert preparo.total_de_vetores_faiss == 14
    assert (dir_amostra / "amostra_bulas_manifesto.json").is_file()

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

    # 4. Monta contexto integrado (dispara hit de manifesto N2)
    contexto = montar_contexto_da_interface(cfg)
    assert contexto.rastreador_de_cache is not None
    assert contexto.rastreador_de_cache.resumo_de_metricas()["nivel_2_indice"]["hit"] == 1

    # 5. Primeiro turno documental: emite eventos reais de progresso e popula N1 e N3
    eventos_t1: list[EventoDeProgresso] = []
    consulta_doc = "O que diz a bula sobre a interação entre etoricoxibe e varfarina?"
    resposta_1 = contexto.orquestrador.conversar(
        identificador_do_perfil="perfil_sintetico_ana",
        identificador_da_sessao="streamlit:simulado:sessao_doc_1",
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

    # 6. Segundo turno em outra sessao com par invertido -> hit N3 + hit N1 com mesma resposta!
    resposta_2 = contexto.orquestrador.conversar(
        identificador_do_perfil="perfil_sintetico_ana",
        identificador_da_sessao="streamlit:simulado:sessao_doc_2",
        identificador_do_turno="t1",
        consulta="O que diz a bula sobre a interação entre varfarina e etoricoxibe?",
    )
    assert resposta_2 == resposta_1
    metricas = contexto.rastreador_de_cache.resumo_de_metricas()
    assert metricas["nivel_3_analise"]["hit"] == 1
    assert metricas["nivel_1_nli"]["hit"] >= 1

    # 7. Listagem de sessoes exibe apenas sessoes do modo atual, preservando a legada no banco
    sessoes_ana = repo_sessoes.listar_sessoes("perfil_sintetico_ana", "simulado")
    assert [s.identificador_da_sessao for s in sessoes_ana] == ["sessao_doc_2", "sessao_doc_1"]
    assert repo_sessoes.listar_sessoes("perfil_sintetico_carlos", "simulado") == []
    assert len(repo_sessoes.listar_mensagens("perfil_sintetico_ana", "sessao_legada_pre_v2")) == 2

    # 8. Consulta com declaracao pessoal nao e compartilhada e permanece isolada ao perfil
    contexto.orquestrador.conversar(
        identificador_do_perfil="perfil_sintetico_ana",
        identificador_da_sessao="streamlit:simulado:sessao_pessoal",
        identificador_do_turno="t1",
        consulta="Tenho alergia a dipirona. O que diz a bula sobre interação de etoricoxibe?",
    )
    assert contexto.orquestrador.memoria.recuperar_memorias("perfil_sintetico_carlos", "dipirona", 5) == []
