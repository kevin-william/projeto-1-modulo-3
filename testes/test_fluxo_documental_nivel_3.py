"""Regressões de isolamento do Nível 3 com fontes e perfis sintéticos."""

import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.cache.cache_analises_verificadas import (
    AnaliseDocumentalVerificada,
    EvidenciaDocumentalCacheada,
    RepositorioDeAnalisesVerificadasSqlite,
    VersoesDeProcessamento,
    gerar_chave_analise_documental,
)
from fonte.cache.fluxo_documental_nivel_3 import FluxoDocumentalNivel3
from fonte.configuracao.contratos_de_dominio import (
    ClassificacaoFactual, EstadoDaConsulta, EvidenciaDocumental, MensagemDaConversa,
    OrigemDaEvidencia, PapelDaMensagem, RegistroDeMemoria, ResultadoDeCoerenciaLogica,
    ResultadoDeConsultaDeFonte, TipoDeMemoria,
)
from fonte.memoria.gerenciador_de_janela import GerenciadorDeJanelaComPoda
from fonte.memoria.memoria_de_longo_prazo import MemoriaDeLongoPrazoSqlite
from fonte.memoria.reconhecedor_de_intencao import ReconhecedorDeIntencao
from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss, resolver_arquivos_do_indice
from fonte.verificacao.validador_de_coerencia import ValidadorDeCoerenciaLogica
from fonte.verificacao.verificador_factual import InferenciaDeterministica, VerificadorFactualPorInferencia
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados
from testes.dubles.dubles_de_dominio import DubleDeVerificadorFactual


PERGUNTAS = (
    "Qual a interação entre varfarina e ibuprofeno?",
    "Qual é a interação entre ibuprofeno e varfarina?",
)
TRECHO = "O documento sintético menciona varfarina e ibuprofeno."
VERSOES = VersoesDeProcessamento(modo_de_execucao="simulado")
CHAVE = dict(
    escopo="interacao_par_simetrica", medicamento_origem="ibuprofeno",
    medicamento_destino="varfarina", simetrica=True, versoes=VERSOES,
)


def evidencia_documental():
    return EvidenciaDocumentalCacheada(
        identificador="trecho-par", referencia="FAISS | medicamento=ibuprofeno",
        trecho_ou_dado=TRECHO, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
        medicamento_origem="ibuprofeno", medicamento_destino="varfarina",
        obtido_em_utc="2026-01-01T00:00:00+00:00",
    )


class AgenteDeTeste:
    def __init__(self, resposta=TRECHO):
        self.contextos = []
        self.resposta = resposta

    def invoke(self, entrada, config=None):
        self.contextos.append("\n".join(str(item.content) for item in entrada["messages"]))
        return {"messages": [AIMessage(content=self.resposta)]}


class AgenteInfluenciadoPelaMemoria(AgenteDeTeste):
    def invoke(self, entrada, config=None):
        resultado = super().invoke(entrada, config)
        if "marcador_episodica_A" not in self.contextos[-1]:
            return resultado
        texto = "A fonte sintética inclui marcador_episodica_A."
        evidencia = EvidenciaDocumental(
            identificador="da-resposta-personalizada", referencia="FAISS | medicamento=ibuprofeno",
            origem=OrigemDaEvidencia.AMOSTRA_PORTATIL, trecho_ou_dado=texto,
        )
        saida_ferramenta = ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=evidencia.origem, evidencias=[evidencia],
        )
        return {"messages": [
            ToolMessage(content=saida_ferramenta.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="personalizada"),
            AIMessage(content=texto),
        ]}


def montar_orquestrador(banco, agente, fluxo=None, perfis=None, legado=None):
    return OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco), MemoriaDeLongoPrazoSqlite(banco),
        GerenciadorDeJanelaComPoda(), agente, repositorio_de_perfis=perfis,
        repositorio_de_analises=legado, fluxo_documental_nivel_3=fluxo,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )


def montar_fluxo(repo, fonte, verificador=None, coerencia=None):
    return FluxoDocumentalNivel3(
        repo, fonte, verificador or VerificadorFactualPorInferencia(InferenciaDeterministica()),
        coerencia or ValidadorDeCoerenciaLogica(), VERSOES,
    )


@pytest.mark.integracao_local
@pytest.mark.parametrize("com_perfis", [False, True])
def test_artefato_independe_da_ordem_dos_perfis_historico_e_memorias(tmp_path, com_perfis):
    artefatos = []
    for rodada, ordem in enumerate((("A", "B"), ("B", "A"))):
        banco = inicializar_banco_de_dados(tmp_path / f"perfis-{rodada}.sqlite3")
        cadastro = RepositorioDePerfisSqlite(banco)
        ids = {
            letra: cadastro.criar_perfil("Perfil " + letra, "marcador_perfil_" + letra, "", [])
            for letra in ordem
        }
        repo = RepositorioDeAnalisesVerificadasSqlite(banco)
        agente = AgenteInfluenciadoPelaMemoria()
        escopos = []

        def fonte(escopo):
            escopos.append(escopo)
            return [evidencia_documental()]

        orq = montar_orquestrador(banco, agente, montar_fluxo(repo, fonte), cadastro if com_perfis else None)
        for letra, perfil in ids.items():
            orq.sessoes.registrar_turno(perfil, "sessao", "historico", [
                MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo=f"varfarina marcador_historico_{letra}"),
                MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo="Registro de teste."),
            ], [])
            for tipo in (TipoDeMemoria.SEMANTICA, TipoDeMemoria.EPISODICA):
                orq.memoria.registrar_memoria(RegistroDeMemoria(
                    identificador=f"{letra}-{tipo.value}", identificador_do_perfil=perfil,
                    tipo=tipo, conteudo=f"varfarina ibuprofeno marcador_{tipo.value}_{letra}",
                    origem="fixture:sintetica",
                ))

        for letra, pergunta in zip(ordem, PERGUNTAS):
            resposta = orq.conversar(ids[letra], "sessao", "novo", pergunta)
            if letra == "A":
                assert resposta.startswith("Limitação: resposta não confirmada")
                assert "marcador_episodica_A" not in resposta
            else:
                assert resposta == TRECHO
            outro = "B" if letra == "A" else "A"
            contexto = agente.contextos[-1]
            assert TRECHO in contexto
            campos = ["historico", "semantica", "episodica"] + (["perfil"] if com_perfis else [])
            assert all(f"marcador_{campo}_{letra}" in contexto for campo in campos)
            assert all(f"marcador_{campo}_{outro}" not in contexto for campo in campos)

        assert len(escopos) == 1
        assert (escopos[0].medicamento_origem, escopos[0].medicamento_destino) == ("ibuprofeno", "varfarina")
        assert repo.contar_entradas() == 1
        analise = repo.consultar(**CHAVE, proveniencia="documental_isolado_v1")
        assert analise is not None
        artefatos.append(analise.model_dump_json())
        assert "marcador_" not in artefatos[-1]
    assert artefatos[0] == artefatos[1]


@pytest.mark.integracao_local
def test_legado_e_consultas_fora_do_escopo_nao_entram_no_fluxo_compartilhado(tmp_path):
    banco = inicializar_banco_de_dados(tmp_path / "legado.sqlite3")
    repo = RepositorioDeAnalisesVerificadasSqlite(banco)
    legado = AnaliseDocumentalVerificada(
        **CHAVE, resumo_documental="marcador_privado_A",
        evidencias=[evidencia_documental().model_copy(update={"trecho_ou_dado": "marcador_evidencia_A"})],
        verificacao_factual_aprovada=True, coerencia_aprovada=True, independente_de_perfil=True,
    )
    assert repo.registrar(legado)
    # Uma linha copiada para a chave nova continua inelegível sem a proveniência.
    with sqlite3.connect(banco) as conexao:
        carga = legado.model_dump(mode="json")
        del carga["proveniencia"]
        conexao.execute(
            """INSERT INTO cache_analises_verificadas
            SELECT ?, escopo, modo, ?, criado_em_utc, expira_em_utc, ultimo_acesso_em_utc, tamanho_bytes
            FROM cache_analises_verificadas WHERE chave = ?""",
            (gerar_chave_analise_documental(**CHAVE, proveniencia="documental_isolado_v1"),
             json.dumps(carga), gerar_chave_analise_documental(**CHAVE)),
        )
    assert repo.consultar(**CHAVE, proveniencia="documental_isolado_v1") is None
    agente = AgenteDeTeste()
    perfis = RepositorioDePerfisSqlite(banco)
    orq = montar_orquestrador(banco, agente, perfis=perfis, legado=repo)
    orq.repositorio_de_analises = repo
    orq.conversar("perfil_sintetico_carlos", "normal", "1", PERGUNTAS[0])
    assert "marcador_privado_A" not in agente.contextos[-1]

    chamadas = []

    def fonte(escopo):
        chamadas.append(escopo)
        return [evidencia_documental()]

    orq = montar_orquestrador(banco, agente, montar_fluxo(repo, fonte), perfis)
    for numero, pergunta in enumerate((
        "Quais são as doses seguras na interação entre varfarina e ibuprofeno?",
        "Tenho alergia. Qual a interação entre varfarina e ibuprofeno?",
        "Qual a interação entre varfarina e ibuprofeno? Estou grávida.",
        "Qual a interação entre varfarina e ibuprofeno para mim?",
    )):
        orq.conversar("perfil_sintetico_carlos", "pessoal", str(numero), pergunta)
        assert "marcador_privado_A" not in agente.contextos[-1]
        assert "Análise documental verificada" not in agente.contextos[-1]
    assert not chamadas
    resposta = orq.conversar("perfil_sintetico_carlos", "documental", "1", PERGUNTAS[0])
    assert resposta == TRECHO
    assert len(chamadas) == 1
    assert "marcador_privado_A" not in agente.contextos[-1]
    assert "marcador_evidencia_A" not in agente.contextos[-1]


@pytest.mark.parametrize("bloqueio", ["factual", "coerencia", "escopo"])
def test_etapa_documental_rejeita_evidencia_ou_verificacao_invalida(tmp_path, bloqueio):
    from fonte.cache.cache_analises_verificadas import extrair_escopo_documental_da_consulta

    class CoerenciaReprovada:
        def validar(self, resposta, evidencias):
            return ResultadoDeCoerenciaLogica(coerente=False)

    repo = RepositorioDeAnalisesVerificadasSqlite(tmp_path / "bloqueio.sqlite3")
    documento = evidencia_documental()
    if bloqueio == "escopo":
        documento = documento.model_copy(update={"trecho_ou_dado": "O documento menciona apenas ibuprofeno."})
    fluxo = montar_fluxo(
        repo, lambda _: [documento],
        verificador=DubleDeVerificadorFactual(ClassificacaoFactual.CONTRADICAO) if bloqueio == "factual" else None,
        coerencia=CoerenciaReprovada() if bloqueio == "coerencia" else None,
    )
    escopo = extrair_escopo_documental_da_consulta(
        PERGUNTAS[0], ReconhecedorDeIntencao().reconhecer(PERGUNTAS[0]),
    )
    assert fluxo.obter_analise(escopo) is None
    assert repo.contar_entradas() == 0


BULAS_PILOTO = (
    ("ibuprofeno", "varfarina", "O documento sintético de ibuprofeno menciona varfarina sob supervisão."),
    ("varfarina", "ibuprofeno", "O documento sintético de varfarina menciona ibuprofeno sob supervisão."),
)


@pytest.mark.integracao_local
def test_piloto_compara_mesmas_bulas_sem_cache_vazio_e_preenchido(tmp_path, monkeypatch):
    from aplicacao_streamlit import montar_contexto_da_interface
    from fonte.cache.manifesto_indice_faiss import gerar_e_salvar_manifesto_faiss
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from scripts.gerar_amostra_portatil_faiss import gerar_indice_amostra_portatil

    indice = tmp_path / "indice"
    indice.mkdir()
    caminho_faiss, metadados = resolver_arquivos_do_indice(indice, "amostra")

    def gerar_indice(sufixo=""):
        metadados.write_text(json.dumps({"chunks": [
            {"posicao_faiss": posicao, "medicamento_normalizado": origem,
             "nome_arquivo": origem + ".txt", "span_id": f"{origem}-{sufixo}", "texto": texto + sufixo}
            for posicao, (origem, _, texto) in enumerate(BULAS_PILOTO)
        ]}, ensure_ascii=False), encoding="utf-8")
        gerar_indice_amostra_portatil(metadados, indice)
        gerar_e_salvar_manifesto_faiss(indice, "amostra", caminho_faiss=caminho_faiss,
                                     caminho_metadados=metadados, quantidade_de_vetores=len(BULAS_PILOTO))

    gerar_indice()
    banco = tmp_path / "piloto.sqlite3"
    cfg = ConfiguracaoDoSistema(caminho_do_banco_de_dados_sqlite=banco,
                               caminho_do_indice_vetorial_amostra=indice, cache_habilitado=False)
    normal = montar_contexto_da_interface(cfg)
    piloto = montar_contexto_da_interface(cfg, habilitar_piloto_nivel_3=True)
    repo = RepositorioDeAnalisesVerificadasSqlite(banco)
    buscar = BuscadorVetorialFaiss.buscar_trechos_com_pontuacao
    chamadas = []

    def contar(self, consulta, *args, **kwargs):
        chamadas.append(consulta)
        return buscar(self, consulta, *args, **kwargs)

    monkeypatch.setattr(BuscadorVetorialFaiss, "buscar_trechos_com_pontuacao", contar)
    for posicao, (origem, destino, texto) in enumerate(BULAS_PILOTO):
        pergunta = f"O que diz a bula sobre interação de {origem} com {destino}?"
        referencias_sem_cache = []
        for modo, contexto, perfil, total_entradas, buscas in (
            ("desligado", normal, "ana", posicao, 1),
            ("vazio", piloto, "ana", posicao + 1, 1),
            ("preenchido", piloto, "carlos", posicao + 1, 0),
        ):
            chamadas.clear()
            contexto.observador.reiniciar_turno()
            resposta = contexto.orquestrador.conversar(f"perfil_sintetico_{perfil}", modo, str(posicao), pergunta)
            assert resposta == texto
            assert len(chamadas) == buscas
            assert repo.contar_entradas() == total_entradas
            assert contexto.observador.verificacao_factual_atual.aprovado
            assert contexto.observador.coerencia_logica_atual.coerente
            referencias = contexto.observador.fontes_e_referencias_da_verificacao
            assert len(referencias) == 1 and f"{origem}.txt" in referencias[0][1]
            if modo == "desligado":
                referencias_sem_cache = referencias
            else:
                assert referencias == referencias_sem_cache

    assert repo.contar_entradas() == 2
    piloto.orquestrador.conversar("perfil_sintetico_ana", "fora", "1", PERGUNTAS[0])
    piloto.orquestrador.conversar("perfil_sintetico_ana", "fora", "2", "Posso tomar varfarina com ibuprofeno?")
    assert repo.contar_entradas() == 2

    gerar_indice(" Há uma nova edição do documento sintético.")
    pergunta = "O que diz a bula sobre interação de ibuprofeno com varfarina?"
    chamadas.clear()
    piloto.orquestrador.conversar("perfil_sintetico_ana", "manifesto-alterado", "1", pergunta)
    assert len(chamadas) == 1
    assert repo.contar_entradas() == 2

    novo_contexto = montar_contexto_da_interface(cfg, habilitar_piloto_nivel_3=True)
    chamadas.clear()
    novo_contexto.orquestrador.conversar("perfil_sintetico_ana", "novo-indice", "1", pergunta)
    assert len(chamadas) == 1
    assert repo.contar_entradas() == 3


def test_falha_no_cache_e_evidencia_recente_preservam_verificacao(tmp_path):
    banco = inicializar_banco_de_dados(tmp_path / "falha.sqlite3")
    repo = RepositorioDeAnalisesVerificadasSqlite(banco)
    pergunta = "O que diz a bula sobre interação de ibuprofeno com varfarina?"
    trecho_recente = "O trecho sintético recente menciona varfarina na bula de ibuprofeno."

    class AgenteComEvidenciaRecente(AgenteDeTeste):
        def invoke(self, entrada, config=None):
            super().invoke(entrada, config)
            evidencia = evidencia_documental().model_copy(update={
                "identificador": "recente", "trecho_ou_dado": trecho_recente,
            })
            resultado = ResultadoDeConsultaDeFonte(estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
                origem=evidencia.origem,
                evidencias=[EvidenciaDocumental(**evidencia.model_dump(include=set(EvidenciaDocumental.model_fields)))],
            )
            return {"messages": [
                ToolMessage(content=resultado.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="recente"),
                AIMessage(content=trecho_recente),
            ]}

    def fonte_indisponivel(escopo):
        raise RuntimeError("Falha sintética de cache")

    agente = AgenteComEvidenciaRecente()
    versoes = VersoesDeProcessamento(modo_de_execucao="simulado", sha256_manifesto_faiss="a" * 64)
    verificador = VerificadorFactualPorInferencia(InferenciaDeterministica())
    coerencia = ValidadorDeCoerenciaLogica()
    for origem, fonte in (("falha", fonte_indisponivel), ("merge", lambda _: [evidencia_documental()])):
        fluxo = FluxoDocumentalNivel3(repo, fonte, verificador, coerencia, versoes)
        orq = montar_orquestrador(banco, agente, fluxo)
        assert orq.conversar("perfil_sintetico_ana", origem, "1", pergunta) == trecho_recente
        assert repo.contar_entradas() == (1 if origem == "merge" else 0)
