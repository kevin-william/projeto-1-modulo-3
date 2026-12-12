import sqlite3

import pytest
from langchain_core.messages import AIMessage
from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem, RegistroDeMemoria, TipoDeMemoria
from fonte.memoria.gerenciador_de_janela import GerenciadorDeJanelaComPoda
from fonte.memoria.memoria_de_longo_prazo import MemoriaDeLongoPrazoSqlite
from fonte.memoria.reconhecedor_de_intencao import ReconhecedorDeIntencao
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados
from testes.dubles.dubles_de_dominio import DubleDeRepositorioDeSessoes, DubleDeRepositorioDeMemoriaDeLongoPrazo, DubleDeGerenciadorDeJanelaDeContexto


class AgenteDuble:
    def __init__(self):
        self.chamadas = []
        self.falhar = False

    def invoke(self, entrada, config):
        self.chamadas.append((entrada, config))
        if self.falhar:
            self.falhar = False
            raise RuntimeError("falha simulada")
        return {"messages": [AIMessage(content="Resposta informativa.")]}


def test_fluxo_isolado_e_retentativa():
    sessoes = DubleDeRepositorioDeSessoes()
    memoria = DubleDeRepositorioDeMemoriaDeLongoPrazo()
    agente = AgenteDuble()
    orquestrador = OrquestradorDeConversa(sessoes, memoria, DubleDeGerenciadorDeJanelaDeContexto(20), agente)
    agente.falhar = True
    with pytest.raises(RuntimeError):
        orquestrador.conversar("ana", "sessao", "1", "Tomo varfarina e tenho alergia a dipirona.")
    assert not sessoes.turnos
    orquestrador.conversar("ana", "sessao", "1", "Tomo varfarina e tenho alergia a dipirona.")
    for numero in range(2, 5):
        orquestrador.conversar("ana", "sessao", str(numero), "Qual a bula?")
    assert len(sessoes.listar_mensagens("ana", "sessao")) == 8
    assert "dipirona" in str(agente.chamadas[-1][0])
    total = len(agente.chamadas)
    orquestrador.conversar("ana", "sessao", "1", "Tomo varfarina e tenho alergia a dipirona.")
    assert len(agente.chamadas) == total
    orquestrador.conversar("outro", "sessao", "1", "Qual a bula?")
    assert agente.chamadas[-1][1] != agente.chamadas[-2][1]
    assert "dipirona" not in str(agente.chamadas[-1][0])


def test_retomada_e_isolamento_sqlite(tmp_path):
    caminho = inicializar_banco_de_dados(tmp_path / "teste.sqlite3")
    sessoes = RepositorioDeSessoesSqlite(caminho)
    memoria = MemoriaDeLongoPrazoSqlite(caminho)
    agente = AgenteDuble()
    conversa = OrquestradorDeConversa(sessoes, memoria, GerenciadorDeJanelaComPoda(), agente)
    conversa.conversar("perfil_sintetico_ana", "igual", "1", "Tomo varfarina e tenho alergia a dipirona.")
    retomada = OrquestradorDeConversa(RepositorioDeSessoesSqlite(caminho), MemoriaDeLongoPrazoSqlite(caminho), GerenciadorDeJanelaComPoda(), AgenteDuble())
    retomada.conversar("perfil_sintetico_ana", "igual", "2", "E a varfarina?")
    assert "dipirona" in str(retomada.agente.chamadas[-1][0])
    assert not sessoes.listar_mensagens("perfil_sintetico_carlos", "igual")
    assert not memoria.recuperar_memorias("perfil_sintetico_carlos", "varfarina", 5)
    assert memoria.recuperar_memorias("perfil_sintetico_ana", "varfarina", 5)[0].origem.startswith("usuario:")
    assert len(sessoes.listar_mensagens("perfil_sintetico_ana", "igual")) == 4


@pytest.mark.integracao_local
def test_memoria_substitui_fato_e_nao_registra_pergunta(tmp_path):
    caminho = inicializar_banco_de_dados(tmp_path / "fatos.sqlite3")
    memoria = MemoriaDeLongoPrazoSqlite(caminho)
    agente = AgenteDuble()
    fluxo = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(caminho), memoria, GerenciadorDeJanelaComPoda(), agente
    )
    perfil = "perfil_sintetico_ana"
    inicial = (perfil, "sessao-1", "1", "Uso varfarina e tenho alergia a dipirona.")
    fluxo.conversar(*inicial)
    fluxo.conversar(perfil, "sessao-1", "2", "Não uso mais varfarina.")
    fluxo.conversar(perfil, "sessao-1", "3", "Eu posso usar ibuprofeno?")
    fluxo.conversar(perfil, "sessao-1", "4", "Uso ibuprofeno?")
    fluxo.conversar(*inicial)
    fluxo.conversar(perfil, "sessao-2", "1", "Qual é minha declaração anterior?")

    recuperadas = memoria.recuperar_memorias(perfil, "varfarina dipirona ibuprofeno", 10)
    assert {memoria.conteudo for memoria in recuperadas} == {
        "Uso negado: varfarina.", "Alergia declarada: dipirona.",
    }
    contexto = [m.content for m in agente.chamadas[-1][0]["messages"] if m.type == "system"]
    assert "Uso negado: varfarina." in " ".join(contexto)
    assert "Uso declarado: varfarina." not in " ".join(contexto)


@pytest.mark.integracao_local
def test_memorias_legadas_sao_consolidadas_sem_apagar_episodios(tmp_path):
    caminho = tmp_path / "legado.sqlite3"
    conexao = sqlite3.connect(caminho)
    try:
        conexao.execute("""CREATE TABLE memorias_coala (
            perfil TEXT, identificador TEXT, tipo TEXT, conteudo TEXT, origem TEXT,
            PRIMARY KEY (perfil, identificador)
        )""")
        conexao.executemany("INSERT INTO memorias_coala VALUES (?, ?, ?, ?, ?)", [
            ("ana", "1", "semantica", "Uso varfarina.", "usuario:s:1"),
            ("ana", "2", "semantica", "Não uso mais varfarina.", "usuario:s:2"),
            ("ana", "3", "semantica", "Eu posso usar ibuprofeno?", "usuario:s:3"),
            ("ana", "4", "episodica", "Episódio verificado.", "verificacao:teste"),
        ])
        conexao.commit()
    finally:
        conexao.close()

    memoria = MemoriaDeLongoPrazoSqlite(caminho)

    assert {item.conteudo for item in memoria.recuperar_memorias("ana", "varfarina", 10)} == {
        "Uso negado: varfarina.", "Episódio verificado.",
    }


@pytest.mark.integracao_local
def test_retentativa_de_memoria_pendente_respeita_correcao_mais_recente(tmp_path):
    class MemoriaComPrimeiraGravacaoIndisponivel(MemoriaDeLongoPrazoSqlite):
        falhar = True

        def registrar_memoria(self, registro):
            if self.falhar:
                self.falhar = False
                raise RuntimeError("Falha simulada")
            super().registrar_memoria(registro)

    caminho = inicializar_banco_de_dados(tmp_path / "ordem.sqlite3")
    sessoes = RepositorioDeSessoesSqlite(caminho)
    memoria = MemoriaComPrimeiraGravacaoIndisponivel(caminho)
    fluxo = OrquestradorDeConversa(sessoes, memoria, GerenciadorDeJanelaComPoda(), AgenteDuble())
    perfil = "perfil_sintetico_ana"
    primeiro_turno = (perfil, "sessao-antiga", "1")
    with pytest.raises(RuntimeError, match="Falha simulada"):
        fluxo.conversar(*primeiro_turno, "Uso varfarina.")

    fluxo.conversar(perfil, "sessao-nova", "1", "Não uso mais varfarina.")
    fluxo.conversar(*primeiro_turno, "Uso varfarina.")

    assert sessoes.listar_memorias_pendentes(*primeiro_turno) == []
    recuperadas = memoria.recuperar_memorias(perfil, "varfarina", 5)
    assert [registro.conteudo for registro in recuperadas] == ["Uso negado: varfarina."]


def test_intencao_e_resumo():
    resultado = ReconhecedorDeIntencao().reconhecer("Tomo varfarina e tenho alergia a dipirona. Qual a interação? Posso usar ibuprofeno?")
    assert {"varfarina", "dipirona", "ibuprofeno"} <= set(resultado.medicamentos)
    assert "dipirona" in resultado.alergias
    assert len(resultado.subperguntas_decompostas) >= 2
    mensagens = [MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="uso varfarina diariamente") for _ in range(15)]
    reduzidas = GerenciadorDeJanelaComPoda(100).reduzir_com_resumo(mensagens)
    assert reduzidas[0].papel == PapelDaMensagem.SISTEMA
    assert "Resumo" in reduzidas[0].conteudo


def test_checkpoint_real_reconstruido_por_sessao():
    from fonte.agente.construtor_do_agente import construir_agente_react
    from fonte.adaptadores.adaptador_modelo_simulado import AdaptadorModeloSimulado
    agente = construir_agente_react(AdaptadorModeloSimulado(), [])
    conversa = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(), DubleDeGerenciadorDeJanelaDeContexto(20), agente)
    assert conversa.conversar("ana", "sessao", "1", "Tomo varfarina")
    assert conversa.conversar("ana", "sessao", "2", "O que fazer?")


def test_resumo_incremental_persistido_e_orcado(tmp_path):
    from langchain_core.messages.utils import count_tokens_approximately
    from fonte.memoria.gerenciador_de_janela import converter_para_mensagens_langchain
    banco = inicializar_banco_de_dados(tmp_path / "resumo.sqlite3")
    repositorio = RepositorioDeSessoesSqlite(banco)
    janela = GerenciadorDeJanelaComPoda(120)
    mensagens = [MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo=f"Declaração {numero}: tomo varfarina.") for numero in range(20)]
    contexto, resumo, quantidade = janela.reduzir_com_resumo_incremental(mensagens[:15])
    assert resumo and quantidade > 0
    repositorio.registrar_resumo("ana", "sessao", resumo, quantidade)
    resumo, quantidade = RepositorioDeSessoesSqlite(banco).obter_resumo("ana", "sessao")
    contexto, novo_resumo, nova_quantidade = janela.reduzir_com_resumo_incremental(mensagens, resumo, quantidade)
    assert nova_quantidade > quantidade
    assert count_tokens_approximately(converter_para_mensagens_langchain(contexto)) <= 120
    assert novo_resumo.count("Declaração 10:") <= 1
    assert repositorio.obter_resumo("outro", "sessao") == ("", 0)
