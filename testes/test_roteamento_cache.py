"""Testes de integracao para roteamento e observabilidade dos tres niveis de cache (T11)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.cache import (
    RepositorioDeAnalisesVerificadasSqlite,
    RepositorioDeCacheNliSqlite,
)
from fonte.configuracao.contratos_de_dominio import (
    ClassificacaoFactual,
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.memoria.gerenciador_de_janela import GerenciadorDeJanelaComPoda
from fonte.memoria.memoria_de_longo_prazo import MemoriaDeLongoPrazoSqlite
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.observabilidade import RastreadorDeCache
from fonte.verificacao.validador_de_coerencia import ValidadorDeCoerenciaLogica
from fonte.verificacao.verificador_factual import (
    EstrategiaDeInferenciaComCache,
    InferenciaDeterministica,
    VerificadorFactualPorInferencia,
)
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados


class _AgenteDocumentalContabilizado:
    def __init__(self, trecho: str = "A varfarina com ibuprofeno aumenta o risco de sangramento.") -> None:
        self.trecho = trecho
        self.chamadas = 0

    def invoke(self, entrada, config=None):
        self.chamadas += 1
        resultado = ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=OrigemDaEvidencia.CATALOGO_SQLITE,
            evidencias=[
                EvidenciaDocumental(
                    identificador="sql-varfarina-ibuprofeno",
                    referencia="Catalogo SQLite - Interacoes",
                    trecho_ou_dado=self.trecho,
                    origem=OrigemDaEvidencia.CATALOGO_SQLITE,
                )
            ],
        )
        return {
            "messages": [
                ToolMessage(
                    content=resultado.model_dump_json(),
                    name="consultar_dados_estruturados_de_medicamentos",
                    tool_call_id="call-sql",
                ),
                AIMessage(content=self.trecho),
            ]
        }


@pytest.mark.integracao_local
def test_roteamento_reduz_trabalho_mantem_equivalencia_e_rastreia_metricas(tmp_path: Path) -> None:
    banco_sem = inicializar_banco_de_dados(tmp_path / "sem_cache.sqlite3")
    banco_com = inicializar_banco_de_dados(tmp_path / "com_cache.sqlite3")

    # Execucao sem cache (linha de base)
    agente_sem = _AgenteDocumentalContabilizado()
    orq_sem = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco_sem),
        MemoriaDeLongoPrazoSqlite(banco_sem),
        GerenciadorDeJanelaComPoda(),
        agente_sem,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )
    pergunta = "Qual a interação entre varfarina e ibuprofeno?"
    resposta_sem = orq_sem.conversar("perfil_sintetico_ana", "s1", "t1", pergunta)

    # Execucao com cache N1 + N3 e rastreador
    rastreador = RastreadorDeCache()
    repo_nli = RepositorioDeCacheNliSqlite(banco_com)
    repo_analises = RepositorioDeAnalisesVerificadasSqlite(banco_com)
    estrategia_nli = EstrategiaDeInferenciaComCache(
        InferenciaDeterministica(),
        repo_nli,
        modo="simulado",
        ao_consultar_cache=lambda nivel, status: rastreador.registrar(nivel, status, modo="simulado"),
    )
    agente_com = _AgenteDocumentalContabilizado()
    orq_com = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco_com),
        MemoriaDeLongoPrazoSqlite(banco_com),
        GerenciadorDeJanelaComPoda(),
        agente_com,
        verificador_factual=VerificadorFactualPorInferencia(estrategia_nli),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
        repositorio_de_analises=repo_analises,
        rastreador_de_cache=rastreador,
        modo_de_execucao="simulado",
    )

    # 1a consulta: miss em N3 -> executa agente -> grava N3 e N1
    r1 = orq_com.conversar("perfil_sintetico_ana", "s1", "t1", pergunta)
    assert r1 == resposta_sem
    assert agente_com.chamadas == 1

    # Uma nova pergunta passa novamente pelo agente; apenas o NLI e reutilizado.
    r2 = orq_com.conversar(
        "perfil_sintetico_ana",
        "s2",
        "t1",
        "Qual a interação entre ibuprofeno e varfarina?",
    )
    assert r2 == resposta_sem
    assert agente_com.chamadas == 2

    metricas = rastreador.resumo_de_metricas()
    assert "nivel_3_analise" not in metricas
    assert metricas["nivel_1_nli"]["miss"] == 1
    assert metricas["nivel_1_nli"]["hit"] == 1

    # Nenhum evento de cache expoe texto do usuario ou dados pessoais
    serializado = " ".join(e.model_dump_json() for e in rastreador.eventos)
    assert "varfarina" not in serializado.lower()
    assert "ibuprofeno" not in serializado.lower()

    # Perguntas pessoais ou com outro escopo jamais usam resposta compartilhada.
    orq_com.conversar("perfil_sintetico_carlos", "s3", "t1",
                      "Estou grávida: qual a interação entre varfarina e ibuprofeno?")
    orq_com.conversar("perfil_sintetico_carlos", "s4", "t1",
                      "Quais são as doses seguras na interação entre varfarina e ibuprofeno?")
    assert agente_com.chamadas == 4
    assert repo_analises.contar_entradas() == 0


@pytest.mark.integracao_local
def test_hit_nao_contorna_verificacao_nem_mistura_modos_ou_dados_pessoais(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "seguranca_cache.sqlite3")
    repo_analises = RepositorioDeAnalisesVerificadasSqlite(banco)
    agente = _AgenteDocumentalContabilizado()

    # Grava analise em modo simulado
    orq_simulado = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco),
        MemoriaDeLongoPrazoSqlite(banco),
        GerenciadorDeJanelaComPoda(),
        agente,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
        repositorio_de_analises=repo_analises,
        modo_de_execucao="simulado",
    )
    pergunta = "Qual a interação entre varfarina e ibuprofeno?"
    orq_simulado.conversar("perfil_sintetico_ana", "s1", "t1", pergunta)
    assert agente.chamadas == 1

    # Modo real NAO pode receber hit gravado em modo simulado
    orq_real = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco),
        MemoriaDeLongoPrazoSqlite(banco),
        GerenciadorDeJanelaComPoda(),
        agente,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
        repositorio_de_analises=repo_analises,
        modo_de_execucao="real",
    )
    orq_real.conversar("perfil_sintetico_carlos", "s_real", "t1", pergunta)
    assert agente.chamadas == 2

    # Mesmo com hit em N3, verificacao continua obrigatoria (se verificador reprovar, resposta e bloqueada!)
    class _VerificadorReprovador:
        def verificar(self, resposta, evidencias):
            from fonte.configuracao.contratos_de_dominio import ResultadoDeVerificacaoFactual
            return ResultadoDeVerificacaoFactual(
                aprovado=False,
                classificacao_geral=ClassificacaoFactual.CONTRADICAO,
            )

    orq_reprovador = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco),
        MemoriaDeLongoPrazoSqlite(banco),
        GerenciadorDeJanelaComPoda(),
        agente,
        verificador_factual=_VerificadorReprovador(),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
        repositorio_de_analises=repo_analises,
        modo_de_execucao="simulado",
    )
    # Limpa memoria de Carlos para forcar atalho N3 com verificador reprovador
    resposta_bloqueada = orq_reprovador.conversar(
        "perfil_sintetico_carlos", "s_bloqueio", "t1", pergunta
    )
    assert resposta_bloqueada.startswith("Limitação:")


@pytest.mark.integracao_local
def test_concorrencia_entre_turnos_com_cache_ativo(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "concorrencia_turnos.sqlite3")
    repo_nli = RepositorioDeCacheNliSqlite(banco)
    repo_analises = RepositorioDeAnalisesVerificadasSqlite(banco)
    rastreador = RastreadorDeCache()

    def executar_turno(indice: int) -> str:
        estrategia = EstrategiaDeInferenciaComCache(
            InferenciaDeterministica(),
            repo_nli,
            modo="simulado",
            ao_consultar_cache=lambda nivel, status: rastreador.registrar(nivel, status, modo="simulado"),
        )
        orq = OrquestradorDeConversa(
            RepositorioDeSessoesSqlite(banco),
            MemoriaDeLongoPrazoSqlite(banco),
            GerenciadorDeJanelaComPoda(),
            _AgenteDocumentalContabilizado(),
            verificador_factual=VerificadorFactualPorInferencia(estrategia),
            validador_de_coerencia=ValidadorDeCoerenciaLogica(),
            repositorio_de_analises=repo_analises,
            rastreador_de_cache=rastreador,
            modo_de_execucao="simulado",
        )
        return orq.conversar(
            "perfil_sintetico_ana",
            f"sessao_conc_{indice}",
            "t1",
            "Qual a interação entre varfarina e ibuprofeno?",
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        respostas = list(executor.map(executar_turno, range(6)))

    assert len(set(respostas)) == 1
    assert "sangramento" in respostas[0].lower()


@pytest.mark.integracao_local
def test_nivel_3_permanece_suspenso_e_nao_compartilha_quando_ha_contexto_de_perfil(
    tmp_path: Path,
) -> None:
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    banco = inicializar_banco_de_dados(tmp_path / "isolamento_n3_perfil.sqlite3")
    repo_analises = RepositorioDeAnalisesVerificadasSqlite(banco)
    repo_perfis = RepositorioDePerfisSqlite(banco)
    agente = _AgenteDocumentalContabilizado()

    orq = OrquestradorDeConversa(
        RepositorioDeSessoesSqlite(banco),
        MemoriaDeLongoPrazoSqlite(banco),
        GerenciadorDeJanelaComPoda(),
        agente,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
        repositorio_de_analises=repo_analises,
        repositorio_de_perfis=repo_perfis,
        modo_de_execucao="simulado",
    )
    # Nivel 3 continua desativado por padrao
    assert orq.repositorio_de_analises is None

    # Mesmo se reativado manualmente em teste, presenca de contexto de perfil bloqueia atalho e gravacao
    orq.repositorio_de_analises = repo_analises
    pergunta = "Qual a interação entre varfarina e ibuprofeno?"
    orq.conversar("perfil_sintetico_ana", "s1", "t1", pergunta)
    orq.conversar("perfil_sintetico_carlos", "s2", "t1", pergunta)
    assert agente.chamadas == 2
    assert repo_analises.contar_entradas() == 0
