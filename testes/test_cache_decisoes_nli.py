"""Testes unitarios e de integracao para cache de Nivel 1 (decisoes NLI — T08)."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fonte.cache import RepositorioDeCacheNliSqlite
from fonte.configuracao.contratos_de_dominio import (
    ClassificacaoFactual,
    EvidenciaDocumental,
    MensagemDaConversa,
    OrigemDaEvidencia,
    PapelDaMensagem,
)
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.verificacao.verificador_factual import (
    EstrategiaDeInferenciaComCache,
    VerificadorFactualPorInferencia,
)
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados


class _EstrategiaContabilizada:
    def __init__(
        self,
        *,
        nome: str = "modelo-nli-teste",
        revisao: str = "rev-1",
        classificacao: ClassificacaoFactual = ClassificacaoFactual.SUSTENTACAO,
        confianca: float = 0.80,
        falhar: bool = False,
    ) -> None:
        self.nome = nome
        self.revisao = revisao
        self.classificacao = classificacao
        self.confianca = confianca
        self.falhar = falhar
        self.chamadas = 0

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        self.chamadas += 1
        if self.falhar:
            raise RuntimeError("falha simulada no modelo NLI")
        return self.classificacao, self.confianca


def _evidencia(texto: str) -> EvidenciaDocumental:
    return EvidenciaDocumental(
        identificador="ev-1",
        referencia="Bula varfarina",
        trecho_ou_dado=texto,
        origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
    )


@pytest.mark.integracao_local
def test_hit_miss_reaplicacao_de_limiar_e_privacidade(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "nli_cache.sqlite3")
    repo = RepositorioDeCacheNliSqlite(banco)
    base = _EstrategiaContabilizada(confianca=0.80)
    eventos_cache: list[tuple[str, str]] = []
    estrategia = EstrategiaDeInferenciaComCache(
        base,
        repo,
        modo="simulado",
        ao_consultar_cache=lambda nivel, status: eventos_cache.append((nivel, status)),
    )

    verificador_075 = VerificadorFactualPorInferencia(estrategia, limiar=0.75)
    premissa = "A varfarina aumenta o risco de sangramento."
    hipotese = "A varfarina aumenta o risco de sangramento (CPF 123.456.789-00)."

    r1 = verificador_075.verificar(hipotese, [_evidencia(premissa)], identificador_do_perfil="ana")
    assert r1.aprovado is True
    assert base.chamadas == 1

    # Segunda chamada identica -> hit sem chamar modelo novamente
    r2 = verificador_075.verificar(hipotese, [_evidencia(premissa)], identificador_do_perfil="ana")
    assert r2.aprovado is True
    assert base.chamadas == 1
    assert eventos_cache == [("nivel_1_nli", "miss"), ("nivel_1_nli", "hit")]

    # Mudanca de limiar reaplica criterio sobre o valor em cache sem nova inferencia
    verificador_090 = VerificadorFactualPorInferencia(estrategia, limiar=0.90)
    r3 = verificador_090.verificar(hipotese, [_evidencia(premissa)], identificador_do_perfil="ana")
    assert r3.aprovado is False
    assert r3.classificacao_geral == ClassificacaoFactual.NEUTRALIDADE
    assert base.chamadas == 1

    # Privacidade: textos brutos nunca sao persistidos na tabela de cache
    with sqlite3.connect(banco) as conexao:
        conteudo_bruto = str(conexao.execute("SELECT * FROM cache_decisoes_nli").fetchall())
    assert "123.456.789-00" not in conteudo_bruto
    assert "varfarina" not in conteudo_bruto.lower()


@pytest.mark.integracao_local
def test_isolamento_por_perfil_modo_modelo_revisao_e_expiracao(tmp_path: Path) -> None:
    instante = {"agora": datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)}
    repo = RepositorioDeCacheNliSqlite(
        tmp_path / "isolamento.sqlite3",
        retencao_horas=24.0,
        relogio_utc=lambda: instante["agora"],
    )
    base = _EstrategiaContabilizada(nome="m1", revisao="r1", confianca=0.95)
    cache_simulado = EstrategiaDeInferenciaComCache(base, repo, modo="simulado")

    assert cache_simulado.classificar_com_perfil("P", "H", "perfil_ana") == (
        ClassificacaoFactual.SUSTENTACAO,
        0.95,
    )
    assert base.chamadas == 1

    # Outro perfil -> miss (isolamento de privacidade)
    cache_simulado.classificar_com_perfil("P", "H", "perfil_carlos")
    assert base.chamadas == 2

    # Outro modo -> miss (nao mistura simulado e real)
    cache_real = EstrategiaDeInferenciaComCache(base, repo, modo="real")
    cache_real.classificar_com_perfil("P", "H", "perfil_ana")
    assert base.chamadas == 3

    # Mudanca de revisao ou modelo -> miss
    base_rev2 = _EstrategiaContabilizada(nome="m1", revisao="r2", confianca=0.95)
    cache_rev2 = EstrategiaDeInferenciaComCache(base_rev2, repo, modo="simulado")
    cache_rev2.classificar_com_perfil("P", "H", "perfil_ana")
    assert base_rev2.chamadas == 1

    # Mudanca de premissa -> miss
    cache_simulado.classificar_com_perfil("P alterada", "H", "perfil_ana")
    assert base.chamadas == 4

    # Expiracao apos 25 horas -> miss e recalculo
    instante["agora"] = instante["agora"] + timedelta(hours=25)
    cache_simulado.classificar_com_perfil("P", "H", "perfil_ana")
    assert base.chamadas == 5


@pytest.mark.integracao_local
def test_cache_nli_isola_decisoes_por_versao_de_preprocessamento(tmp_path: Path) -> None:
    repo = RepositorioDeCacheNliSqlite(tmp_path / "versoes.sqlite3")
    base_antiga = _EstrategiaContabilizada(classificacao=ClassificacaoFactual.NEUTRALIDADE)
    cache_antigo = EstrategiaDeInferenciaComCache(
        base_antiga, repo, modo="simulado", versao_preprocessamento="nli-preproc-v1",
    )
    assert cache_antigo.classificar("Premissa.", "Hipótese.") == (ClassificacaoFactual.NEUTRALIDADE, 0.80)
    assert repo.contar_entradas() == 1

    base_atual = _EstrategiaContabilizada()
    eventos_cache: list[tuple[str, str]] = []
    cache_atual = EstrategiaDeInferenciaComCache(
        base_atual, repo, modo="simulado",
        ao_consultar_cache=lambda nivel, status: eventos_cache.append((nivel, status)),
    )

    assert cache_atual.versao_preprocessamento == "nli-preproc-v3"
    assert cache_atual.classificar("Premissa.", "Hipótese.") == (ClassificacaoFactual.SUSTENTACAO, 0.80)
    assert eventos_cache == [("nivel_1_nli", "miss")]
    assert base_atual.chamadas == 1
    assert repo.contar_entradas() == 2


@pytest.mark.integracao_local
def test_nunca_armazena_falhas_tecnicas_ou_indisponivel(tmp_path: Path) -> None:
    repo = RepositorioDeCacheNliSqlite(tmp_path / "erros.sqlite3")
    base_falha = _EstrategiaContabilizada(falhar=True)
    estrategia_falha = EstrategiaDeInferenciaComCache(base_falha, repo, modo="real")

    with pytest.raises(RuntimeError, match="falha simulada"):
        estrategia_falha.classificar_com_perfil("P", "H", "ana")
    assert repo.contar_entradas() == 0

    base_indisp = _EstrategiaContabilizada(classificacao=ClassificacaoFactual.INDISPONIVEL)
    estrategia_indisp = EstrategiaDeInferenciaComCache(base_indisp, repo, modo="real")
    estrategia_indisp.classificar_com_perfil("P", "H", "ana")
    assert repo.contar_entradas() == 0


@pytest.mark.integracao_local
def test_concorrencia_e_limite_de_armazenamento_preservam_sessoes(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "concorrencia.sqlite3")
    sessoes = RepositorioDeSessoesSqlite(banco)
    sessoes.registrar_turno(
        "perfil_sintetico_ana",
        "streamlit:simulado:sessao_intacta",
        "t1",
        [
            MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="Pergunta"),
            MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo="Resposta"),
        ],
    )

    instante = {"agora": datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)}
    # Limite pequeno para forcar limpeza apenas da tabela de cache
    repo = RepositorioDeCacheNliSqlite(
        banco,
        retencao_horas=24.0,
        limite_bytes=600,
        relogio_utc=lambda: instante["agora"],
    )

    def gravar(indice: int) -> None:
        repo.registrar(
            identificador_do_perfil="perfil_sintetico_ana",
            modo="simulado",
            nome_do_modelo="m1",
            revisao_do_modelo="r1",
            premissa=f"Premissa {indice}",
            hipotese=f"Hipotese {indice}",
            classificacao=ClassificacaoFactual.SUSTENTACAO,
            confianca=0.9,
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(gravar, range(12)))

    assert repo.contar_entradas() < 12
    # Sessoes e dados de origem permanecem 100% preservados
    assert len(sessoes.listar_mensagens("perfil_sintetico_ana", "streamlit:simulado:sessao_intacta")) == 2



@pytest.mark.unitario
def test_versao_preprocessamento_nli_v3_invalida_entradas_v2(tmp_path) -> None:
    from fonte.cache.cache_decisoes_nli import VERSAO_PREPROCESSAMENTO_NLI, RepositorioDeCacheNliSqlite

    assert VERSAO_PREPROCESSAMENTO_NLI == "nli-preproc-v3"
    caminho = tmp_path / "cache_nli_v3.sqlite3"
    inicializar_banco_de_dados(caminho)
    repo = RepositorioDeCacheNliSqlite(caminho)
    repo.registrar(
        identificador_do_perfil="perfil-1",
        modo="real",
        nome_do_modelo="modelo",
        revisao_do_modelo="rev",
        premissa="Premissa longa.",
        hipotese="Hipotese.",
        classificacao=ClassificacaoFactual.NEUTRALIDADE,
        confianca=0.99,
        versao_preprocessamento="nli-preproc-v2",
    )
    assert repo.consultar(
        identificador_do_perfil="perfil-1",
        modo="real",
        nome_do_modelo="modelo",
        revisao_do_modelo="rev",
        premissa="Premissa longa.",
        hipotese="Hipotese.",
    ) is None


@pytest.mark.integracao_local
def test_compatibilidade_byte_a_byte_da_chave_legada_real_e_isolamento_simulado(tmp_path: Path) -> None:
    import hashlib
    import json
    from fonte.cache.cache_decisoes_nli import VERSAO_PREPROCESSAMENTO_NLI, gerar_chave_decisao_nli

    perfil = "perfil_clínico_ana"
    modelo = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    revisao = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
    premissa = "A varfarina aumenta o risco de sangramento em associação com AINEs."
    hipotese = "Não há risco de sangramento com varfarina."

    carga_legada = json.dumps(
        {
            "perfil": perfil,
            "modo": "real",
            "modelo": modelo,
            "revisao": revisao,
            "preprocessamento": VERSAO_PREPROCESSAMENTO_NLI,
            "hash_premissa": hashlib.sha256(premissa.encode("utf-8")).hexdigest(),
            "hash_hipotese": hashlib.sha256(hipotese.encode("utf-8")).hexdigest(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    chave_legada = hashlib.sha256(carga_legada.encode("utf-8")).hexdigest()
    chave_atual = gerar_chave_decisao_nli(
        identificador_do_perfil=perfil,
        modo="real",
        nome_do_modelo=modelo,
        revisao_do_modelo=revisao,
        versao_preprocessamento=VERSAO_PREPROCESSAMENTO_NLI,
        premissa=premissa,
        hipotese=hipotese,
    )
    assert chave_atual == chave_legada

    banco = inicializar_banco_de_dados(tmp_path / "legado_nli.sqlite3")
    repo = RepositorioDeCacheNliSqlite(banco)
    agora = datetime.now(timezone.utc)
    expira = agora + timedelta(hours=24)
    with sqlite3.connect(banco) as conexao:
        conexao.execute(
            """INSERT INTO cache_decisoes_nli (
                   chave, identificador_do_perfil, modo, modelo, revisao,
                   versao_preprocessamento, classificacao, confianca,
                   criado_em_utc, expira_em_utc, ultimo_acesso_em_utc, tamanho_bytes
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                chave_legada,
                perfil,
                "real",
                modelo,
                revisao,
                VERSAO_PREPROCESSAMENTO_NLI,
                ClassificacaoFactual.CONTRADICAO.value,
                0.97,
                agora.isoformat(),
                expira.isoformat(),
                agora.isoformat(),
                256,
            ),
        )

    assert repo.consultar(
        identificador_do_perfil=perfil,
        modo="real",
        nome_do_modelo=modelo,
        revisao_do_modelo=revisao,
        premissa=premissa,
        hipotese=hipotese,
    ) == (ClassificacaoFactual.CONTRADICAO, 0.97)
    assert repo.consultar(
        identificador_do_perfil=perfil,
        modo="simulado",
        nome_do_modelo=modelo,
        revisao_do_modelo=revisao,
        premissa=premissa,
        hipotese=hipotese,
    ) is None
    assert repo.consultar(
        identificador_do_perfil=perfil,
        modo="real",
        nome_do_modelo=modelo,
        revisao_do_modelo="outra-revisao",
        premissa=premissa,
        hipotese=hipotese,
    ) is None
