"""Cache persistente de Nivel 1 para comparacoes NLI isoladas por perfil e modo (T08)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Literal

from fonte.configuracao.contratos_de_dominio import ClassificacaoFactual
from fonte.cache.limite_compartilhado import aplicar_limite_compartilhado

VERSAO_PREPROCESSAMENTO_NLI = "nli-preproc-v1"
RelogioUtc = Callable[[], datetime]


def _agora_utc_padrao() -> datetime:
    return datetime.now(timezone.utc)


def _hash_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def gerar_chave_decisao_nli(
    *,
    identificador_do_perfil: str,
    modo: Literal["real", "simulado"],
    nome_do_modelo: str,
    revisao_do_modelo: str,
    versao_preprocessamento: str,
    premissa: str,
    hipotese: str,
) -> str:
    """Gera chave deterministica SHA-256 sem expor os textos originais."""
    carga = json.dumps(
        {
            "perfil": identificador_do_perfil,
            "modo": modo,
            "modelo": nome_do_modelo,
            "revisao": revisao_do_modelo,
            "preprocessamento": versao_preprocessamento,
            "hash_premissa": _hash_texto(premissa),
            "hash_hipotese": _hash_texto(hipotese),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(carga.encode("utf-8")).hexdigest()


class RepositorioDeCacheNliSqlite:
    """Persiste decisoes NLI validas em SQLite com retencao, transacoes e limite de espaco."""

    def __init__(
        self,
        caminho_do_banco: str | Path,
        *,
        retencao_horas: float = 168.0,
        limite_bytes: int = 500 * 1024 * 1024,
        relogio_utc: RelogioUtc = _agora_utc_padrao,
    ) -> None:
        if retencao_horas <= 0:
            raise ValueError("retencao_horas deve ser positiva.")
        if limite_bytes <= 0:
            raise ValueError("limite_bytes deve ser positivo.")
        self.caminho_do_banco = Path(caminho_do_banco)
        self.caminho_do_banco.parent.mkdir(parents=True, exist_ok=True)
        self.retencao_horas = retencao_horas
        self.limite_bytes = limite_bytes
        self._relogio_utc = relogio_utc
        self._inicializar_tabela()

    def _conectar(self) -> sqlite3.Connection:
        conexao = sqlite3.connect(self.caminho_do_banco, timeout=30.0)
        conexao.execute("PRAGMA busy_timeout = 30000;")
        return conexao

    def _inicializar_tabela(self) -> None:
        with closing(self._conectar()) as conexao, conexao:
            conexao.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache_decisoes_nli (
                    chave TEXT PRIMARY KEY,
                    identificador_do_perfil TEXT NOT NULL,
                    modo TEXT NOT NULL,
                    modelo TEXT NOT NULL,
                    revisao TEXT NOT NULL,
                    versao_preprocessamento TEXT NOT NULL,
                    classificacao TEXT NOT NULL,
                    confianca REAL NOT NULL,
                    criado_em_utc TEXT NOT NULL,
                    expira_em_utc TEXT NOT NULL,
                    ultimo_acesso_em_utc TEXT NOT NULL,
                    tamanho_bytes INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cache_nli_expira
                    ON cache_decisoes_nli (expira_em_utc);
                CREATE INDEX IF NOT EXISTS idx_cache_nli_acesso
                    ON cache_decisoes_nli (ultimo_acesso_em_utc);
                """
            )

    def consultar(
        self,
        *,
        identificador_do_perfil: str,
        modo: Literal["real", "simulado"],
        nome_do_modelo: str,
        revisao_do_modelo: str,
        premissa: str,
        hipotese: str,
        versao_preprocessamento: str = VERSAO_PREPROCESSAMENTO_NLI,
    ) -> tuple[ClassificacaoFactual, float] | None:
        """Retorna `(classificacao, confianca)` se existir entrada valida e nao expirada."""
        chave = gerar_chave_decisao_nli(
            identificador_do_perfil=identificador_do_perfil,
            modo=modo,
            nome_do_modelo=nome_do_modelo,
            revisao_do_modelo=revisao_do_modelo,
            versao_preprocessamento=versao_preprocessamento,
            premissa=premissa,
            hipotese=hipotese,
        )
        agora = self._relogio_utc()
        agora_iso = agora.isoformat()
        with closing(self._conectar()) as conexao, conexao:
            linha = conexao.execute(
                """SELECT classificacao, confianca, expira_em_utc
                   FROM cache_decisoes_nli
                   WHERE chave = ?""",
                (chave,),
            ).fetchone()
            if linha is None:
                return None
            classificacao_str, confianca, expira_iso = linha
            expira_em = datetime.fromisoformat(expira_iso)
            if expira_em <= agora:
                conexao.execute("BEGIN IMMEDIATE")
                conexao.execute("DELETE FROM cache_decisoes_nli WHERE chave = ?", (chave,))
                return None
            if classificacao_str == ClassificacaoFactual.INDISPONIVEL.value:
                return None
            conexao.execute("BEGIN IMMEDIATE")
            conexao.execute(
                "UPDATE cache_decisoes_nli SET ultimo_acesso_em_utc = ? WHERE chave = ?",
                (agora_iso, chave),
            )
            return ClassificacaoFactual(classificacao_str), float(confianca)

    def registrar(
        self,
        *,
        identificador_do_perfil: str,
        modo: Literal["real", "simulado"],
        nome_do_modelo: str,
        revisao_do_modelo: str,
        premissa: str,
        hipotese: str,
        classificacao: ClassificacaoFactual,
        confianca: float,
        versao_preprocessamento: str = VERSAO_PREPROCESSAMENTO_NLI,
    ) -> bool:
        """Persiste decisao NLI valida; ignora falhas tecnicas (`INDISPONIVEL`)."""
        if classificacao == ClassificacaoFactual.INDISPONIVEL:
            return False
        if not 0.0 <= confianca <= 1.0:
            raise ValueError("Confianca fora do intervalo [0.0, 1.0].")

        chave = gerar_chave_decisao_nli(
            identificador_do_perfil=identificador_do_perfil,
            modo=modo,
            nome_do_modelo=nome_do_modelo,
            revisao_do_modelo=revisao_do_modelo,
            versao_preprocessamento=versao_preprocessamento,
            premissa=premissa,
            hipotese=hipotese,
        )
        agora = self._relogio_utc()
        agora_iso = agora.isoformat()
        expira_iso = (agora + timedelta(hours=self.retencao_horas)).isoformat()
        tamanho_bytes = len(
            (
                chave
                + identificador_do_perfil
                + modo
                + nome_do_modelo
                + revisao_do_modelo
                + versao_preprocessamento
                + classificacao.value
                + agora_iso
                + expira_iso
            ).encode("utf-8")
        ) + 64

        with closing(self._conectar()) as conexao, conexao:
            conexao.execute("BEGIN IMMEDIATE")
            conexao.execute(
                """INSERT INTO cache_decisoes_nli (
                       chave, identificador_do_perfil, modo, modelo, revisao,
                       versao_preprocessamento, classificacao, confianca,
                       criado_em_utc, expira_em_utc, ultimo_acesso_em_utc, tamanho_bytes
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(chave) DO UPDATE SET
                       classificacao = excluded.classificacao,
                       confianca = excluded.confianca,
                       expira_em_utc = excluded.expira_em_utc,
                       ultimo_acesso_em_utc = excluded.ultimo_acesso_em_utc,
                       tamanho_bytes = excluded.tamanho_bytes""",
                (
                    chave,
                    identificador_do_perfil,
                    modo,
                    nome_do_modelo,
                    revisao_do_modelo,
                    versao_preprocessamento,
                    classificacao.value,
                    float(confianca),
                    agora_iso,
                    expira_iso,
                    agora_iso,
                    tamanho_bytes,
                ),
            )
            aplicar_limite_compartilhado(conexao, self.limite_bytes, agora_iso)
        return True

    def _aplicar_limite_de_armazenamento(
        self, conexao: sqlite3.Connection, agora_iso: str
    ) -> None:
        total = conexao.execute(
            "SELECT COALESCE(SUM(tamanho_bytes), 0) FROM cache_decisoes_nli"
        ).fetchone()[0]
        if total <= self.limite_bytes:
            return

        # 1. Remove entradas expiradas primeiro
        conexao.execute(
            "DELETE FROM cache_decisoes_nli WHERE expira_em_utc <= ?",
            (agora_iso,),
        )
        total = conexao.execute(
            "SELECT COALESCE(SUM(tamanho_bytes), 0) FROM cache_decisoes_nli"
        ).fetchone()[0]
        if total <= self.limite_bytes:
            return

        # 2. Remove entradas menos recentemente usadas (LRU) ate respeitar o limite
        candidatos = conexao.execute(
            """SELECT chave, tamanho_bytes
               FROM cache_decisoes_nli
               ORDER BY ultimo_acesso_em_utc ASC, criado_em_utc ASC, chave ASC"""
        ).fetchall()
        for chave_antiga, bytes_antigos in candidatos:
            if total <= self.limite_bytes:
                break
            conexao.execute("DELETE FROM cache_decisoes_nli WHERE chave = ?", (chave_antiga,))
            total -= int(bytes_antigos)

    def contar_entradas(self) -> int:
        with closing(self._conectar()) as conexao, conexao:
            return int(conexao.execute("SELECT COUNT(*) FROM cache_decisoes_nli").fetchone()[0])
