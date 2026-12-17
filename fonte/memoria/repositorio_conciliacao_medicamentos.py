"""Repositorio SQLite transacional para conciliacao rastreavel de medicamentos."""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from datetime import date, datetime
from pathlib import Path
from typing import Any

from fonte.configuracao.contratos_de_dominio import (
    DecisaoDeConciliacaoDeMedicamento,
    RegistroDeFonteDeMedicamento,
    SnapshotDeFonteDeMedicamentos,
    StatusDeIdentificacaoDeMedicamento,
    VinculoDeConciliacaoDeMedicamento,
)

METODOS_PROIBIDOS_PARA_APROVACAO_AUTOMATICA: frozenset[str] = frozenset(
    {
        "llm",
        "similaridade",
        "aproximado",
        "nome_exato_sem_identificador",
        "candidato_textual",
    }
)


def normalizar_termo_regulatorio(texto: str) -> str:
    """Normaliza nome ou ingrediente apenas para indexacao/comparacao deterministica."""
    sem_acentos = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return " ".join(sem_acentos.casefold().split())


def registro_ativo(situacao: str, vencimento: str = "") -> bool:
    """Exclui registros inativos, vencidos ou com data preenchida nao interpretavel."""
    if normalizar_termo_regulatorio(situacao) != "ativo":
        return False
    if not vencimento.strip():
        return True
    for formato in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(vencimento.strip(), formato).date() >= date.today()
        except ValueError:
            pass
    return False


def _ativar_snapshot(conexao: sqlite3.Connection, id_snapshot: int) -> None:
    """Invalida identificacoes anteriores na mesma transacao da troca de versao."""
    anterior = conexao.execute(
        "SELECT identificador FROM snapshots_fonte_medicamentos WHERE ativo = 1"
    ).fetchone()
    if anterior is not None and int(anterior[0]) != id_snapshot:
        conexao.execute(
            """INSERT INTO historico_decisoes_conciliacao
               (nome_do_medicamento, status_anterior, status_novo, id_registro_fonte,
                id_snapshot, metodo, decisao, evidencia_json, justificativa)
               SELECT nome_do_medicamento, status_identificacao, 'desatualizado',
                      id_registro_fonte, id_snapshot, 'troca_snapshot',
                      'marcar_desatualizado', evidencia_json,
                      'Snapshot ativo alterado; exige nova revisao.'
               FROM conciliacao_medicamentos_catalogo
               WHERE status_identificacao = 'identificado'"""
        )
        conexao.execute(
            """UPDATE conciliacao_medicamentos_catalogo
               SET status_identificacao = 'desatualizado', metodo = 'troca_snapshot',
                   atualizado_em = CURRENT_TIMESTAMP
               WHERE status_identificacao = 'identificado'"""
        )
    conexao.execute("UPDATE snapshots_fonte_medicamentos SET ativo = 0;")
    conexao.execute(
        "UPDATE snapshots_fonte_medicamentos SET ativo = 1 WHERE identificador = ?;",
        (id_snapshot,),
    )


class RepositorioDeConciliacaoDeMedicamentosSqlite:
    """Persiste snapshots oficiais, registros/ingredientes, vinculos e historico de decisoes."""

    def __init__(self, caminho_do_banco: str | Path, *, conexao: sqlite3.Connection | None = None) -> None:
        self.caminho_do_banco = Path(caminho_do_banco)
        self._conexao_compartilhada = conexao

    def _conexao_de_leitura(self) -> AbstractContextManager[sqlite3.Connection]:
        if self._conexao_compartilhada is not None:
            return nullcontext(self._conexao_compartilhada)
        return closing(self._abrir_conexao(isolation_level=""))

    @contextmanager
    def _transacao_de_escrita(self, *, permitir_cache_spill: bool = True) -> Iterator[sqlite3.Connection]:
        if self._conexao_compartilhada is not None:
            if not self._conexao_compartilhada.in_transaction:
                raise RuntimeError("A conexão compartilhada deve estar em uma transação de escrita.")
            yield self._conexao_compartilhada
            return
        with closing(self._abrir_conexao(isolation_level=None)) as conexao, conexao:
            if not permitir_cache_spill:
                # O SQLite aplica a politica de spill ao iniciar a transacao.
                # Sem spill, o journal de rollback deixa leitores entrarem ate o commit.
                conexao.execute("PRAGMA cache_spill = OFF;")
            conexao.execute("BEGIN IMMEDIATE;")
            yield conexao

    def _abrir_conexao(self, *, isolation_level: str | None = None) -> sqlite3.Connection:
        if not self.caminho_do_banco.is_file():
            raise sqlite3.OperationalError("Banco de dados SQLite nao encontrado.")
        conexao = sqlite3.connect(
            str(self.caminho_do_banco),
            timeout=30.0,
            isolation_level=isolation_level,
        )
        try:
            conexao.execute("PRAGMA foreign_keys = ON;")
            conexao.execute("PRAGMA busy_timeout = 30000;")
        except Exception:
            conexao.close()
            raise
        return conexao

    def registrar_snapshot(
        self,
        *,
        fonte: str,
        versao_ou_data: str,
        sha256_arquivo: str,
        url_origem: str = "",
        quantidade_registros: int = 0,
        ativar: bool = False,
    ) -> SnapshotDeFonteDeMedicamentos:
        """Persiste um snapshot versionado por SHA-256 de forma idempotente."""
        if not fonte.strip() or not versao_ou_data.strip() or not sha256_arquivo.strip():
            raise ValueError("Fonte, versao/data e SHA-256 sao obrigatorios para o snapshot.")

        with closing(self._abrir_conexao(isolation_level=None)) as conexao:
            conexao.execute("BEGIN IMMEDIATE;")
            try:
                existente = conexao.execute(
                    """
                    SELECT identificador, fonte, url_origem, versao_ou_data,
                           sha256_arquivo, quantidade_registros, ativo, importado_em
                    FROM snapshots_fonte_medicamentos
                    WHERE sha256_arquivo = ?;
                    """,
                    (sha256_arquivo.strip(),),
                ).fetchone()

                if existente is None:
                    cursor = conexao.execute(
                        """
                        INSERT INTO snapshots_fonte_medicamentos (
                            fonte, url_origem, versao_ou_data, sha256_arquivo,
                            quantidade_registros, ativo
                        ) VALUES (?, ?, ?, ?, ?, 0);
                        """,
                        (
                            fonte.strip(),
                            url_origem.strip(),
                            versao_ou_data.strip(),
                            sha256_arquivo.strip(),
                            int(quantidade_registros),
                        ),
                    )
                    id_snapshot = int(cursor.lastrowid)
                else:
                    id_snapshot = int(existente[0])
                    if quantidade_registros > 0 and int(existente[5]) != int(quantidade_registros):
                        conexao.execute(
                            "UPDATE snapshots_fonte_medicamentos SET quantidade_registros = ? WHERE identificador = ?;",
                            (int(quantidade_registros), id_snapshot),
                        )

                if ativar:
                    _ativar_snapshot(conexao, id_snapshot)

                linha = conexao.execute(
                    """
                    SELECT identificador, fonte, url_origem, versao_ou_data,
                           sha256_arquivo, quantidade_registros, ativo, importado_em
                    FROM snapshots_fonte_medicamentos
                    WHERE identificador = ?;
                    """,
                    (id_snapshot,),
                ).fetchone()
                conexao.execute("COMMIT;")
            except Exception:
                if conexao.in_transaction:
                    conexao.execute("ROLLBACK;")
                raise

        assert linha is not None
        return SnapshotDeFonteDeMedicamentos(
            identificador=int(linha[0]),
            fonte=str(linha[1]),
            url_origem=str(linha[2]),
            versao_ou_data=str(linha[3]),
            sha256_arquivo=str(linha[4]),
            quantidade_registros=int(linha[5]),
            ativo=bool(linha[6]),
            importado_em=str(linha[7]),
        )

    def obter_snapshot_ativo(self) -> SnapshotDeFonteDeMedicamentos | None:
        """Retorna o snapshot oficial marcado como ativo, se houver."""
        with self._conexao_de_leitura() as conexao:
            linha = conexao.execute(
                """
                SELECT identificador, fonte, url_origem, versao_ou_data,
                       sha256_arquivo, quantidade_registros, ativo, importado_em
                FROM snapshots_fonte_medicamentos
                WHERE ativo = 1
                ORDER BY identificador DESC
                LIMIT 1;
                """
            ).fetchone()
        if linha is None:
            return None
        return SnapshotDeFonteDeMedicamentos(
            identificador=int(linha[0]),
            fonte=str(linha[1]),
            url_origem=str(linha[2]),
            versao_ou_data=str(linha[3]),
            sha256_arquivo=str(linha[4]),
            quantidade_registros=int(linha[5]),
            ativo=bool(linha[6]),
            importado_em=str(linha[7]),
        )

    def inserir_registro_fonte(
        self,
        registro: RegistroDeFonteDeMedicamento,
    ) -> int:
        """Persiste um registro/produto e seus ingredientes normalizados em transacao unica."""
        with closing(self._abrir_conexao(isolation_level=None)) as conexao:
            conexao.execute("BEGIN IMMEDIATE;")
            try:
                id_registro = self._inserir_registro_em_conexao(conexao, registro)
                conexao.execute("COMMIT;")
                return id_registro
            except Exception:
                if conexao.in_transaction:
                    conexao.execute("ROLLBACK;")
                raise

    @staticmethod
    def _inserir_registro_em_conexao(
        conexao: sqlite3.Connection,
        registro: RegistroDeFonteDeMedicamento,
    ) -> int:
        conexao.execute(
            """
            INSERT OR IGNORE INTO registros_fonte_medicamentos (
                id_snapshot,
                fonte,
                numero_registro_produto,
                numero_processo,
                nome_produto,
                nome_produto_normalizado,
                tipo_produto,
                categoria_regulatoria,
                classe_terapeutica,
                empresa_detentora,
                situacao_registro,
                data_vencimento_registro,
                apresentacao
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                registro.id_snapshot,
                registro.fonte,
                registro.numero_registro_produto,
                registro.numero_processo,
                registro.nome_produto,
                registro.nome_produto_normalizado,
                registro.tipo_produto,
                registro.categoria_regulatoria,
                registro.classe_terapeutica,
                registro.empresa_detentora,
                registro.situacao_registro,
                registro.data_vencimento_registro,
                registro.apresentacao,
            ),
        )
        linha = conexao.execute(
            """
            SELECT identificador
            FROM registros_fonte_medicamentos
            WHERE id_snapshot = ?
              AND numero_registro_produto = ?
              AND apresentacao = ?;
            """,
            (
                registro.id_snapshot,
                registro.numero_registro_produto,
                registro.apresentacao,
            ),
        ).fetchone()
        assert linha is not None
        id_registro = int(linha[0])
        for ordem, ingrediente in enumerate(registro.ingredientes):
            ingrediente_limpo = ingrediente.strip()
            if not ingrediente_limpo:
                continue
            conexao.execute(
                """
                INSERT OR IGNORE INTO ingredientes_registro_medicamento (
                    id_registro_fonte,
                    nome_ingrediente,
                    nome_ingrediente_normalizado,
                    ordem
                ) VALUES (?, ?, ?, ?);
                """,
                (
                    id_registro,
                    ingrediente_limpo,
                    normalizar_termo_regulatorio(ingrediente_limpo),
                    ordem,
                ),
            )
        return id_registro

    def registrar_vinculo_e_decisao(
        self,
        *,
        nome_do_medicamento: str,
        status_novo: StatusDeIdentificacaoDeMedicamento,
        metodo: str,
        decisao: str,
        id_registro_fonte: int | None = None,
        id_snapshot: int | None = None,
        fonte: str = "",
        identificador_externo: str = "",
        versao_ou_hash: str = "",
        data_referencia: str = "",
        situacao_regulatoria: str = "",
        evidencia: dict[str, Any] | None = None,
        revisor_humano: str = "",
        justificativa: str = "",
    ) -> VinculoDeConciliacaoDeMedicamento:
        """Atualiza o vinculo vigente e grava evento imutavel no historico de decisoes."""
        nome_limpo = nome_do_medicamento.strip()
        metodo_limpo = metodo.strip()
        decisao_limpa = decisao.strip()
        revisor_limpo = revisor_humano.strip()
        if not nome_limpo or not metodo_limpo or not decisao_limpa:
            raise ValueError("Nome do medicamento, metodo e decisao sao obrigatorios.")

        if status_novo == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO:
            if metodo_limpo not in {"revisao_humana", "identificador_verificavel"}:
                raise ValueError(
                    "Aprovacao automatica por LLM, similaridade ou nome isolado e proibida; "
                    "exige identificador verificavel ou revisao humana qualificada."
                )
            if metodo_limpo == "revisao_humana" and (not revisor_limpo or not justificativa.strip()):
                raise ValueError("Revisao humana exige revisor e justificativa.")
            if id_registro_fonte is None or not identificador_externo.strip():
                raise ValueError(
                    "Status 'identificado' exige registro de fonte e identificador externo verificavel."
                )

        evidencia_serializada = json.dumps(evidencia or {}, ensure_ascii=False, sort_keys=True)

        with self._transacao_de_escrita() as conexao:
            if status_novo == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO:
                registro_atual = conexao.execute(
                    """SELECT r.numero_registro_produto, r.situacao_registro, r.data_vencimento_registro
                       FROM registros_fonte_medicamentos r
                       JOIN snapshots_fonte_medicamentos s ON s.identificador = r.id_snapshot
                       WHERE r.identificador = ? AND r.id_snapshot = ? AND s.ativo = 1""",
                    (id_registro_fonte, id_snapshot),
                ).fetchone()
                if (registro_atual is None
                    or str(registro_atual[0]) != identificador_externo.strip()
                    or not registro_ativo(str(registro_atual[1]), str(registro_atual[2]))):
                    raise ValueError("Registro de identificacao nao pertence ao snapshot ativo ou esta inativo.")
                if metodo_limpo == "identificador_verificavel":
                    quantidade = conexao.execute(
                        "SELECT COUNT(*) FROM registros_fonte_medicamentos WHERE id_snapshot = ? AND numero_registro_produto = ?",
                        (id_snapshot, identificador_externo.strip()),
                    ).fetchone()[0]
                    if quantidade != 1:
                        raise ValueError("Identificador regulatorio nao e unico no snapshot ativo.")
            anterior = conexao.execute(
                """
                SELECT status_identificacao
                FROM conciliacao_medicamentos_catalogo
                WHERE nome_do_medicamento = ?;
                """,
                (nome_limpo,),
            ).fetchone()
            status_anterior = str(anterior[0]) if anterior is not None else ""

            conexao.execute(
                """
                INSERT INTO conciliacao_medicamentos_catalogo (
                    nome_do_medicamento,
                    status_identificacao,
                    id_registro_fonte,
                    id_snapshot,
                    fonte,
                    identificador_externo,
                    versao_ou_hash,
                    data_referencia,
                    situacao_regulatoria,
                    metodo,
                    evidencia_json,
                    revisor_humano,
                    atualizado_em
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(nome_do_medicamento) DO UPDATE SET
                    status_identificacao = excluded.status_identificacao,
                    id_registro_fonte = excluded.id_registro_fonte,
                    id_snapshot = excluded.id_snapshot,
                    fonte = excluded.fonte,
                    identificador_externo = excluded.identificador_externo,
                    versao_ou_hash = excluded.versao_ou_hash,
                    data_referencia = excluded.data_referencia,
                    situacao_regulatoria = excluded.situacao_regulatoria,
                    metodo = excluded.metodo,
                    evidencia_json = excluded.evidencia_json,
                    revisor_humano = excluded.revisor_humano,
                    atualizado_em = CURRENT_TIMESTAMP;
                """,
                (
                    nome_limpo,
                    status_novo.value,
                    id_registro_fonte,
                    id_snapshot,
                    fonte.strip(),
                    identificador_externo.strip(),
                    versao_ou_hash.strip(),
                    data_referencia.strip(),
                    situacao_regulatoria.strip(),
                    metodo_limpo,
                    evidencia_serializada,
                    revisor_limpo,
                ),
            )
            conexao.execute(
                """
                INSERT INTO historico_decisoes_conciliacao (
                    nome_do_medicamento,
                    status_anterior,
                    status_novo,
                    id_registro_fonte,
                    id_snapshot,
                    metodo,
                    decisao,
                    evidencia_json,
                    revisor_humano,
                    justificativa
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    nome_limpo,
                    status_anterior,
                    status_novo.value,
                    id_registro_fonte,
                    id_snapshot,
                    metodo_limpo,
                    decisao_limpa,
                    evidencia_serializada,
                    revisor_limpo,
                    justificativa.strip(),
                ),
            )
            linha = conexao.execute(
                """
                SELECT
                    nome_do_medicamento,
                    status_identificacao,
                    id_registro_fonte,
                    id_snapshot,
                    fonte,
                    identificador_externo,
                    versao_ou_hash,
                    data_referencia,
                    situacao_regulatoria,
                    metodo,
                    evidencia_json,
                    revisor_humano,
                    atualizado_em
                FROM conciliacao_medicamentos_catalogo
                WHERE nome_do_medicamento = ?;
                """,
                (nome_limpo,),
            ).fetchone()

        assert linha is not None
        return self._linha_para_vinculo(linha)

    def obter_vinculo(self, nome_do_medicamento: str) -> VinculoDeConciliacaoDeMedicamento | None:
        """Recupera o vinculo vigente de um nome do catalogo, ou None se ainda sem conciliacao."""
        with self._conexao_de_leitura() as conexao:
            linha = conexao.execute(
                """
                SELECT
                    nome_do_medicamento,
                    status_identificacao,
                    id_registro_fonte,
                    id_snapshot,
                    fonte,
                    identificador_externo,
                    versao_ou_hash,
                    data_referencia,
                    situacao_regulatoria,
                    metodo,
                    evidencia_json,
                    revisor_humano,
                    atualizado_em
                FROM conciliacao_medicamentos_catalogo
                WHERE nome_do_medicamento = ?;
                """,
                (nome_do_medicamento.strip(),),
            ).fetchone()
        return self._linha_para_vinculo(linha) if linha is not None else None

    def listar_vinculos(self) -> list[VinculoDeConciliacaoDeMedicamento]:
        """Lista todos os vinculos persistidos ordenados pelo nome do medicamento."""
        with closing(self._abrir_conexao(isolation_level="")) as conexao:
            linhas = conexao.execute(
                """
                SELECT
                    nome_do_medicamento,
                    status_identificacao,
                    id_registro_fonte,
                    id_snapshot,
                    fonte,
                    identificador_externo,
                    versao_ou_hash,
                    data_referencia,
                    situacao_regulatoria,
                    metodo,
                    evidencia_json,
                    revisor_humano,
                    atualizado_em
                FROM conciliacao_medicamentos_catalogo
                ORDER BY nome_do_medicamento ASC;
                """
            ).fetchall()
        return [self._linha_para_vinculo(linha) for linha in linhas]

    def listar_historico_decisoes(
        self, nome_do_medicamento: str
    ) -> list[DecisaoDeConciliacaoDeMedicamento]:
        """Retorna o historico cronologico de decisoes para auditoria e revogacao."""
        with closing(self._abrir_conexao(isolation_level="")) as conexao:
            linhas = conexao.execute(
                """
                SELECT
                    identificador,
                    nome_do_medicamento,
                    status_anterior,
                    status_novo,
                    id_registro_fonte,
                    id_snapshot,
                    metodo,
                    decisao,
                    evidencia_json,
                    revisor_humano,
                    justificativa,
                    registrado_em
                FROM historico_decisoes_conciliacao
                WHERE nome_do_medicamento = ?
                ORDER BY identificador ASC;
                """,
                (nome_do_medicamento.strip(),),
            ).fetchall()
        return [
            DecisaoDeConciliacaoDeMedicamento(
                identificador=int(linha[0]),
                nome_do_medicamento=str(linha[1]),
                status_anterior=str(linha[2]),
                status_novo=StatusDeIdentificacaoDeMedicamento(str(linha[3])),
                id_registro_fonte=int(linha[4]) if linha[4] is not None else None,
                id_snapshot=int(linha[5]) if linha[5] is not None else None,
                metodo=str(linha[6]),
                decisao=str(linha[7]),
                evidencia_json=str(linha[8]),
                revisor_humano=str(linha[9]),
                justificativa=str(linha[10]),
                registrado_em=str(linha[11]),
            )
            for linha in linhas
        ]

    @staticmethod
    def _linha_para_vinculo(linha: Sequence[Any]) -> VinculoDeConciliacaoDeMedicamento:
        return VinculoDeConciliacaoDeMedicamento(
            nome_do_medicamento=str(linha[0]),
            status_identificacao=StatusDeIdentificacaoDeMedicamento(str(linha[1])),
            id_registro_fonte=int(linha[2]) if linha[2] is not None else None,
            id_snapshot=int(linha[3]) if linha[3] is not None else None,
            fonte=str(linha[4]),
            identificador_externo=str(linha[5]),
            versao_ou_hash=str(linha[6]),
            data_referencia=str(linha[7]),
            situacao_regulatoria=str(linha[8]),
            metodo=str(linha[9]),
            evidencia_json=str(linha[10]),
            revisor_humano=str(linha[11]),
            atualizado_em=str(linha[12]),
        )
