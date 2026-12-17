"""Importacao offline de snapshot Anvisa e conciliacao deterministica de medicamentos."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fonte.configuracao.contratos_de_dominio import (
    RegistroDeFonteDeMedicamento,
    SnapshotDeFonteDeMedicamentos,
    StatusDeIdentificacaoDeMedicamento,
    VinculoDeConciliacaoDeMedicamento,
)
from fonte.memoria.repositorio_conciliacao_medicamentos import (
    RepositorioDeConciliacaoDeMedicamentosSqlite,
    _ativar_snapshot,
    normalizar_termo_regulatorio,
    registro_ativo,
)

FONTE_OFICIAL_ANVISA = "anvisa_dados_abertos"
URL_OFICIAL_ANVISA_CSV = "https://dados.anvisa.gov.br/dados/DADOS_ABERTOS_MEDICAMENTOS.csv"
COLUNAS_OBRIGATORIAS_ANVISA: frozenset[str] = frozenset(
    {
        "TIPO_PRODUTO",
        "NOME_PRODUTO",
        "NUMERO_REGISTRO_PRODUTO",
        "SITUACAO_REGISTRO",
        "PRINCIPIO_ATIVO",
    }
)
_SEPARADOR_INGREDIENTES = re.compile(r"\s*(?:,|;|\+)\s*")
_SITUACOES_REGULATORIAS_EM_CONFLITO = ("Ativo", "Inativo")
_SITUACAO_REGULATORIA_CONFLITANTE = " / ".join(_SITUACOES_REGULATORIAS_EM_CONFLITO)


class ErroDeSnapshotDeMedicamentos(RuntimeError):
    """Erro explicito na validacao ou importacao offline de snapshot de fonte oficial."""


@dataclass(frozen=True)
class ResultadoDaImportacaoDeSnapshot:
    """Resumo rastreavel da importacao offline de um snapshot oficial."""

    snapshot: SnapshotDeFonteDeMedicamentos
    registros_importados: int
    linhas_ignoradas_incompletas: int
    linhas_fora_do_recorte: int
    conciliacao: ResultadoDaConciliacaoDeCatalogo
    snapshot_ja_existente: bool = False


@dataclass(frozen=True)
class ResultadoDaConciliacaoDeCatalogo:
    """Resumo deterministico da conciliacao dos nomes do catalogo com o snapshot ativo."""

    id_snapshot: int
    versao_ou_data: str
    sha256_arquivo: str
    contagem_por_status: dict[str, int] = field(default_factory=dict)
    total_processado: int = 0


def calcular_sha256_arquivo(caminho: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em blocos."""
    digest = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(65536), b""):
            digest.update(bloco)
    return digest.hexdigest()



def _extrair_ingredientes(texto_principio_ativo: str) -> list[str]:
    if not texto_principio_ativo or not texto_principio_ativo.strip():
        return []
    ingredientes: list[str] = []
    vistos: set[str] = set()
    for parte in _SEPARADOR_INGREDIENTES.split(texto_principio_ativo.strip()):
        limpo = parte.strip()
        if not limpo:
            continue
        chave = normalizar_termo_regulatorio(limpo)
        if chave and chave not in vistos:
            vistos.add(chave)
            ingredientes.append(limpo)
    return ingredientes


def _ler_linhas_csv_anvisa(
    caminho_csv: Path,
    conteudo_bruto: bytes | None = None,
) -> tuple[list[RegistroDeFonteDeMedicamento], int, int]:
    """Le e valida um CSV no formato DADOS_ABERTOS_MEDICAMENTOS.csv sem acessar rede."""
    if not caminho_csv.is_file():
        raise ErroDeSnapshotDeMedicamentos(f"Arquivo de snapshot nao encontrado: {caminho_csv}")

    if conteudo_bruto is None:
        conteudo_bruto = caminho_csv.read_bytes()
    if not conteudo_bruto.strip():
        raise ErroDeSnapshotDeMedicamentos("Arquivo de snapshot esta vazio.")

    try:
        texto = conteudo_bruto.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = conteudo_bruto.decode("latin-1")

    leitor = csv.DictReader(texto.splitlines(), delimiter=";")
    if not leitor.fieldnames:
        raise ErroDeSnapshotDeMedicamentos("Cabecalho CSV ausente ou invalido no snapshot.")

    colunas_presentes = {str(c).strip() for c in leitor.fieldnames if c is not None}
    faltantes = sorted(COLUNAS_OBRIGATORIAS_ANVISA - colunas_presentes)
    if faltantes:
        raise ErroDeSnapshotDeMedicamentos(
            f"Colunas obrigatorias ausentes no snapshot oficial: {', '.join(faltantes)}."
        )

    ignoradas_incompletas = 0
    fora_do_recorte = 0
    registros_por_chave: dict[tuple[str, str], RegistroDeFonteDeMedicamento] = {}

    for linha in leitor:
        tipo = str(linha.get("TIPO_PRODUTO") or "").strip()
        if normalizar_termo_regulatorio(tipo) != "medicamento":
            fora_do_recorte += 1
            continue

        nome_produto = str(linha.get("NOME_PRODUTO") or "").strip()
        numero_registro = str(linha.get("NUMERO_REGISTRO_PRODUTO") or "").strip()
        if not nome_produto or not numero_registro:
            ignoradas_incompletas += 1
            continue

        registro = RegistroDeFonteDeMedicamento(
                id_snapshot=0,  # preenchido na transacao de importacao
                fonte=FONTE_OFICIAL_ANVISA,
                numero_registro_produto=numero_registro,
                numero_processo=str(linha.get("NUMERO_PROCESSO") or "").strip(),
                nome_produto=nome_produto,
                nome_produto_normalizado=normalizar_termo_regulatorio(nome_produto),
                tipo_produto=tipo,
                categoria_regulatoria=str(linha.get("CATEGORIA_REGULATORIA") or "").strip(),
                classe_terapeutica=str(linha.get("CLASSE_TERAPEUTICA") or "").strip(),
                empresa_detentora=str(linha.get("EMPRESA_DETENTORA_REGISTRO") or "").strip(),
                situacao_registro=str(linha.get("SITUACAO_REGISTRO") or "").strip(),
                data_vencimento_registro=str(linha.get("DATA_VENCIMENTO_REGISTRO") or "").strip(),
                apresentacao=str(linha.get("APRESENTACAO") or "").strip(),
                ingredientes=_extrair_ingredientes(str(linha.get("PRINCIPIO_ATIVO") or "")),
            )
        chave = (registro.numero_registro_produto, registro.apresentacao)
        anterior = registros_por_chave.get(chave)
        if anterior == registro:
            continue
        if anterior is not None:
            # O CSV oficial repete a mesma chave com Ativo e Inativo. Mantem
            # ambas as situacoes na mesma linha sem declarar o registro ativo.
            if (
                registro.situacao_registro in _SITUACOES_REGULATORIAS_EM_CONFLITO
                and anterior.situacao_registro in (
                    *_SITUACOES_REGULATORIAS_EM_CONFLITO, _SITUACAO_REGULATORIA_CONFLITANTE,
                )
                and anterior.model_copy(update={"situacao_registro": registro.situacao_registro}) == registro
            ):
                registros_por_chave[chave] = anterior.model_copy(
                    update={"situacao_registro": _SITUACAO_REGULATORIA_CONFLITANTE},
                )
                continue
            raise ErroDeSnapshotDeMedicamentos(
                "Snapshot contem registros conflitantes para o mesmo numero e apresentacao."
            )
        registros_por_chave[chave] = registro

    if not registros_por_chave:
        raise ErroDeSnapshotDeMedicamentos(
            "Snapshot nao contem nenhum registro valido de medicamento apos filtragem."
        )

    return list(registros_por_chave.values()), ignoradas_incompletas, fora_do_recorte


def importar_snapshot_anvisa_csv(
    caminho_do_banco: str | Path,
    caminho_csv: str | Path,
    *,
    versao_ou_data: str | None = None,
    sha256_esperado: str | None = None,
    url_origem: str = URL_OFICIAL_ANVISA_CSV,
    fonte: str = FONTE_OFICIAL_ANVISA,
    identificadores_verificados: Mapping[str, str] | None = None,
    _apos_registros: Callable[[sqlite3.Connection], None] | None = None,
) -> ResultadoDaImportacaoDeSnapshot:
    """Importa um snapshot CSV autorizado de forma offline, versionada e atomica."""
    caminho_arquivo = Path(caminho_csv)
    if not caminho_arquivo.is_file():
        raise ErroDeSnapshotDeMedicamentos(f"Arquivo de snapshot nao encontrado: {caminho_arquivo}")

    conteudo_bruto = caminho_arquivo.read_bytes()
    sha256_real = hashlib.sha256(conteudo_bruto).hexdigest()
    if sha256_esperado is not None and sha256_esperado.strip().casefold() != sha256_real.casefold():
        raise ErroDeSnapshotDeMedicamentos(
            "Falha de integridade SHA-256 do snapshot oficial: hash divergente do esperado."
        )

    registros, ignoradas_incompletas, fora_do_recorte = _ler_linhas_csv_anvisa(caminho_arquivo, conteudo_bruto)
    versao_efetiva = (
        versao_ou_data.strip()
        if isinstance(versao_ou_data, str) and versao_ou_data.strip()
        else datetime.fromtimestamp(caminho_arquivo.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    )

    repositorio = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_do_banco)
    # A transacao de escrita e a area de preparacao. Leitores externos continuam
    # vendo o snapshot com seus vinculos anteriores ate o commit conjunto.
    with repositorio._transacao_de_escrita(permitir_cache_spill=False) as conexao:
        preparacao = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_do_banco, conexao=conexao)
        existente = conexao.execute(
            "SELECT identificador FROM snapshots_fonte_medicamentos WHERE sha256_arquivo = ?",
            (sha256_real,),
        ).fetchone()
        if existente is not None:
            id_snapshot = int(existente[0])
        else:
            cursor = conexao.execute(
                """
                INSERT INTO snapshots_fonte_medicamentos (
                    fonte, url_origem, versao_ou_data, sha256_arquivo, quantidade_registros, ativo
                ) VALUES (?, ?, ?, ?, ?, 0)
                """,
                (fonte.strip(), url_origem.strip(), versao_efetiva, sha256_real, len(registros)),
            )
            id_snapshot = int(cursor.lastrowid)
            for registro in registros:
                preparacao._inserir_registro_em_conexao(
                    conexao, registro.model_copy(update={"id_snapshot": id_snapshot}),
                )
            if _apos_registros is not None:
                _apos_registros(conexao)

        _ativar_snapshot(conexao, id_snapshot)
        conciliacao = _conciliar_catalogo(preparacao, identificadores_verificados, em_publicacao=True)
        incompleto = conexao.execute(
            """
            SELECT 1 FROM catalogo_de_medicamentos_para_perfis c
            LEFT JOIN conciliacao_medicamentos_catalogo v
                ON v.nome_do_medicamento = c.nome_do_medicamento
            WHERE v.id_snapshot IS NOT ?
               OR v.status_identificacao NOT IN ('identificado', 'pendente', 'ambiguo', 'sem_correspondencia')
            LIMIT 1
            """,
            (id_snapshot,),
        ).fetchone()
        if incompleto is not None:
            raise ErroDeSnapshotDeMedicamentos("Conciliacao incompleta para o novo snapshot.")
        if conexao.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ErroDeSnapshotDeMedicamentos("Violacao de integridade referencial na publicacao.")
        snapshot = preparacao.obter_snapshot_ativo()
        assert snapshot is not None

    return ResultadoDaImportacaoDeSnapshot(
        snapshot=snapshot,
        registros_importados=snapshot.quantidade_registros,
        linhas_ignoradas_incompletas=ignoradas_incompletas,
        linhas_fora_do_recorte=fora_do_recorte,
        conciliacao=conciliacao,
        snapshot_ja_existente=existente is not None,
    )


def _registro_esta_ativo(situacao_registro: str, vencimento: str = "") -> bool:
    return registro_ativo(situacao_registro, vencimento)


def _carregar_ingredientes_por_registro(
    conexao: sqlite3.Connection, id_snapshot: int
) -> dict[int, list[str]]:
    linhas = conexao.execute(
        """
        SELECT i.id_registro_fonte, i.nome_ingrediente
        FROM ingredientes_registro_medicamento AS i
        JOIN registros_fonte_medicamentos AS r
            ON r.identificador = i.id_registro_fonte
        WHERE r.id_snapshot = ?
        ORDER BY i.id_registro_fonte ASC, i.ordem ASC, i.identificador ASC;
        """,
        (id_snapshot,),
    ).fetchall()
    mapa: dict[int, list[str]] = {}
    for id_reg, nome in linhas:
        mapa.setdefault(int(id_reg), []).append(str(nome))
    return mapa


def _resumir_candidato(
    linha_registro: tuple[Any, ...], ingredientes_por_registro: dict[int, list[str]]
) -> dict[str, Any]:
    id_reg = int(linha_registro[0])
    candidato = {
        "id_registro_fonte": id_reg,
        "numero_registro_produto": str(linha_registro[1]),
        "nome_produto": str(linha_registro[2]),
        "categoria_regulatoria": str(linha_registro[3]),
        "situacao_registro": str(linha_registro[4]),
        "apresentacao": str(linha_registro[5]),
        "ingredientes": ingredientes_por_registro.get(id_reg, []),
    }
    if candidato["situacao_registro"] == _SITUACAO_REGULATORIA_CONFLITANTE:
        candidato["situacoes_registro_em_conflito"] = list(_SITUACOES_REGULATORIAS_EM_CONFLITO)
    return candidato


def conciliar_catalogo_com_snapshot_ativo(
    caminho_do_banco: str | Path,
    *,
    identificadores_verificados: Mapping[str, str] | None = None,
) -> ResultadoDaConciliacaoDeCatalogo:
    """Concilia nomes do catalogo de selecao com o snapshot ativo usando regras deterministicas.

    Regras:
    - Correspondencia automatica (`identificado`) exige `identificador_verificado`
      (`NUMERO_REGISTRO_PRODUTO`) com registro unico e ativo no snapshot.
    - Correspondencia apenas por nome (mesmo exato) NUNCA aprova automaticamente:
      gera `pendente` (1 candidato unico para revisao humana) ou `ambiguo` (multiplos registros,
      apresentacoes ou ingredientes distintos).
    - Um identificador explicito cujo registro esta inativo ou vencido gera `desatualizado`.
    """
    repositorio = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_do_banco)
    with repositorio._transacao_de_escrita() as conexao:
        return _conciliar_catalogo(
            RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_do_banco, conexao=conexao),
            identificadores_verificados,
        )


def _conciliar_catalogo(
    repositorio: RepositorioDeConciliacaoDeMedicamentosSqlite,
    identificadores_verificados: Mapping[str, str] | None,
    *,
    em_publicacao: bool = False,
) -> ResultadoDaConciliacaoDeCatalogo:
    snapshot = repositorio.obter_snapshot_ativo()
    if snapshot is None or snapshot.identificador is None:
        raise ErroDeSnapshotDeMedicamentos(
            "Nenhum snapshot oficial ativo encontrado no banco para conciliacao."
        )
    id_snapshot = snapshot.identificador
    mapa_ids_verificados = {
        k.strip(): v.strip()
        for k, v in (identificadores_verificados or {}).items()
        if k and k.strip() and v and v.strip()
    }

    with repositorio._conexao_de_leitura() as conexao:
        nomes_catalogo = [
            str(r[0])
            for r in conexao.execute(
                """
                SELECT nome_do_medicamento
                FROM catalogo_de_medicamentos_para_perfis
                ORDER BY nome_do_medicamento ASC;
                """
            ).fetchall()
        ]
        registros_snapshot = conexao.execute(
            """
            SELECT
                identificador,
                numero_registro_produto,
                nome_produto,
                categoria_regulatoria,
                situacao_registro,
                apresentacao,
                nome_produto_normalizado,
                data_vencimento_registro
            FROM registros_fonte_medicamentos
            WHERE id_snapshot = ?
            ORDER BY identificador ASC;
            """,
            (id_snapshot,),
        ).fetchall()
        ingredientes_por_registro = _carregar_ingredientes_por_registro(conexao, id_snapshot)

    por_numero_registro: dict[str, list[tuple[Any, ...]]] = {}
    por_nome_normalizado: dict[str, list[tuple[Any, ...]]] = {}
    for linha in registros_snapshot:
        por_numero_registro.setdefault(str(linha[1]), []).append(linha)
        por_nome_normalizado.setdefault(str(linha[6]), []).append(linha)

    contagem: dict[str, int] = {}
    for nome_catalogo in nomes_catalogo:
        vinculo_atual = repositorio.obter_vinculo(nome_catalogo)

        # Uma revogacao continua pendente de revisao, inclusive na nova versao.
        if vinculo_atual is not None and vinculo_atual.metodo == "revogacao":
            if vinculo_atual.id_snapshot != id_snapshot:
                repositorio.registrar_vinculo_e_decisao(
                    nome_do_medicamento=nome_catalogo,
                    status_novo=StatusDeIdentificacaoDeMedicamento.PENDENTE,
                    metodo="revogacao",
                    decisao="manter_revogacao",
                    id_snapshot=id_snapshot,
                    fonte=snapshot.fonte,
                    versao_ou_hash=snapshot.sha256_arquivo,
                    data_referencia=snapshot.versao_ou_data,
                    evidencia={"motivo": "Revogacao anterior exige nova revisao humana."},
                    revisor_humano=vinculo_atual.revisor_humano,
                )
            contagem["pendente"] = contagem.get("pendente", 0) + 1
            continue
        if (
            vinculo_atual is not None
            and vinculo_atual.id_snapshot == id_snapshot
            and vinculo_atual.metodo in {"candidato_textual", "identificador_verificavel"}
            and nome_catalogo not in mapa_ids_verificados
            and vinculo_atual.status_identificacao != StatusDeIdentificacaoDeMedicamento.DESATUALIZADO
        ):
            status = vinculo_atual.status_identificacao.value
            contagem[status] = contagem.get(status, 0) + 1
            continue

        # 1. Reavaliacao de item ja identificado quando o snapshot ativo mudou
        if (
            vinculo_atual is not None
            and vinculo_atual.status_identificacao == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO
        ):
            if vinculo_atual.id_snapshot == id_snapshot:
                contagem[vinculo_atual.status_identificacao.value] = (
                    contagem.get(vinculo_atual.status_identificacao.value, 0) + 1
                )
                continue

            # Inclui bancos anteriores a invalidacao atomica: mudanca de versao
            # requer revisao e nunca revalida apenas pelo numero de registro.
            vinculo_atual = repositorio.registrar_vinculo_e_decisao(
                nome_do_medicamento=nome_catalogo,
                status_novo=StatusDeIdentificacaoDeMedicamento.DESATUALIZADO,
                metodo="troca_snapshot",
                decisao="marcar_desatualizado",
                id_registro_fonte=vinculo_atual.id_registro_fonte,
                id_snapshot=vinculo_atual.id_snapshot,
                fonte=vinculo_atual.fonte,
                identificador_externo=vinculo_atual.identificador_externo,
                versao_ou_hash=vinculo_atual.versao_ou_hash,
                data_referencia=vinculo_atual.data_referencia,
                situacao_regulatoria=vinculo_atual.situacao_regulatoria,
                evidencia={"motivo": "Snapshot alterado; exige nova revisao."},
                revisor_humano=vinculo_atual.revisor_humano,
                justificativa="Snapshot alterado; exige nova revisao.",
            )
            if not em_publicacao:
                status = vinculo_atual.status_identificacao.value
                contagem[status] = contagem.get(status, 0) + 1
                continue

        # 2. Correspondencia deterministica por identificador verificavel explicito
        id_verificado = mapa_ids_verificados.get(nome_catalogo)
        if id_verificado and not (vinculo_atual is not None and vinculo_atual.metodo == "troca_snapshot"):
            encontrados = por_numero_registro.get(id_verificado, [])
            if not encontrados:
                novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                    nome_do_medicamento=nome_catalogo,
                    status_novo=StatusDeIdentificacaoDeMedicamento.SEM_CORRESPONDENCIA,
                    metodo="identificador_verificavel",
                    decisao="sem_correspondencia",
                    id_snapshot=id_snapshot,
                    fonte=snapshot.fonte,
                    identificador_externo=id_verificado,
                    versao_ou_hash=snapshot.sha256_arquivo,
                    data_referencia=snapshot.versao_ou_data,
                    evidencia={"identificador_solicitado": id_verificado, "candidatos": []},
                )
            elif len(encontrados) > 1 or encontrados[0][4] == _SITUACAO_REGULATORIA_CONFLITANTE:
                novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                    nome_do_medicamento=nome_catalogo,
                    status_novo=StatusDeIdentificacaoDeMedicamento.AMBIGUO,
                    metodo="identificador_verificavel",
                    decisao="marcar_ambiguo",
                    id_snapshot=id_snapshot,
                    fonte=snapshot.fonte,
                    identificador_externo=id_verificado,
                    versao_ou_hash=snapshot.sha256_arquivo,
                    data_referencia=snapshot.versao_ou_data,
                    evidencia={
                        "motivo": "Multiplos registros ou situacoes conflitantes para o identificador; requer revisao humana.",
                        "candidatos": [
                            _resumir_candidato(c, ingredientes_por_registro) for c in encontrados
                        ],
                    },
                )
            else:
                unico = encontrados[0]
                if not _registro_esta_ativo(str(unico[4]), str(unico[7])):
                    status = (
                        StatusDeIdentificacaoDeMedicamento.PENDENTE
                        if em_publicacao
                        else StatusDeIdentificacaoDeMedicamento.DESATUALIZADO
                    )
                    novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                        nome_do_medicamento=nome_catalogo,
                        status_novo=status,
                        metodo="identificador_verificavel",
                        decisao="registro_inativo",
                        id_registro_fonte=int(unico[0]),
                        id_snapshot=id_snapshot,
                        fonte=snapshot.fonte,
                        identificador_externo=str(unico[1]),
                        versao_ou_hash=snapshot.sha256_arquivo,
                        data_referencia=snapshot.versao_ou_data,
                        situacao_regulatoria=str(unico[4]),
                        evidencia={
                            "motivo": "Registro encontrado com situacao regulatoria nao ativa.",
                            "candidato": _resumir_candidato(unico, ingredientes_por_registro),
                        },
                    )
                else:
                    novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                        nome_do_medicamento=nome_catalogo,
                        status_novo=StatusDeIdentificacaoDeMedicamento.IDENTIFICADO,
                        metodo="identificador_verificavel",
                        decisao="identificar_automaticamente",
                        id_registro_fonte=int(unico[0]),
                        id_snapshot=id_snapshot,
                        fonte=snapshot.fonte,
                        identificador_externo=str(unico[1]),
                        versao_ou_hash=snapshot.sha256_arquivo,
                        data_referencia=snapshot.versao_ou_data,
                        situacao_regulatoria=str(unico[4]),
                        evidencia={
                            "regra": "numero_registro_produto_unico_e_ativo",
                            "registro": _resumir_candidato(unico, ingredientes_por_registro),
                        },
                    )
            contagem[novo_vinculo.status_identificacao.value] = (
                contagem.get(novo_vinculo.status_identificacao.value, 0) + 1
            )
            continue

        # 3. Busca textual apenas para gerar candidatos (NUNCA aprova automaticamente)
        nome_norm = normalizar_termo_regulatorio(nome_catalogo)
        candidatos_nome = por_nome_normalizado.get(nome_norm, [])
        if not candidatos_nome:
            novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                nome_do_medicamento=nome_catalogo,
                status_novo=StatusDeIdentificacaoDeMedicamento.SEM_CORRESPONDENCIA,
                metodo="candidato_textual",
                decisao="sem_correspondencia",
                id_snapshot=id_snapshot,
                fonte=snapshot.fonte,
                versao_ou_hash=snapshot.sha256_arquivo,
                data_referencia=snapshot.versao_ou_data,
                evidencia={"termo_normalizado": nome_norm, "candidatos": []},
            )
        elif len(candidatos_nome) == 1 and candidatos_nome[0][4] != _SITUACAO_REGULATORIA_CONFLITANTE:
            candidato = candidatos_nome[0]
            novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                nome_do_medicamento=nome_catalogo,
                status_novo=StatusDeIdentificacaoDeMedicamento.PENDENTE,
                metodo="candidato_textual",
                decisao="candidato_unico_aguardando_revisao",
                id_snapshot=id_snapshot,
                fonte=snapshot.fonte,
                versao_ou_hash=snapshot.sha256_arquivo,
                data_referencia=snapshot.versao_ou_data,
                situacao_regulatoria=str(candidato[4]),
                evidencia={
                    "motivo": "Correspondencia apenas por nome nao comprova registro; aguarda revisao humana.",
                    "candidatos": [_resumir_candidato(candidato, ingredientes_por_registro)],
                },
            )
        else:
            novo_vinculo = repositorio.registrar_vinculo_e_decisao(
                nome_do_medicamento=nome_catalogo,
                status_novo=StatusDeIdentificacaoDeMedicamento.AMBIGUO,
                metodo="candidato_textual",
                decisao="marcar_ambiguo",
                id_snapshot=id_snapshot,
                fonte=snapshot.fonte,
                versao_ou_hash=snapshot.sha256_arquivo,
                data_referencia=snapshot.versao_ou_data,
                evidencia={
                    "motivo": "Multiplos registros ou situacoes conflitantes para o mesmo nome; requer revisao humana.",
                    "candidatos": [
                        _resumir_candidato(c, ingredientes_por_registro) for c in candidatos_nome
                    ],
                },
            )
        contagem[novo_vinculo.status_identificacao.value] = (
            contagem.get(novo_vinculo.status_identificacao.value, 0) + 1
        )

    return ResultadoDaConciliacaoDeCatalogo(
        id_snapshot=id_snapshot,
        versao_ou_data=snapshot.versao_ou_data,
        sha256_arquivo=snapshot.sha256_arquivo,
        contagem_por_status=contagem,
        total_processado=len(nomes_catalogo),
    )


def aprovar_conciliacao_por_revisao_humana(
    caminho_do_banco: str | Path,
    *,
    nome_do_medicamento: str,
    id_registro_fonte: int,
    revisor_humano: str,
    justificativa: str,
) -> VinculoDeConciliacaoDeMedicamento:
    """Registra aprovacao explicita e auditavel de um candidato por revisor humano qualificado."""
    if not revisor_humano.strip() or not justificativa.strip():
        raise ValueError("Revisor humano e justificativa sao obrigatorios para aprovacao.")

    repositorio = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_do_banco)
    snapshot = repositorio.obter_snapshot_ativo()
    if snapshot is None or snapshot.identificador is None:
        raise ErroDeSnapshotDeMedicamentos("Nao ha snapshot oficial ativo para aprovacao.")

    with closing(repositorio._abrir_conexao(isolation_level="")) as conexao:
        linha = conexao.execute(
            """
            SELECT identificador, id_snapshot, fonte, numero_registro_produto,
                   nome_produto, situacao_registro, data_vencimento_registro
            FROM registros_fonte_medicamentos
            WHERE identificador = ? AND id_snapshot = ?;
            """,
            (id_registro_fonte, snapshot.identificador),
        ).fetchone()
    if linha is None:
        raise ValueError("Registro de fonte informado nao pertence ao snapshot ativo.")
    if linha[5] == _SITUACAO_REGULATORIA_CONFLITANTE:
        raise ValueError("Registro com situacoes conflitantes exige esclarecimento da fonte antes da aprovacao.")
    if not _registro_esta_ativo(str(linha[5]), str(linha[6])):
        raise ValueError("Registro inativo nao pode ser aprovado como identificado.")

    return repositorio.registrar_vinculo_e_decisao(
        nome_do_medicamento=nome_do_medicamento,
        status_novo=StatusDeIdentificacaoDeMedicamento.IDENTIFICADO,
        metodo="revisao_humana",
        decisao="aprovar_revisao_humana",
        id_registro_fonte=int(linha[0]),
        id_snapshot=int(linha[1]),
        fonte=str(linha[2]),
        identificador_externo=str(linha[3]),
        versao_ou_hash=snapshot.sha256_arquivo,
        data_referencia=snapshot.versao_ou_data,
        situacao_regulatoria=str(linha[5]),
        evidencia={
            "numero_registro_produto": str(linha[3]),
            "nome_produto": str(linha[4]),
            "situacao_registro": str(linha[5]),
        },
        revisor_humano=revisor_humano.strip(),
        justificativa=justificativa.strip(),
    )


def revogar_conciliacao(
    caminho_do_banco: str | Path,
    *,
    nome_do_medicamento: str,
    revisor_humano: str,
    justificativa: str,
) -> VinculoDeConciliacaoDeMedicamento:
    """Revoga um vinculo de identificacao preservando todo o historico de decisoes."""
    if not revisor_humano.strip() or not justificativa.strip():
        raise ValueError("Revisor humano e justificativa sao obrigatorios para revogacao.")

    repositorio = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_do_banco)
    vinculo_atual = repositorio.obter_vinculo(nome_do_medicamento)
    if vinculo_atual is None:
        raise ValueError("Nao ha vinculo de conciliacao registrado para este medicamento.")

    return repositorio.registrar_vinculo_e_decisao(
        nome_do_medicamento=nome_do_medicamento,
        status_novo=StatusDeIdentificacaoDeMedicamento.PENDENTE,
        metodo="revogacao",
        decisao="revogar_identificacao",
        id_registro_fonte=None,
        id_snapshot=vinculo_atual.id_snapshot,
        fonte=vinculo_atual.fonte,
        identificador_externo="",
        versao_ou_hash=vinculo_atual.versao_ou_hash,
        data_referencia=vinculo_atual.data_referencia,
        situacao_regulatoria="",
        evidencia={
            "revogado_de": vinculo_atual.status_identificacao.value,
            "identificador_anterior": vinculo_atual.identificador_externo,
        },
        revisor_humano=revisor_humano.strip(),
        justificativa=justificativa.strip(),
    )
